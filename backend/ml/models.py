"""Custom sequence models for ISL recognition (trained from scratch, no pretrained ISL weights).

* ``SequenceEncoder``     - LSTM / GRU / Transformer temporal encoder.
* ``SignClassifier``      - isolated sign / alphabet / word classifier (one label per sequence).
* ``CTCSignRecognizer``   - continuous recogniser: per-frame gloss posteriors trained with CTC,
                            so several signs can be decoded from one unsegmented landmark stream.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn

ARCHITECTURES = ("lstm", "gru", "transformer")


@dataclass
class ModelConfig:
    input_dim: int
    num_classes: int
    arch: str = "lstm"
    hidden: int = 128
    layers: int = 2
    dropout: float = 0.3
    bidirectional: bool = True
    heads: int = 4  # transformer only
    subsample: int = 1  # ctc only: temporal stride of the front-end (2 halves sequence length -> ~2x faster)

    def to_dict(self):
        return asdict(self)


class PositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 2000):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


def lengths_to_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    """True where the position is valid."""
    return torch.arange(max_len, device=lengths.device)[None, :] < lengths[:, None]


class SequenceEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.arch not in ARCHITECTURES:
            raise ValueError(f"arch must be one of {ARCHITECTURES}")
        self.cfg = cfg
        self.input_proj = nn.Sequential(
            nn.Linear(cfg.input_dim, cfg.hidden), nn.LayerNorm(cfg.hidden), nn.GELU(), nn.Dropout(cfg.dropout * 0.5)
        )
        if cfg.arch in ("lstm", "gru"):
            rnn = nn.LSTM if cfg.arch == "lstm" else nn.GRU
            self.rnn = rnn(
                cfg.hidden, cfg.hidden, num_layers=cfg.layers, batch_first=True,
                bidirectional=cfg.bidirectional, dropout=cfg.dropout if cfg.layers > 1 else 0.0,
            )
            self.out_dim = cfg.hidden * (2 if cfg.bidirectional else 1)
        else:
            self.pos = PositionalEncoding(cfg.hidden)
            layer = nn.TransformerEncoderLayer(
                cfg.hidden, cfg.heads, cfg.hidden * 2, cfg.dropout, batch_first=True, activation="gelu"
            )
            self.transformer = nn.TransformerEncoder(layer, cfg.layers)
            self.out_dim = cfg.hidden

    def forward(self, x: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        """x: (B, T, F) -> (B, T, out_dim)"""
        h = self.input_proj(x)
        if lengths is None:
            lengths = torch.full((x.size(0),), x.size(1), dtype=torch.long, device=x.device)
        if self.cfg.arch in ("lstm", "gru"):
            packed = nn.utils.rnn.pack_padded_sequence(h, lengths.cpu().clamp(min=1), batch_first=True, enforce_sorted=False)
            out, _ = self.rnn(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
            return out
        mask = lengths_to_mask(lengths, x.size(1))
        return self.transformer(self.pos(h), src_key_padding_mask=~mask)


class SignClassifier(nn.Module):
    """Isolated sign classifier with attention pooling over time."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = SequenceEncoder(cfg)
        d = self.encoder.out_dim
        self.attn = nn.Linear(d, 1)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(cfg.dropout), nn.Linear(d, d), nn.GELU(),
                                  nn.Dropout(cfg.dropout), nn.Linear(d, cfg.num_classes))

    def forward(self, x, lengths=None):
        h = self.encoder(x, lengths)
        scores = self.attn(h).squeeze(-1)
        if lengths is not None:
            scores = scores.masked_fill(~lengths_to_mask(lengths, x.size(1)), -1e9)
        w = torch.softmax(scores, dim=1).unsqueeze(-1)
        return self.head((h * w).sum(1))


class CTCSignRecognizer(nn.Module):
    """Continuous recogniser. Output class 0 is the CTC blank; glosses are 1..N."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.stride = max(1, int(cfg.subsample))
        # temporal convolution front-end: captures local motion and (optionally) subsamples time.
        # output length = ceil(T / stride) for both branches.
        self.conv = nn.Sequential(
            nn.Conv1d(cfg.input_dim, cfg.input_dim, kernel_size=5, stride=self.stride, padding=2), nn.GELU()
        )
        self.pool = nn.AvgPool1d(self.stride, self.stride, ceil_mode=True) if self.stride > 1 else nn.Identity()
        self.encoder = SequenceEncoder(cfg)
        self.classifier = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(self.encoder.out_dim, cfg.num_classes + 1))

    def out_lengths(self, lengths: torch.Tensor) -> torch.Tensor:
        return (lengths + self.stride - 1) // self.stride

    def forward(self, x, lengths=None):
        """Returns log-probabilities (B, ceil(T / stride), num_classes + 1)."""
        xt = x.transpose(1, 2)
        x = (self.pool(xt) + self.conv(xt)).transpose(1, 2)
        h = self.encoder(x, None if lengths is None else self.out_lengths(lengths))
        return torch.log_softmax(self.classifier(h), dim=-1)


def build_model(kind: str, cfg: ModelConfig) -> nn.Module:
    if kind == "isolated":
        return SignClassifier(cfg)
    if kind == "ctc":
        return CTCSignRecognizer(cfg)
    raise ValueError(f"unknown model kind {kind!r}")
