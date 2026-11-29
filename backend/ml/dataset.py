"""PyTorch datasets for isolated and continuous (CTC) training."""
from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import Dataset

from . import data_store
from .features import RAW_DIM, augment_raw, close_crop_raw, frames_to_features, mirror_raw, resample, trim_idle


def load_records(categories) -> list[dict]:
    """Load every sample of the given categories into memory as {raw, meta}."""
    recs = []
    for meta in data_store.list_samples():
        if meta["category"] not in categories:
            continue
        try:
            raw, _ = data_store.load_path(meta["path"])
        except Exception as exc:  # corrupted file - skip, don't abort training
            print(f"[dataset] skipping {meta['path']}: {exc}")
            continue
        recs.append({"raw": raw, "meta": meta, "aspect": data_store.sample_aspect(meta, raw)})
    return recs


class IsolatedSignDataset(Dataset):
    """One label per sequence. Sequences are trimmed and resampled to ``seq_len`` frames."""

    def __init__(self, records, label_to_idx, seq_len=32, augment=False, seed=0, hand_only=False, mirror_prob=0.0,
                 close_prob=0.0):
        self.close_prob = close_prob
        self.hand_only = hand_only
        self.mirror_prob = mirror_prob
        self.records = records
        self.label_to_idx = label_to_idx
        self.seq_len = seq_len
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        rec = self.records[i]
        raw = trim_idle(rec["raw"])
        if self.augment:
            if self.mirror_prob and self.rng.random() < self.mirror_prob:
                raw = mirror_raw(raw)
            raw = augment_raw(raw, self.rng)
            if self.close_prob and not self.hand_only and self.rng.random() < self.close_prob:
                cropped = trim_idle(close_crop_raw(raw, self.rng))
                if len(cropped) >= 4:
                    raw = cropped
            # random temporal crop keeping >= 80% of the sign
            if len(raw) > 10 and self.rng.random() < 0.5:
                keep = int(len(raw) * self.rng.uniform(0.8, 1.0))
                start = self.rng.integers(0, len(raw) - keep + 1)
                raw = raw[start:start + keep]
        x = resample(frames_to_features(raw, self.hand_only), self.seq_len)
        return torch.from_numpy(x), self.label_to_idx[rec["meta"]["label"]]


class ContinuousSignDataset(Dataset):
    """Variable-length gloss sequences for CTC.

    Sources:
      1. real ``sentence`` recordings (multi-sign continuous signing), and
      2. optional *synthetic* sequences built by concatenating 2-5 real isolated recordings
         with short rest gaps. This is a data-augmentation technique to bootstrap continuous
         recognition while the sentence dataset is still small; it does not replace real
         continuous data (co-articulation between signs is only approximated).
    """

    def __init__(self, sentence_records, isolated_records, gloss_to_idx, synthetic=0, augment=False,
                 max_len=400, seed=0):
        self.items = [(r["raw"], r["meta"]["glosses"]) for r in sentence_records]
        self.isolated = [r for r in isolated_records if r["meta"]["label"] in gloss_to_idx]
        self.gloss_to_idx = gloss_to_idx
        self.synthetic = synthetic if self.isolated else 0
        self.augment = augment
        self.max_len = max_len
        self.rng = np.random.default_rng(seed)
        self.pyrng = random.Random(seed)

    def __len__(self):
        return len(self.items) + self.synthetic

    def _synth(self):
        n = self.pyrng.randint(2, 5)
        parts, glosses = [], []
        for _ in range(n):
            rec = self.pyrng.choice(self.isolated)
            raw = trim_idle(rec["raw"])
            if self.augment:
                raw = augment_raw(raw, self.rng, 0.7)
            parts.append(raw)
            glosses.append(rec["meta"]["label"])
            gap = self.pyrng.randint(0, 4)
            if gap:  # transition frames: interpolate between consecutive signs
                parts.append(resample(np.stack([raw[-1], raw[-1]]), gap))
        return np.concatenate(parts, axis=0), glosses

    def __getitem__(self, i):
        if i < len(self.items):
            raw, glosses = self.items[i]
            if self.augment:
                if self.rng.random() < 0.5:
                    raw = mirror_raw(raw)
                raw = augment_raw(raw, self.rng)
        else:
            raw, glosses = self._synth()
        raw = raw[: self.max_len]
        x = frames_to_features(raw)
        y = [self.gloss_to_idx[g] + 1 for g in glosses if g in self.gloss_to_idx]  # +1: 0 is blank
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


def collate_ctc(batch):
    xs, ys = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs], dtype=torch.long)
    target_lengths = torch.tensor([len(y) for y in ys], dtype=torch.long)
    X = torch.zeros(len(xs), int(lengths.max()), xs[0].shape[1])
    for i, x in enumerate(xs):
        X[i, : len(x)] = x
    return X, lengths, torch.cat(ys), target_lengths


__all__ = ["load_records", "IsolatedSignDataset", "ContinuousSignDataset", "collate_ctc", "RAW_DIM"]
