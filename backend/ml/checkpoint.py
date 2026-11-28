"""Checkpoint save/load. A checkpoint is a single .pt file holding weights + everything needed for inference."""
from __future__ import annotations

import shutil
import time
from pathlib import Path

import torch

from .models import ModelConfig, build_model

FORMAT_VERSION = 1


def save_checkpoint(path: Path, kind: str, model, cfg: ModelConfig, labels: list[str], *, seq_len: int | None,
                    metrics: dict, train_args: dict, val_ids: list[str] | None = None, keep_history: bool = True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": FORMAT_VERSION,
        "kind": kind,
        "model_config": cfg.to_dict(),
        "labels": list(labels),
        "seq_len": seq_len,
        "state_dict": model.state_dict(),
        "metrics": metrics,
        "train_args": train_args,
        "val_ids": val_ids or [],
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    if keep_history:
        hist = path.parent / "history"
        hist.mkdir(exist_ok=True)
        shutil.copy2(path, hist / f"{path.stem}_{time.strftime('%Y%m%d_%H%M%S')}.pt")
    return payload


def load_checkpoint(path: Path, device: str = "cpu"):
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    cfg = ModelConfig(**payload["model_config"])
    model = build_model(payload["kind"], cfg)
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    return model, payload
