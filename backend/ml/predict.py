"""Inference with trained checkpoints.

Library use (the web backend imports these classes)::

    from ml.predict import IsolatedPredictor, CTCPredictor
    p = IsolatedPredictor.load()            # ml/checkpoints/isolated.pt
    label, conf, top = p.predict(raw_seq)   # raw_seq: (T, 258) MediaPipe landmarks

CLI::

    python -m ml.predict --sample data/dataset/word/HELLO/<id>.npz
    python -m ml.predict --webcam            # live OpenCV demo with continuous recognition
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from .checkpoint import load_checkpoint
from .ctc_decode import beam_decode, greedy_decode
from .features import correct_aspect, frames_to_features, resample, trim_idle
from .paths import ALPHABET_CKPT, CTC_CKPT, ISOLATED_CKPT


class IsolatedPredictor:
    kind = "isolated"

    def __init__(self, model, payload):
        self.model = model
        self.payload = payload
        self.labels: list[str] = payload["labels"]
        self.seq_len: int = payload["seq_len"] or 32
        self.hand_only: bool = bool(payload.get("train_args", {}).get("hand_only", False))
        self.aspect_correct: bool = bool(payload.get("train_args", {}).get("aspect_correct", False))

    @classmethod
    def load(cls, path: Path = ISOLATED_CKPT):
        model, payload = load_checkpoint(path)
        if payload["kind"] != "isolated":
            raise ValueError(f"{path} is not an isolated-sign checkpoint")
        return cls(model, payload)

    @torch.no_grad()
    def predict_proba(self, raw: np.ndarray, trim: bool = True, aspect: float | None = None) -> np.ndarray:
        """aspect = image height / width of the source (used only by models trained with aspect correction)"""
        raw = np.asarray(raw, np.float32)
        if self.aspect_correct and aspect:
            raw = correct_aspect(raw, aspect)
        if trim:
            raw = trim_idle(raw)
        x = resample(frames_to_features(raw, self.hand_only), self.seq_len)
        logits = self.model(torch.from_numpy(x)[None])
        return torch.softmax(logits, dim=-1)[0].numpy()

    def predict(self, raw, k: int = 3, aspect: float | None = None):
        probs = self.predict_proba(raw, aspect=aspect)
        return self.top(probs, k)

    def top(self, probs, k=3):
        order = np.argsort(probs)[::-1][:k]
        top = [(self.labels[i], float(probs[i])) for i in order]
        return top[0][0], top[0][1], top

    def info(self):
        return {"kind": self.kind, "labels": self.labels, "arch": self.payload["model_config"]["arch"],
                "trained_at": self.payload.get("trained_at"), "metrics": self.payload.get("metrics", {}),
                "seq_len": self.seq_len, "hand_only": self.hand_only}


class CTCPredictor:
    kind = "ctc"

    def __init__(self, model, payload):
        self.model = model
        self.payload = payload
        self.labels: list[str] = payload["labels"]
        self.aspect_correct: bool = bool(payload.get("train_args", {}).get("aspect_correct", False))

    @classmethod
    def load(cls, path: Path = CTC_CKPT):
        model, payload = load_checkpoint(path)
        if payload["kind"] != "ctc":
            raise ValueError(f"{path} is not a CTC checkpoint")
        return cls(model, payload)

    @torch.no_grad()
    def log_probs(self, raw: np.ndarray, aspect: float | None = None) -> np.ndarray:
        raw = np.asarray(raw, np.float32)
        if self.aspect_correct and aspect:
            raw = correct_aspect(raw, aspect)
        x = frames_to_features(raw)
        return self.model(torch.from_numpy(x)[None])[0].numpy()

    def decode(self, raw, beam: int = 0, aspect: float | None = None):
        """Returns [(gloss, confidence, start_frame, end_frame), ...]."""
        lp = self.log_probs(raw, aspect)
        tokens = greedy_decode(lp)
        if beam and beam > 1:
            best = beam_decode(lp, beam)[0][0]
            if [c for c, *_ in tokens] != best:  # beam disagrees -> use beam result, confidence unknown per token
                return [(self.labels[c - 1], float("nan"), -1, -1) for c in best]
        st = getattr(self.model, "stride", 1)  # map subsampled steps back to input frames
        return [(self.labels[c - 1], conf, s * st, e * st + st - 1) for c, conf, s, e in tokens]

    def info(self):
        return {"kind": self.kind, "labels": self.labels, "arch": self.payload["model_config"]["arch"],
                "trained_at": self.payload.get("trained_at"), "metrics": self.payload.get("metrics", {})}


def _webcam(args):
    import cv2

    from app.recognition.engine import EngineConfig, RecognitionEngine
    from app.vision.landmarks import LandmarkExtractor

    iso = IsolatedPredictor.load() if ISOLATED_CKPT.exists() else None
    ctc = CTCPredictor.load() if CTC_CKPT.exists() else None
    if not iso and not ctc and not ALPHABET_CKPT.exists():
        print("No trained model found. Collect data and run `python -m ml.train` first.")
        return 1
    engine = RecognitionEngine(iso, ctc, EngineConfig(mode=args.mode, spelling=args.spelling),
                               alphabet=IsolatedPredictor.load(ALPHABET_CKPT) if ALPHABET_CKPT.exists() else None)
    ext = LandmarkExtractor()
    cap = cv2.VideoCapture(args.camera)
    print("Press q to quit, c to clear.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        lm = ext.process_bgr(frame)
        out = engine.step(lm.raw, lm.any_hand, lm.aspect)
        view = cv2.flip(frame, 1)
        live = out.get("live") or {}
        cv2.rectangle(view, (0, 0), (view.shape[1], 70), (30, 30, 30), -1)
        cv2.putText(view, f"{out['state']}  {live.get('label', '')} {live.get('confidence', 0):.2f}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 255, 200), 2)
        cv2.putText(view, " ".join(engine.transcript[-8:]), (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow("ISL Connect - recognition", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            engine.reset()
    cap.release()
    cv2.destroyAllWindows()
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description="ISL model inference")
    p.add_argument("--sample", help="path to a dataset .npz sample")
    p.add_argument("--webcam", action="store_true")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--mode", default="auto", choices=["auto", "isolated", "ctc"])
    p.add_argument("--spelling", action="store_true", help="webcam: fingerspelling mode (alphabet model)")
    args = p.parse_args(argv)
    if args.webcam:
        return _webcam(args)
    if not args.sample:
        p.error("give --sample or --webcam")
    from .data_store import load_path

    raw, meta = load_path(args.sample)
    print(f"ground truth: {meta['label']}  ({meta['category']}, {len(raw)} frames)")
    if ISOLATED_CKPT.exists():
        label, conf, top = IsolatedPredictor.load().predict(raw)
        print("isolated:", ", ".join(f"{l} {c:.2f}" for l, c in top))
    if CTC_CKPT.exists():
        print("ctc:", " ".join(g for g, *_ in CTCPredictor.load().decode(raw)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
