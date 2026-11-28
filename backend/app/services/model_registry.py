"""Loads trained checkpoints once and shares them across sessions. Missing models never crash the app."""
from __future__ import annotations

import threading
import traceback

from ml.paths import ALPHABET_CKPT, CTC_CKPT, ISOLATED_CKPT

_lock = threading.Lock()
_state = {"isolated": None, "ctc": None, "alphabet": None, "errors": {}, "version": 0, "torch": None, "torch_error": None}


def _try_torch():
    try:
        import torch

        torch.set_num_threads(2)
        _state["torch"] = torch.__version__
    except Exception as exc:
        _state["torch"] = None
        _state["torch_error"] = f"{type(exc).__name__}: {exc}"


def reload():
    with _lock:
        _try_torch()
        _state["errors"] = {}
        _state["isolated"] = _state["ctc"] = _state["alphabet"] = None
        if _state["torch"]:
            from ml.predict import CTCPredictor, IsolatedPredictor

            for key, cls, path in (("isolated", IsolatedPredictor, ISOLATED_CKPT), ("ctc", CTCPredictor, CTC_CKPT),
                                   ("alphabet", IsolatedPredictor, ALPHABET_CKPT)):
                if not path.exists():
                    continue
                try:
                    _state[key] = cls.load(path)
                except Exception as exc:
                    _state["errors"][key] = f"{type(exc).__name__}: {exc}"
                    traceback.print_exc()
        _state["version"] += 1
    return status()


def models():
    return _state["isolated"], _state["ctc"], _state["alphabet"]


def version() -> int:
    return _state["version"]


def status() -> dict:
    out = {"torch": _state["torch"], "torch_error": _state["torch_error"], "errors": _state["errors"], "version": _state["version"]}
    for key, path in (("isolated", ISOLATED_CKPT), ("ctc", CTC_CKPT), ("alphabet", ALPHABET_CKPT)):
        m = _state[key]
        out[key] = {"loaded": bool(m), "checkpoint": str(path), "exists": path.exists(), **(m.info() if m else {})}
    out["any_loaded"] = bool(_state["isolated"] or _state["ctc"] or _state["alphabet"])
    vocab = set()
    for key in ("isolated", "ctc", "alphabet"):
        if _state[key]:
            vocab.update(l for l in _state[key].labels if not l.startswith("_"))
    out["vocabulary"] = sorted(vocab)
    return out
