"""On-disk landmark dataset (no PyTorch dependency, shared by the API and the training code).

Layout::

    data/dataset/
        alphabet/<LABEL>/<id>.npz      e.g. alphabet/A/3f9c2a1b.npz
        word/<LABEL>/<id>.npz          e.g. word/HELLO/...
        sentence/<G1+G2+G3>/<id>.npz   continuous multi-sign sequences
        background/<_LABEL>/<id>.npz   optional "no sign / idle" samples (labels start with "_")

Each ``.npz`` contains:
    landmarks : float32 (T, 258)  raw MediaPipe Holistic landmarks (see ml/features.py)
    meta      : JSON string       {id, label, glosses, category, fps, num_frames, created_at, signer, source, hand_ratio}

Only landmarks are stored - never raw webcam footage.
"""
from __future__ import annotations

import json
import re
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from .features import RAW_DIM, hand_present
from .paths import DATASET_DIR

CATEGORIES = ("alphabet", "word", "sentence", "background")
_LABEL_RE = re.compile(r"[^A-Z0-9_\-]")

_lock = threading.Lock()
_index: dict[str, dict] = {}  # id -> meta (with "path")
_index_built = False


def normalize_gloss(text: str) -> str:
    s = text.strip().upper().replace(" ", "-")
    s = _LABEL_RE.sub("", s)
    return s.strip("-")


def normalize_label(text: str, category: str) -> tuple[str, list[str]]:
    """Return (label, glosses). Sentence labels are gloss sequences separated by spaces or '+'."""
    if category == "sentence":
        glosses = [normalize_gloss(g) for g in re.split(r"[\s+,]+", text) if normalize_gloss(g)]
        if len(glosses) < 1:
            raise ValueError("sentence samples need at least one gloss")
        return "+".join(glosses), glosses
    label = normalize_gloss(text)
    if category == "background" and not label.startswith("_"):
        label = "_" + label
    if not label:
        raise ValueError("label is empty after normalisation (allowed: A-Z, 0-9, '-', '_')")
    if category == "alphabet" and not re.fullmatch(r"[A-Z]|[0-9]", label):
        raise ValueError("alphabet labels must be a single letter A-Z (or digit 0-9)")
    return label, [label]


def _read_meta(path: Path) -> dict | None:
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
        meta["path"] = str(path)
        return meta
    except Exception:
        return None


def _build_index():
    global _index_built
    _index.clear()
    for p in DATASET_DIR.glob("*/*/*.npz"):
        meta = _read_meta(p)
        if meta and "id" in meta:
            _index[meta["id"]] = meta
    _index_built = True


def refresh():
    with _lock:
        _build_index()


_last_sync = 0.0


def _ensure():
    """Build the index once, then cheaply sync with files added/removed by other processes
    (e.g. a dataset importer running while the server is up). Throttled to once every 15 s."""
    global _last_sync
    if not _index_built:
        _build_index()
        _last_sync = time.time()
        return
    if time.time() - _last_sync < 15.0:
        return
    _last_sync = time.time()
    on_disk = {str(p) for p in DATASET_DIR.glob("*/*/*.npz")}
    known = {m["path"]: sid for sid, m in _index.items()}
    for path, sid in known.items():
        if path not in on_disk:
            _index.pop(sid, None)
    for path in on_disk - known.keys():
        meta = _read_meta(Path(path))
        if meta and "id" in meta:
            _index[meta["id"]] = meta


def save_sample(raw, label: str, category: str, fps: float = 15.0, signer: str = "", source: str = "webapp",
                aspect: float | None = None) -> dict:
    if category not in CATEGORIES:
        raise ValueError(f"category must be one of {CATEGORIES}")
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != RAW_DIM:
        raise ValueError(f"landmarks must have shape (T, {RAW_DIM}), got {arr.shape}")
    if len(arr) < 4:
        raise ValueError("sample too short (need at least 4 frames)")
    label, glosses = normalize_label(label, category)
    pres = hand_present(arr).any(axis=1)
    sid = uuid.uuid4().hex[:12]
    meta = {
        "id": sid, "label": label, "glosses": glosses, "category": category, "fps": float(fps),
        "num_frames": int(len(arr)), "duration_s": round(len(arr) / max(fps, 1e-3), 2),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "signer": signer.strip()[:64],
        "source": source, "hand_ratio": round(float(pres.mean()), 3),
    }
    if aspect and 0.2 < float(aspect) < 5:
        meta["aspect"] = round(float(aspect), 5)  # image height / width of the camera frames
    folder = DATASET_DIR / category / label
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{sid}.npz"
    np.savez_compressed(path, landmarks=arr, meta=np.array(json.dumps(meta)))
    with _lock:
        _ensure()
        _index[sid] = {**meta, "path": str(path)}
    return meta


def list_samples(category: str | None = None, label: str | None = None) -> list[dict]:
    with _lock:
        _ensure()
        items = list(_index.values())
    if category:
        items = [m for m in items if m["category"] == category]
    if label:
        items = [m for m in items if m["label"] == label]
    return sorted(items, key=lambda m: m.get("created_at", ""), reverse=True)


def get_meta(sample_id: str) -> dict | None:
    with _lock:
        _ensure()
        return _index.get(sample_id)


def load_sample(sample_id: str):
    meta = get_meta(sample_id)
    if not meta:
        raise KeyError(sample_id)
    with np.load(meta["path"], allow_pickle=False) as z:
        return z["landmarks"].astype(np.float32), meta


def load_path(path) -> tuple[np.ndarray, dict]:
    with np.load(path, allow_pickle=False) as z:
        return z["landmarks"].astype(np.float32), json.loads(str(z["meta"]))


def delete_sample(sample_id: str) -> bool:
    with _lock:
        _ensure()
        meta = _index.pop(sample_id, None)
    if not meta:
        return False
    p = Path(meta["path"])
    if p.exists():
        p.unlink()
    try:
        p.parent.rmdir()  # remove the label folder if now empty
    except OSError:
        pass
    return True


_ASPECT_BY_SOURCE = {"import:INCLUDE/": 9 / 16, "import:ISL-CSLRT/": 9 / 16}  # measured: 16:9 recordings
_COMMON_ASPECTS = (9 / 16, 3 / 4, 1.0, 4 / 3, 16 / 9)
_aspect_cache: dict[str, float | None] = {}


def estimate_aspect(raw) -> float | None:
    """Estimate image height/width from body proportions (nose-to-shoulder height vs shoulder width is
    roughly constant across people: about 0.59 in true proportions), snapped to a common aspect ratio."""
    pose = np.asarray(raw, np.float32)[:, :132].reshape(len(raw), 33, 4)
    ok = (pose[:, 11, 3] > 0.5) & (pose[:, 12, 3] > 0.5) & (pose[:, 0, 3] > 0.5)
    if ok.sum() < 3:
        return None
    p = pose[ok]
    sw = np.abs(p[:, 11, 0] - p[:, 12, 0])
    vy = (p[:, 11, 1] + p[:, 12, 1]) / 2 - p[:, 0, 1]
    good = (sw > 1e-3) & (vy > 0)
    if good.sum() < 3:
        return None
    ratio = float(np.median(vy[good] / sw[good]))
    est = 0.59 / ratio
    return min(_COMMON_ASPECTS, key=lambda a: abs(np.log(a / est)))


def sample_aspect(meta: dict, raw=None) -> float | None:
    """Image height/width of a stored sample, or None when unknown (no correction is applied then)."""
    if meta.get("aspect"):
        return float(meta["aspect"])
    src = meta.get("source", "")
    for prefix, a in _ASPECT_BY_SOURCE.items():
        if src.startswith(prefix):
            return a
    if meta.get("category") == "alphabet" and src.startswith("import:"):
        return None  # hand photos of unknown size; the fingerspelling model is hand-shape only
    if src.startswith("import:"):
        key = meta.get("id", src)
        if key not in _aspect_cache:
            if raw is None:
                raw, _ = load_path(meta["path"])
            _aspect_cache[key] = estimate_aspect(raw)
        return _aspect_cache[key]
    return 0.75  # recorded in this app before aspect was stored: the webcam is requested at 640x480


def summary() -> dict:
    items = list_samples()
    cats: dict[str, dict[str, int]] = {c: {} for c in CATEGORIES}
    own: dict[str, int] = {c: 0 for c in CATEGORIES}  # recorded in the app (not imported from public datasets)
    for m in items:
        cats.setdefault(m["category"], {})
        cats[m["category"]][m["label"]] = cats[m["category"]].get(m["label"], 0) + 1
        if not m.get("source", "").startswith("import:"):
            own[m["category"]] = own.get(m["category"], 0) + 1
    return {
        "total": len(items),
        "categories": {c: {"labels": dict(sorted(v.items())), "count": sum(v.values()), "own": own.get(c, 0)}
                       for c, v in cats.items()},
        "dataset_dir": str(DATASET_DIR),
    }
