"""Sign animation library backed by assets/signs/manifest.json (format documented in assets/signs/README.md)."""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path

from ml.paths import SIGN_ASSETS_DIR

MANIFEST = SIGN_ASSETS_DIR / "manifest.json"
ASSET_URL_PREFIX = "/assets/signs/"
VIDEO_EXT = {".mp4", ".webm", ".ogg", ".mov", ".m4v"}
ASSET_TYPES = ("video", "skeletal")

_lock = threading.Lock()
_cache = {"mtime": None, "data": None}


def _empty():
    return {"format": "isl-sign-manifest", "version": 1, "signs": {}, "aliases": {}}


def load() -> dict:
    with _lock:
        if not MANIFEST.exists():
            return _empty()
        mtime = MANIFEST.stat().st_mtime
        if _cache["mtime"] != mtime:
            try:
                data = json.loads(MANIFEST.read_text(encoding="utf-8"))
                data.setdefault("signs", {})
                data.setdefault("aliases", {})
                _cache.update(mtime=mtime, data=data, error=None)
            except Exception as exc:
                _cache.update(mtime=mtime, data=_empty(), error=f"manifest.json is invalid: {exc}")
        return _cache["data"]


def error() -> str | None:
    load()
    return _cache.get("error")


def _save(data: dict):
    SIGN_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(MANIFEST)
    _cache["mtime"] = None


def _entry_view(gloss: str, e: dict) -> dict:
    f = e.get("file", "")
    path = (SIGN_ASSETS_DIR / f) if f else None
    exists = bool(path and path.is_file())
    return {
        "gloss": gloss, "type": e.get("type"), "file": f, "url": ASSET_URL_PREFIX + f if exists else None,
        "available": exists and e.get("type") in ASSET_TYPES, "verified": bool(e.get("verified", False)),
        "description": e.get("description", ""), "source": e.get("source", ""), "author": e.get("author", ""),
        "demo": gloss.startswith("_"),
    }


def lookup(gloss: str) -> dict | None:
    data = load()
    g = gloss.upper()
    g = data["aliases"].get(g, g)
    e = data["signs"].get(g)
    return _entry_view(g, e) if e else None


def catalogue() -> dict:
    data = load()
    signs = [_entry_view(g, e) for g, e in sorted(data["signs"].items())]
    return {
        "signs": signs, "aliases": data["aliases"], "asset_dir": str(SIGN_ASSETS_DIR), "error": error(),
        "counts": {"total": len(signs), "available": sum(s["available"] for s in signs),
                   "verified": sum(s["available"] and s["verified"] for s in signs),
                   "missing_files": sum(not s["available"] for s in signs)},
    }


def resolve(tokens: list[dict]) -> list[dict]:
    """Map gloss tokens to playable assets. Missing animations are reported, never substituted."""
    items = []
    for i, t in enumerate(tokens):
        item = {"index": i, "gloss": t["gloss"], "kind": t.get("kind", "sign"), "source": t.get("source", ""),
                "nonmanual": t.get("nonmanual")}
        if item["kind"] == "fingerspell":
            letters = []
            for ch in t.get("letters") or list(t["gloss"]):
                a = lookup(ch)
                letters.append({"letter": ch, "asset": a if a and a["available"] else None,
                                "status": "available" if a and a["available"] else "missing"})
            item["letters"] = letters
            n = sum(l["status"] == "available" for l in letters)
            item["status"] = "available" if letters and n == len(letters) else ("partial" if n else "missing")
        else:
            a = lookup(t["gloss"])
            item["asset"] = a if a and a["available"] else None
            item["status"] = "available" if item["asset"] else "missing"
        items.append(item)
    return items


def spell_missing(playlist: list[dict]) -> list[dict]:
    """Replace whole-word signs that have no animation by fingerspelling (letter animations), as signers do
    for words without a known sign. Items are flagged 'spelled_fallback' so the UI can say so."""
    out = []
    for it in playlist:
        letters = [c for c in it["gloss"].upper() if c.isalnum()]
        if it.get("kind") == "sign" and it.get("status") != "available" and letters:
            sp = resolve([{"gloss": it["gloss"], "kind": "fingerspell", "letters": letters,
                           "source": it.get("source", ""), "nonmanual": it.get("nonmanual")}])[0]
            if sp["status"] != "missing":
                sp.update(index=it["index"], spelled_fallback=True)
                out.append(sp)
                continue
        out.append(it)
    return out


def _safe(gloss: str) -> str:
    return re.sub(r"[^A-Z0-9_\-]", "", gloss.upper())


def add_asset(gloss: str, asset_type: str, filename: str, content: bytes, *, verified=False, description="",
              source="", author="") -> dict:
    gloss = _safe(gloss)
    if not gloss:
        raise ValueError("invalid gloss")
    if asset_type not in ASSET_TYPES:
        raise ValueError(f"type must be one of {ASSET_TYPES}")
    ext = Path(filename).suffix.lower()
    if asset_type == "video" and ext not in VIDEO_EXT:
        raise ValueError(f"video must be one of {sorted(VIDEO_EXT)}")
    if asset_type == "skeletal":
        doc = json.loads(content.decode("utf-8"))
        validate_skeletal(doc)
        ext = ".json"
    rel = f"{'video' if asset_type == 'video' else 'skeletal'}/{gloss}{ext}"
    (SIGN_ASSETS_DIR / rel).parent.mkdir(parents=True, exist_ok=True)
    (SIGN_ASSETS_DIR / rel).write_bytes(content)
    data = json.loads(json.dumps(load()))
    data["signs"][gloss] = {"type": asset_type, "file": rel, "verified": bool(verified), "description": description,
                            "source": source, "author": author, "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    _save(data)
    return lookup(gloss)


def set_verified(gloss: str, verified: bool) -> dict | None:
    data = json.loads(json.dumps(load()))
    g = _safe(gloss)
    if g not in data["signs"]:
        return None
    data["signs"][g]["verified"] = bool(verified)
    _save(data)
    return lookup(g)


def remove(gloss: str, delete_file: bool = False) -> bool:
    data = json.loads(json.dumps(load()))
    g = _safe(gloss)
    e = data["signs"].pop(g, None)
    if not e:
        return False
    if delete_file and e.get("file"):
        p = SIGN_ASSETS_DIR / e["file"]
        if p.is_file():
            p.unlink()
    _save(data)
    return True


def validate_skeletal(doc: dict):
    if doc.get("format") != "isl-skeletal-v1":
        raise ValueError("skeletal JSON must have \"format\": \"isl-skeletal-v1\"")
    frames = doc.get("frames")
    if not isinstance(frames, list) or not frames:
        raise ValueError("skeletal JSON needs a non-empty 'frames' list")
    for f in frames[:3]:
        for k, n, d in (("pose", 33, 4), ("left_hand", 21, 3), ("right_hand", 21, 3)):
            v = f.get(k)
            if v is not None and (len(v) != n or any(len(p) < 2 for p in v)):
                raise ValueError(f"frame.{k} must be null or {n} points")


def skeletal_from_raw(raw, gloss: str, fps: float, source: str, aspect: float | None = None) -> dict:
    """Build an isl-skeletal-v1 animation from a recorded landmark sequence (a real signer's motion)."""
    from ml.features import hand_present, split_raw

    pose, lh, rh = split_raw(raw)
    pres = hand_present(raw)
    frames = []
    for t in range(len(raw)):
        frames.append({
            "pose": [[round(float(v), 4) for v in p] for p in pose[t]] if pose[t].any() else None,
            "left_hand": [[round(float(v), 4) for v in p] for p in lh[t]] if pres[t, 0] else None,
            "right_hand": [[round(float(v), 4) for v in p] for p in rh[t]] if pres[t, 1] else None,
        })
    return {"format": "isl-skeletal-v1", "gloss": gloss, "fps": fps, "coordinate_space": "image-normalized",
            "source": source, "frames": frames, **({"aspect": round(float(aspect), 5)} if aspect else {})}
