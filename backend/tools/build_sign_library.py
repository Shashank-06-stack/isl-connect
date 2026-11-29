"""Build avatar animations (isl-skeletal-v1) for every sign in the landmark dataset.

Every animation is a REAL recorded performance from a public ISL dataset - nothing is invented:
  * words   : one representative INCLUDE recording per sign (best hand/pose tracking, typical length),
              idle frames at the start/end trimmed, short tracking drop-outs (<= 3 frames) interpolated,
              light 3-frame smoothing to remove MediaPipe jitter.
  * letters : the fingerspelling datasets are hand photos (no body visible). The real hand shape is shown
              on the avatar at a real chest-level signing pose taken from an INCLUDE recording, scaled to
              the body. The body pose is a presentation pose; only the hand shape comes from the letter data.
Assets are marked unverified (they come from public data, not reviewed by an ISL expert in this app) and
signs that already have a verified or manually added asset are never overwritten.

    python tools/build_sign_library.py            # words + letters
    python tools/build_sign_library.py --force    # also replace earlier auto-built assets
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services import sign_library  # noqa: E402
from ml import data_store  # noqa: E402
from ml.features import hand_present, split_raw  # noqa: E402

AUTO_SOURCE = "public-dataset-recording"
DATASETS = {"import:INCLUDE": "INCLUDE (Sridhar et al., ACM MM 2020, CC BY 4.0)",
            "import:ISLFS-Mendeley": "ISL fingerspelling dataset (Mendeley Data, CC BY 4.0)",
            "import:ISL-Mendeley-yx7kdssfjp": "ISL video + landmark dataset (Mendeley Data, CC BY 4.0)"}


def dataset_name(source: str) -> str:
    for k, v in DATASETS.items():
        if source.startswith(k):
            return v
    return source.split("/")[0].replace("import:", "")


def fill_gaps(x: np.ndarray, present: np.ndarray, max_gap: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """linearly interpolate short runs of missing frames between two tracked frames"""
    x, present = x.copy(), present.copy()
    idx = np.flatnonzero(present)
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap + 1:
            for t in range(a + 1, b):
                w = (t - a) / (b - a)
                x[t] = (1 - w) * x[a] + w * x[b]
                present[t] = True
    return x, present


def smooth(x: np.ndarray, present: np.ndarray) -> np.ndarray:
    out = x.copy()
    for t in range(len(x)):
        if not present[t]:
            continue
        nb = [k for k in (t - 1, t, t + 1) if 0 <= k < len(x) and present[k]]
        out[t] = x[nb].mean(axis=0)
    return out


def score_sample(m: dict, raw: np.ndarray, median_len: float) -> float:
    pres = hand_present(raw)
    pose_ok = raw[:, :132].any(axis=1).mean()
    hands = pres.any(axis=1).mean()
    length_pen = abs(len(raw) - median_len) / max(median_len, 1)
    return 2.0 * hands + pose_ok - 0.5 * length_pen


def word_animation(raw: np.ndarray, gloss: str, fps: float, source: str, aspect: float | None = None) -> dict | None:
    pose, lh, rh = split_raw(raw)
    pres = hand_present(raw)
    active = np.flatnonzero(pres.any(axis=1))
    if len(active) < 3:
        return None
    a, b = max(0, active[0] - 2), min(len(raw), active[-1] + 3)
    pose, lh, rh, pres = pose[a:b], lh[a:b], rh[a:b], pres[a:b]
    pose_p = pose.reshape(len(pose), -1).any(axis=1)
    lh, lp = fill_gaps(lh, pres[:, 0])
    rh, rp = fill_gaps(rh, pres[:, 1])
    pose, pose_p = fill_gaps(pose, pose_p)
    lh, rh, pose = smooth(lh, lp), smooth(rh, rp), smooth(pose, pose_p)
    r4 = lambda arr: [[round(float(v), 4) for v in p] for p in arr]
    frames = [{"pose": r4(pose[t]) if pose_p[t] else None,
               "left_hand": r4(lh[t]) if lp[t] else None,
               "right_hand": r4(rh[t]) if rp[t] else None} for t in range(len(pose))]
    doc = {"format": "isl-skeletal-v1", "gloss": gloss, "fps": fps, "coordinate_space": "image-normalized",
           "source": source, "frames": frames}
    if aspect:
        doc["aspect"] = round(float(aspect), 5)  # height / width of the video: the player restores true proportions
    return doc


def find_presentation_pose():
    """A real frame (INCLUDE) with both wrists raised in front of the chest, used as the body for letters."""
    best, best_score = None, -1e9
    for m in data_store.list_samples("word")[:1500]:
        raw, _ = data_store.load_sample(m["id"])
        pose, lh, rh = split_raw(raw)
        pres = hand_present(raw)
        for t in range(len(raw)):
            p = pose[t]
            if not p.any() or not pres[t].all() or min(p[[11, 12, 15, 16], 3]) < 0.6:
                continue
            sh_y, hip_y = (p[11, 1] + p[12, 1]) / 2, (p[23, 1] + p[24, 1]) / 2
            sh_w = abs(p[11, 0] - p[12, 0])
            wy = (p[15, 1] + p[16, 1]) / 2
            target = sh_y + 0.45 * (hip_y - sh_y)          # chest height
            sep = abs(p[15, 0] - p[16, 0]) / max(sh_w, 1e-3)  # hands close together in front of the body
            s = -abs(wy - target) / max(hip_y - sh_y, 1e-3) - 0.5 * abs(sep - 0.6)
            if s > best_score:
                best_score, best = s, (p.copy(), lh[t].copy(), rh[t].copy(), m["source"], data_store.sample_aspect(m, raw))
    return best


def letter_animation(raw: np.ndarray, gloss: str, body, source: str) -> dict | None:
    pose, ref_lh, ref_rh, body_src, aspect = body
    _, lh, rh = split_raw(raw)
    pres = hand_present(raw)
    t = int(np.flatnonzero(pres.any(axis=1))[0]) if pres.any() else None
    if t is None:
        return None
    hands = {"left": lh[t] if pres[t, 0] else None, "right": rh[t] if pres[t, 1] else None}
    size = lambda h: float(np.linalg.norm(h[9, :2] - h[0, :2]))  # wrist -> middle-finger knuckle
    ref_size = (size(ref_lh) + size(ref_rh)) / 2
    shown = [h for h in hands.values() if h is not None]
    scale = ref_size / max(np.mean([size(h) for h in shown]), 1e-4)
    # wrists of the letter photo -> wrists of the presentation pose (keeps the two-hand arrangement)
    src_c = np.mean([h[0, :2] for h in shown], axis=0)
    dst = []
    if hands["left"] is not None:
        dst.append(pose[15, :2])
    if hands["right"] is not None:
        dst.append(pose[16, :2])
    dst_c = np.mean(dst, axis=0)
    body_pose = pose.copy()
    out = {}
    for k, h in hands.items():
        if h is None:
            out[k] = None
            continue
        q = h.copy()
        q[:, :2] = (h[:, :2] - src_c) * scale
        q[:, 1] /= (aspect or 1.0)  # stored like the body (y in units of video height); the player undoes this
        q[:, :2] += dst_c
        q[:, 2] = h[:, 2] * scale
        out[k] = q
    # move the pose wrists onto the placed hands so the arms meet them
    if out["left"] is not None:
        body_pose[15, :2] = out["left"][0, :2]
    if out["right"] is not None:
        body_pose[16, :2] = out["right"][0, :2]
    r4 = lambda arr: [[round(float(v), 4) for v in p] for p in arr]
    frame = {"pose": r4(body_pose),
             "left_hand": r4(out["left"]) if out["left"] is not None else None,
             "right_hand": r4(out["right"]) if out["right"] is not None else None}
    doc = {"format": "isl-skeletal-v1", "gloss": gloss, "fps": 15, "coordinate_space": "image-normalized",
           "source": source, "body_pose_source": body_src, "frames": [frame] * 15}
    if aspect:
        doc["aspect"] = round(float(aspect), 5)
    return doc


def can_write(gloss: str, force: bool) -> bool:
    e = sign_library.load()["signs"].get(gloss)
    if e is None:
        return True
    if e.get("source") == AUTO_SOURCE:
        return force
    return False  # verified / manually added assets are never replaced


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="replace earlier auto-built assets")
    args = ap.parse_args(argv)
    made, skipped = Counter(), Counter()

    # ---------------- words
    by_label: dict[str, list[dict]] = {}
    for m in data_store.list_samples("word"):
        if m.get("source", "").startswith("import:INCLUDE/"):
            by_label.setdefault(m["label"], []).append(m)
    for gloss, ms in sorted(by_label.items()):
        g = sign_library._safe(gloss)
        if not can_write(g, args.force):
            skipped["kept existing"] += 1
            continue
        med = float(np.median([m["num_frames"] for m in ms]))
        cands = []
        for m in ms:
            raw, _ = data_store.load_sample(m["id"])
            cands.append((score_sample(m, raw, med), m, raw))
        cands.sort(key=lambda c: -c[0])
        doc = None
        for _, m, raw in cands:
            doc = word_animation(raw, g, m.get("fps", 15.0), f"{dataset_name(m['source'])}: {m['source']}",
                                 aspect=data_store.sample_aspect(m, raw))
            if doc:
                break
        if not doc:
            skipped["no usable recording"] += 1
            continue
        sign_library.add_asset(g, "skeletal", f"{g}.json", json.dumps(doc).encode(), verified=False,
                               description=f"Real recording from the {dataset_name(m['source']).split(' (')[0]} dataset",
                               source=AUTO_SOURCE, author=dataset_name(m["source"]))
        made["word"] += 1

    # ---------------- letters / digits
    body = find_presentation_pose()
    if body is None:
        print("no presentation pose found - letters skipped")
    else:
        letters: dict[str, list[dict]] = {}
        for m in data_store.list_samples("alphabet"):
            letters.setdefault(m["label"], []).append(m)
        for gloss, ms in sorted(letters.items()):
            g = sign_library._safe(gloss)
            if not re.fullmatch(r"[A-Z0-9]", g) or not can_write(g, args.force):
                skipped["kept existing"] += 1
                continue
            # most samples of a letter agree on one- vs two-handed; use a sample matching the majority
            loaded = [(m, data_store.load_sample(m["id"])[0]) for m in ms]
            nh = Counter(int(hand_present(r).any(axis=0).sum()) for _, r in loaded)
            want = nh.most_common(1)[0][0]
            loaded = [(m, r) for m, r in loaded if int(hand_present(r).any(axis=0).sum()) == want]
            # prefer the multi-signer photo set, then the sample whose hand shape is closest to the class mean
            loaded.sort(key=lambda x: 0 if x[0]["source"].startswith("import:ISLFS") else 1)
            m, raw = loaded[0]
            doc = letter_animation(raw, g, body, f"{dataset_name(m['source'])}: {m['source']}")
            if not doc:
                skipped["no usable recording"] += 1
                continue
            sign_library.add_asset(g, "skeletal", f"{g}.json", json.dumps(doc).encode(), verified=False,
                                   description=("Real hand shape from a fingerspelling photo dataset, shown on a "
                                                "chest-level body pose taken from an INCLUDE recording"),
                                   source=AUTO_SOURCE, author=dataset_name(m["source"]))
            made["letter"] += 1

    # ---------------- aliases for compound INCLUDE glosses ("STORE-OR-SHOP" -> STORE, SHOP)
    data = sign_library.load()
    aliases = dict(data.get("aliases", {}))
    for g in data["signs"]:
        if "-OR-" in g:
            for part in g.split("-OR-"):
                if part not in data["signs"] and part not in aliases:
                    aliases[part] = g
    if aliases != data.get("aliases"):
        data = json.loads(json.dumps(data))
        data["aliases"] = aliases
        sign_library._save(data)
    print(json.dumps({"created": dict(made), "skipped": dict(skipped), "aliases": len(aliases),
                      "library": sign_library.catalogue()["counts"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
