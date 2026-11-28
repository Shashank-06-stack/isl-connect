"""Generate assets/signs/skeletal/_DEMO_FORMAT.json.

This is a synthetic *format demonstration* (hands rise to chest height and lower again) used to
test the avatar player. It is NOT an ISL sign, is keyed with a leading underscore so it can never
be matched to a gloss, and is marked "demo" in the manifest.

    python tools/make_demo_animation.py
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ml.paths import SIGN_ASSETS_DIR  # noqa: E402


def neutral_pose():
    p = [[0.5, 0.5, 0.0, 0.0] for _ in range(33)]
    pts = {
        # MediaPipe convention: odd indices = signer's LEFT = image right (larger x)
        0: (0.5, 0.355), 1: (0.517, 0.335), 2: (0.522, 0.335), 3: (0.527, 0.335), 4: (0.483, 0.335), 5: (0.478, 0.335),
        6: (0.473, 0.335), 7: (0.545, 0.345), 8: (0.455, 0.345), 9: (0.51, 0.385), 10: (0.49, 0.385),
        11: (0.60, 0.46), 12: (0.40, 0.46), 13: (0.64, 0.64), 14: (0.36, 0.64), 15: (0.63, 0.80), 16: (0.37, 0.80),
        23: (0.57, 0.86), 24: (0.43, 0.86),
    }
    for i, (x, y) in pts.items():
        p[i] = [x, y, 0.0, 0.99]
    for i, w in ((17, 15), (19, 15), (21, 15), (18, 16), (20, 16), (22, 16)):
        p[i] = [p[w][0], p[w][1] + 0.02, 0.0, 0.9]
    return p


def open_hand(wx, wy, angle, size, mirror):
    """21 hand landmarks for a relaxed open hand; angle=0 means fingers pointing up."""
    fingers = [(-0.55, [0.35, 0.6, 0.85, 1.05]), (-0.2, [0.95, 1.35, 1.6, 1.8]), (0.0, [0.95, 1.42, 1.72, 1.95]),
               (0.2, [0.9, 1.33, 1.6, 1.8]), (0.4, [0.82, 1.15, 1.35, 1.5])]
    pts = [[wx, wy, 0.0]]
    s = -1 if mirror else 1
    for k, (spread, dists) in enumerate(fingers):
        base = -0.9 if k == 0 else spread
        for j, d in enumerate(dists):
            a = angle + s * (base if k else base + 0.25 * j)
            r = d * size
            pts.append([round(wx + math.sin(a) * r, 4), round(wy - math.cos(a) * r, 4), 0.0])
    return pts


def main():
    fps, n = 15, 45
    frames = []
    for t in range(n):
        u = math.sin(math.pi * t / (n - 1))  # 0 -> 1 -> 0
        pose = neutral_pose()
        for side, (sx, ex, wx) in {"L": (0.60, 0.64, 0.63), "R": (0.40, 0.36, 0.37)}.items():
            si, ei, wi = (11, 13, 15) if side == "L" else (12, 14, 16)
            elbow = (ex + (0.03 if side == "L" else -0.03) * u, 0.64 - 0.06 * u)
            wrist = (wx - (0.06 if side == "L" else -0.06) * u, 0.80 - 0.26 * u)
            pose[ei][:3] = [elbow[0], elbow[1], -0.12 * u]   # depth: negative = towards the camera
            pose[wi][:3] = [wrist[0], wrist[1], -0.3 * u]
        lw, rw = pose[15], pose[16]
        frames.append({
            "t": round(t / fps, 4), "pose": [[round(v, 4) for v in pt] for pt in pose],
            "left_hand": open_hand(lw[0], lw[1], -0.4 * u, 0.048, False),
            "right_hand": open_hand(rw[0], rw[1], 0.4 * u, 0.048, True),
        })
    doc = {"format": "isl-skeletal-v1", "gloss": "_DEMO_FORMAT", "fps": fps, "coordinate_space": "image-normalized",
           "source": "synthetic format demo - NOT an ISL sign", "frames": frames}
    out = SIGN_ASSETS_DIR / "skeletal" / "_DEMO_FORMAT.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
