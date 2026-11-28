"""Import external data into the landmark dataset.

1) A folder of sign videos, one sub-folder per label (e.g. a public ISL word-level video dataset
   that you have downloaded and whose licence permits use):

       python -m ml.import_dataset videos  D:/datasets/isl_words  --category word
       #   D:/datasets/isl_words/HELLO/*.mp4, D:/datasets/isl_words/THANK-YOU/*.mov ...

2) A folder of still photos, one sub-folder per label (e.g. a public ISL fingerspelling image set).
   Each photo becomes a short sequence of a held hand shape (--hold frames). Exact duplicate files are skipped:

       python -m ml.import_dataset images "D:/Dataset/English/RGB" --category alphabet

3) Pre-extracted MediaPipe keypoints stored as .npy frames (the common "MP_Data/<label>/<seq>/<frame>.npy"
   layout). 258-value (pose+hands) and 1662-value (pose+face+hands) frames are both accepted:

       python -m ml.import_dataset npy  D:/MP_Data  --category alphabet

Every imported sample is tagged with source="import:<folder>" so it can be told apart from webapp recordings.
Raw videos are never copied - only landmarks are stored.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from . import data_store
from .features import RAW_DIM

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def import_videos(root: Path, category: str, max_frames: int, stride: int, signer: str):
    import cv2

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from app.vision.landmarks import LandmarkExtractor

    count = 0
    for label_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for vid in sorted(p for p in label_dir.rglob("*") if p.suffix.lower() in VIDEO_EXT):
            ext = LandmarkExtractor()  # fresh tracker per video
            cap = cv2.VideoCapture(str(vid))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            frames, i = [], 0
            while len(frames) < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                if i % stride == 0:
                    h, w = frame.shape[:2]
                    if max(h, w) > 720:
                        s = 720 / max(h, w)
                        frame = cv2.resize(frame, (int(w * s), int(h * s)))
                    frames.append(ext.process_bgr(frame).raw)
                i += 1
            cap.release()
            ext.close()
            if len(frames) < 4:
                print(f"  skip {vid.name}: too few frames")
                continue
            try:
                data_store.save_sample(np.stack(frames), label_dir.name, category, fps=fps / stride,
                                       signer=signer, source=f"import:{root.name}")
                count += 1
                print(f"  {label_dir.name:<20} {vid.name}  ({len(frames)} frames)")
            except ValueError as exc:
                print(f"  skip {vid.name}: {exc}")
    return count


IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def import_images(root: Path, category: str, hold: int, signer: str, source_tag: str):
    import hashlib

    import cv2

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from app.vision.landmarks import LandmarkExtractor

    import mediapipe as mp

    from .features import HAND_DIM, POSE_DIM

    # Holistic needs a visible face/body to find hands; close-up photos often show only torso + hands,
    # so we use MediaPipe Hands directly (pose stays zero -> use with hand-shape-only models).
    hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2, model_complexity=1,
                                     min_detection_confidence=0.4)
    holistic = LandmarkExtractor(model_complexity=1, static_image_mode=True)
    count = no_hand = dup = 0
    for label_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        seen = set()
        for img_path in sorted(p for p in label_dir.iterdir() if p.suffix.lower() in IMAGE_EXT):
            digest = hashlib.md5(img_path.read_bytes()).hexdigest()
            if digest in seen:
                dup += 1
                continue
            seen.add(digest)
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            s = 720 / max(h, w)
            if s < 1:
                img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            elif max(h, w) < 400:  # tiny images (e.g. 128 px): upscale so the hand detector can work
                s = 480 / max(h, w)
                img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_CUBIC)
            lm = holistic.process_bgr(img)
            frame = lm.raw.copy()
            if not lm.any_hand:
                res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                if not res.multi_hand_landmarks:
                    no_hand += 1
                    continue
                for hl, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                    pts = np.array([[p.x, p.y, p.z] for p in hl.landmark], np.float32).ravel()
                    # Hands assumes a mirrored (selfie) image; on an un-mirrored photo its "Left" is the
                    # signer's right hand. (Mirror augmentation at training time makes this non-critical.)
                    right = hd.classification[0].label == "Left"
                    off = POSE_DIM + HAND_DIM if right else POSE_DIM
                    frame[off:off + HAND_DIM] = pts
            raw = np.repeat(frame[None], hold, axis=0)
            try:
                data_store.save_sample(raw, label_dir.name, category, fps=15.0, signer=signer,
                                       source=f"import:{source_tag}/{label_dir.name}/{img_path.name}")
                count += 1
            except ValueError as exc:
                print(f"  skip {img_path}: {exc}")
        print(f"  {label_dir.name}: done")
    holistic.close()
    hands.close()
    print(f"images: {count} imported, {no_hand} without a detected hand, {dup} duplicate files skipped")
    return count


def _to_raw(frame: np.ndarray) -> np.ndarray:
    frame = frame.ravel().astype(np.float32)
    if frame.size == RAW_DIM:
        return frame
    if frame.size == 1662:  # pose(132) + face(1404) + lh(63) + rh(63)
        return np.concatenate([frame[:132], frame[132 + 1404:]])
    raise ValueError(f"unsupported keypoint vector size {frame.size}")


def import_npy(root: Path, category: str, fps: float, signer: str):
    count = 0
    for label_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for seq_dir in sorted(p for p in label_dir.iterdir() if p.is_dir()):
            files = sorted(seq_dir.glob("*.npy"), key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem)
            if not files:
                continue
            try:
                raw = np.stack([_to_raw(np.load(f)) for f in files])
                data_store.save_sample(raw, label_dir.name, category, fps=fps, signer=signer, source=f"import:{root.name}")
                count += 1
            except ValueError as exc:
                print(f"  skip {seq_dir}: {exc}")
        # single-file sequences: <label>/<name>.npy with shape (T, D)
        for f in sorted(label_dir.glob("*.npy")):
            arr = np.load(f)
            if arr.ndim == 2:
                try:
                    raw = np.stack([_to_raw(r) for r in arr])
                    data_store.save_sample(raw, label_dir.name, category, fps=fps, signer=signer, source=f"import:{root.name}")
                    count += 1
                except ValueError as exc:
                    print(f"  skip {f}: {exc}")
        print(f"  {label_dir.name}: done")
    return count


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kind", choices=["videos", "npy", "images"])
    p.add_argument("root", type=Path)
    p.add_argument("--category", choices=data_store.CATEGORIES, default="word")
    p.add_argument("--signer", default="")
    p.add_argument("--max-frames", type=int, default=150)
    p.add_argument("--stride", type=int, default=2, help="videos: keep every n-th frame (30fps/2 = 15fps, like the webapp)")
    p.add_argument("--fps", type=float, default=15.0, help="npy: frame rate of the keypoint sequences")
    p.add_argument("--hold", type=int, default=12, help="images: frames per held-handshape sequence")
    p.add_argument("--source-tag", default=None, help="images: tag stored in each sample's source field")
    args = p.parse_args(argv)
    if not args.root.is_dir():
        p.error(f"{args.root} is not a directory")
    if args.kind == "videos":
        n = import_videos(args.root, args.category, args.max_frames, args.stride, args.signer)
    elif args.kind == "images":
        n = import_images(args.root, args.category, args.hold, args.signer, args.source_tag or args.root.name)
    else:
        n = import_npy(args.root, args.category, args.fps, args.signer)
    print(f"imported {n} samples into {data_store.DATASET_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
