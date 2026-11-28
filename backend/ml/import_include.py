"""Stream-import the public INCLUDE Indian Sign Language dataset (word-level, CC BY 4.0).

INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition (Sridhar et al., ACM MM 2020)
https://zenodo.org/records/4010759  - 4292 videos, 263 word signs, 15 categories, ~57 GB.

The full dataset is larger than most laptop disks, so each zip part is:
    downloaded -> videos extracted -> MediaPipe landmarks extracted (parallel) -> saved as dataset samples
    -> videos and zip deleted.
Only landmarks are kept (a few MB per category). The import is resumable: finished parts are recorded
in <raw-dir>/done.txt and already-imported videos are skipped.

    python -m ml.import_include --categories Greetings,Pronouns --workers 4
    python -m ml.import_include --categories all
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml import data_store  # noqa: E402
from ml.paths import PROJECT_DIR  # noqa: E402

ZENODO = "https://zenodo.org/records/4010759/files/{name}?download=1"
PARTS = {
    "Adjectives": 8, "Animals": 2, "Clothes": 2, "Colours": 2, "Days_and_Time": 3, "Electronics": 2,
    "Greetings": 2, "Home": 4, "Jobs": 2, "Means_of_Transportation": 2, "People": 5, "Places": 4,
    "Pronouns": 2, "Seasons": 1, "Society": 3,
}
VIDEO_EXT = {".mov", ".mp4", ".avi", ".mkv", ".m4v", ".webm"}
TARGET_FPS = 15.0


def label_from_folder(name: str) -> str:
    """'48. Hello' -> 'HELLO', '12. How are you' -> 'HOW-ARE-YOU'"""
    name = re.sub(r"^\s*\d+\s*[.)_-]?\s*", "", name)
    return data_store.normalize_gloss(name)


def label_for_video(p: Path) -> str:
    """Label from the nearest numbered word folder. Some INCLUDE word folders hold an 'Extra'
    sub-folder of additional takes ('36. Location/Extra/MVI_3674.MOV'), which belong to that word."""
    for folder in reversed(p.parent.parts):
        if re.match(r"^\s*\d+\s*[.)_-]", folder):
            return label_from_folder(folder)
    return label_from_folder(p.parent.name)


def extract_video(path: str, max_frames: int = 120):
    """Worker: run MediaPipe Holistic over one video. Returns (path, raw (T,258) or None, fps)."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import cv2

    from app.vision.landmarks import LandmarkExtractor

    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    stride = max(1, round(fps / TARGET_FPS))
    ext = LandmarkExtractor(model_complexity=1)
    frames, i = [], 0
    try:
        while len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if i % stride == 0:
                h, w = frame.shape[:2]
                s = 640 / max(h, w)
                if s < 1:
                    frame = cv2.resize(frame, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
                frames.append(ext.process_bgr(frame).raw)
            i += 1
    finally:
        cap.release()
        ext.close()
    if len(frames) < 4:
        return path, None, fps / stride
    return path, np.stack(frames), fps / stride


def download(name: str, dest: Path, log):
    url = ZENODO.format(name=name)
    for attempt in range(1, 31):
        # --speed-limit/--speed-time: abort a stalled connection (<10 KB/s for 60 s); the loop then resumes it
        r = subprocess.run(["curl", "-sSL", "--retry", "5", "--speed-limit", "10000", "--speed-time", "60",
                            "-C", "-", "-o", str(dest), url])
        if r.returncode == 0 and zipfile.is_zipfile(dest):
            return True
        log(f"  download attempt {attempt} failed (code {r.returncode}), retrying")
        time.sleep(5 * attempt)
    return False


def safe_members(zf: zipfile.ZipFile):
    for info in zf.infolist():
        p = Path(info.filename)
        if info.is_dir() or p.suffix.lower() not in VIDEO_EXT or ".." in p.parts or p.is_absolute():
            continue
        if len(p.parts) < 2:
            continue
        yield info, p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--categories", default="Greetings,Pronouns,People,Days_and_Time",
                    help="comma list of INCLUDE categories, or 'all'")
    ap.add_argument("--raw-dir", type=Path, default=PROJECT_DIR / "datasets_raw" / "include")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    ap.add_argument("--keep-zip", action="store_true")
    ap.add_argument("--prefetch", type=int, default=2, help="parts downloaded ahead while the current one is extracted")
    args = ap.parse_args(argv)

    cats = list(PARTS) if args.categories == "all" else [c.strip() for c in args.categories.split(",") if c.strip()]
    for c in cats:
        if c not in PARTS:
            ap.error(f"unknown category {c}; choose from {', '.join(PARTS)}")
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    done_file = args.raw_dir / "done.txt"
    done = set(done_file.read_text().split()) if done_file.exists() else set()
    already = {m["source"] for m in data_store.list_samples("word") if m.get("source", "").startswith("import:INCLUDE/")}
    logf = open(args.raw_dir / "import.log", "a", encoding="utf-8")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    parts = [f"{c}_{i}of{PARTS[c]}" for c in cats for i in range(1, PARTS[c] + 1)]
    log(f"INCLUDE import: {len(parts)} parts, {args.workers} workers")
    total_saved = 0
    todo = [n for n in parts if n not in done]
    for n in parts:
        if n in done:
            log(f"{n}: already done")
    # downloads run ahead in threads (bounded look-ahead keeps disk use small) while extraction runs here
    dl_pool = ThreadPoolExecutor(max_workers=max(1, args.prefetch))
    dl_futs = {}

    def schedule(i):
        for j in range(i, min(len(todo), i + 1 + args.prefetch)):
            if todo[j] not in dl_futs:
                log(f"{todo[j]}: downloading")
                dl_futs[todo[j]] = dl_pool.submit(download, f"{todo[j]}.zip", args.raw_dir / f"{todo[j]}.zip", log)

    for idx, name in enumerate(todo):
        zpath = args.raw_dir / f"{name}.zip"
        t0 = time.time()
        schedule(idx)
        if not dl_futs[name].result():
            log(f"{name}: FAILED to download, skipping")
            continue
        log(f"{name}: downloaded {zpath.stat().st_size / 1e9:.2f} GB (waited {time.time() - t0:.0f}s)")
        tmp = Path(tempfile.mkdtemp(prefix="include_", dir=args.raw_dir))
        jobs = {}
        with zipfile.ZipFile(zpath) as zf:
            for k, (info, p) in enumerate(safe_members(zf)):
                src = f"import:INCLUDE/{p.as_posix()}"
                if src in already:
                    continue
                label = label_for_video(p)
                if not label:
                    continue
                out = tmp / f"{k}{p.suffix.lower()}"
                with zf.open(info) as fi, open(out, "wb") as fo:
                    shutil.copyfileobj(fi, fo)
                jobs[str(out)] = (label, src)
        log(f"{name}: {len(jobs)} videos to process")
        saved = 0
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(extract_video, v) for v in jobs]
            for n, fut in enumerate(as_completed(futs), 1):
                try:
                    path, raw, fps = fut.result()
                except Exception as exc:
                    log(f"  worker error: {exc}")
                    continue
                label, src = jobs[path]
                if raw is not None:
                    data_store.save_sample(raw, label, "word", fps=fps, signer="INCLUDE", source=src)
                    saved += 1
                os.remove(path)
                if n % 25 == 0:
                    log(f"  {name}: {n}/{len(jobs)} videos")
        shutil.rmtree(tmp, ignore_errors=True)
        if not args.keep_zip:
            zpath.unlink(missing_ok=True)
        total_saved += saved
        with open(done_file, "a") as f:
            f.write(name + "\n")
        log(f"{name}: saved {saved} samples ({time.time() - t0:.0f}s)")
    dl_pool.shutdown(wait=True)
    summary = data_store.summary()["categories"]["word"]
    log(f"done: {total_saved} new samples; word classes now {len(summary['labels'])}, samples {summary['count']}")
    log(json.dumps(summary["labels"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
