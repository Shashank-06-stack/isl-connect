"""Import the public ISL-CSLRT continuous sentence corpus (CC BY 4.0) as 'sentence' samples.

ISL-CSLRT: Indian Sign Language Dataset for Continuous Sign Language Translation and Recognition
(Elakkiya R. & Natarajan B., Mendeley Data, doi:10.17632/kcmpdxky7p.1)
100 sentences x ~7 signers, recorded with native signers of a Deaf school + student volunteers.

The corpus ships the authors' own ISL gloss sequence for every sentence
(corpus_csv_files/ISL Corpus sign glosses.csv), which is used as the CTC target.
A few annotation inconsistencies are normalised (listed in GLOSS_FIXES); nothing is invented.

    python -m ml.import_cslrt ../datasets_raw/cslrt/ISL_CSLRT_Corpus.zip --workers 4
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml import data_store  # noqa: E402
from ml.import_include import extract_video  # noqa: E402

GLOSS_CSV = "ISL_CSLRT_Corpus/corpus_csv_files/ISL Corpus sign glosses.csv"
VIDEO_DIR = "Videos_Sentence_Level"
# annotation clean-up (spelling variants of the same sign, typos, placeholders)
GLOSS_FIXES = {"DONOT": ["DO", "NOT"], "DONT": ["DO", "NOT"], "CONGRATULATIIONS": ["CONGRATULATIONS"],
               "XXXXXXXX": []}


def norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def clean_glosses(text: str) -> list[str]:
    out = []
    for tok in re.split(r"[\s,.]+", text.upper()):
        tok = tok.strip("()")
        if not tok:
            continue
        for t in GLOSS_FIXES.get(tok, [tok]):
            t = data_store.normalize_gloss(t)
            if t:
                out.append(t)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("zip", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-frames", type=int, default=300)
    args = ap.parse_args(argv)

    zf = zipfile.ZipFile(args.zip)
    rows = list(csv.reader(io.StringIO(zf.read(GLOSS_CSV).decode("utf-8", "replace"))))[1:]
    glosses = {norm_key(r[0]): clean_glosses(r[1]) for r in rows if len(r) >= 2 and r[0].strip()}
    already = {m["source"] for m in data_store.list_samples("sentence") if m.get("source", "").startswith("import:ISL-CSLRT/")}

    tmp = Path(tempfile.mkdtemp(prefix="cslrt_", dir=args.zip.parent))
    jobs, unmatched = {}, set()
    for k, info in enumerate(zf.infolist()):
        p = PurePosixPath(info.filename)
        if info.is_dir() or ".." in p.parts or p.suffix.lower() not in {".mp4", ".mov", ".avi", ".mkv"}:
            continue
        if VIDEO_DIR not in p.parts or len(p.parts) < 3:
            continue
        sentence = p.parts[p.parts.index(VIDEO_DIR) + 1]
        g = glosses.get(norm_key(sentence))
        if not g:
            unmatched.add(sentence)
            continue
        src = f"import:ISL-CSLRT/{sentence}/{p.name}"
        if src in already:
            continue
        out = tmp / f"{k}{p.suffix.lower()}"
        with zf.open(info) as fi, open(out, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        jobs[str(out)] = (g, sentence, src)
    print(f"{len(jobs)} videos to process; unmatched folders: {sorted(unmatched) or 'none'}", flush=True)

    saved = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(extract_video, v, args.max_frames) for v in jobs]
        for n, fut in enumerate(as_completed(futs), 1):
            try:
                path, raw, fps = fut.result()
            except Exception as exc:
                print(f"  worker error: {exc}", flush=True)
                continue
            g, sentence, src = jobs[path]
            if raw is not None:
                data_store.save_sample(raw, " ".join(g), "sentence", fps=fps, signer="ISL-CSLRT", source=src)
                saved += 1
            os.remove(path)
            if n % 50 == 0:
                print(f"  {n}/{len(jobs)}", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    s = data_store.summary()["categories"]["sentence"]
    print(f"saved {saved} sentence samples; sentence classes {len(s['labels'])}, total {s['count']}", flush=True)
    print(json.dumps({"gloss_fixes": GLOSS_FIXES}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
