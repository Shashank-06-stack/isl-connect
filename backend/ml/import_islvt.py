"""Import the public ISLVT continuous sentence dataset (CC BY 4.0) as 'sentence' samples.

Indian Sign Language Video and Text dataset for sentences (ISLVT), Mendeley Data, doi:10.17632/98mzk82wbb.1
~76 sentences x 2 recordings. Each video file is named "<n> <ISL gloss sequence>[ (2)].MOV", matching the
"Indian sign language gloss" column of the shipped marathi-English_ISLgloss1.xlsx, so the gloss sequence is
taken from the file name. Spelling inconsistencies are normalised (GLOSS_FIXES / PHRASE_FIXES); nothing invented.

    python -m ml.import_islvt ../datasets_raw/islvt --workers 4
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml import data_store  # noqa: E402
from ml.import_include import extract_video  # noqa: E402

PHRASE_FIXES = [(r"\bGRAND MOTHER\b", "GRANDMOTHER"), (r"\bGRAND FATHER\b", "GRANDFATHER")]
GLOSS_FIXES = {"GRANFATHER": ["GRANDFATHER"], "MARRAIGE": ["MARRIAGE"], "COFFE": ["COFFEE"], "FURNAC": ["FURNACE"],
               "TOPINGS": ["TOPPINGS"], "APET": ["PET"], "EYESCOLOR": ["EYES", "COLOR"], "SEPERATE": ["SEPARATE"],
               "FAMILLY": ["FAMILY"], "TEMPARATURE": ["TEMPERATURE"],
               "TEAMRATURE": ["TEMPERATURE"], "FRIUTS": ["FRUITS"], "TICKET": ["TICKETS"]}


def glosses_from_name(stem: str, all_stems: set[str]) -> list[str]:
    s = re.sub(r"^\s*\d+\s+", "", stem)          # leading sentence number
    s = re.sub(r"\s*(copy(-\w+)?|gzoeyi)\s*$", "", s, flags=re.I)  # file-copy junk suffixes
    s = re.sub(r"\(\d+\)\s*$", "", s).strip()     # "(2)" take marker
    s = re.sub(r"\s+\d$", "", s)                   # "hello you how 2" take marker (no gloss here ends in a lone digit)
    s = s.upper().replace("?", " ")
    for pat, rep in PHRASE_FIXES:
        s = re.sub(pat, rep, s)
    out = []
    for tok in s.split():
        for t in GLOSS_FIXES.get(tok, [tok]):
            t = data_store.normalize_gloss(t)
            if t:
                out.append(t)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-frames", type=int, default=300)
    args = ap.parse_args(argv)

    vids = sorted(p for p in args.folder.iterdir() if p.suffix.lower() in {".mov", ".mp4", ".avi", ".mkv"})
    stems = {p.stem for p in vids}
    already = {m["source"] for m in data_store.list_samples("sentence") if m.get("source", "").startswith("import:ISLVT/")}
    jobs = {}
    for p in vids:
        g = glosses_from_name(p.stem, stems)
        if g and f"import:ISLVT/{p.name}" not in already:
            jobs[str(p)] = g
    print(f"{len(jobs)} videos to process", flush=True)
    saved = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(extract_video, v, args.max_frames) for v in jobs]
        for fut in as_completed(futs):
            try:
                path, raw, fps = fut.result()
            except Exception as exc:
                print(f"  worker error: {exc}", flush=True)
                continue
            if raw is not None:
                data_store.save_sample(raw, " ".join(jobs[path]), "sentence", fps=fps, signer="ISLVT",
                                       source=f"import:ISLVT/{Path(path).name}")
                saved += 1
    print(f"saved {saved} ISLVT sentence samples", flush=True)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    sys.exit(main())
