"""Build ml/replay_pack.npz: a few public recordings per sign, shipped with the code.

Fine-tuning mixes the signer's own recordings with a small "replay" sample of the public data so the
other signs are not forgotten. The full public dataset is not in the repository, so a fresh install
uses this pack instead (landmarks only, float16, about 13 MB for 4 recordings x 262 signs).

    python tools/build_replay_pack.py            # 4 per sign
    python tools/build_replay_pack.py --per-class 6
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml import data_store  # noqa: E402
from ml.paths import BACKEND_DIR  # noqa: E402

PACK = BACKEND_DIR / "ml" / "replay_pack.npz"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-class", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    rng = random.Random(args.seed)
    by_label: dict[str, list[dict]] = {}
    for m in data_store.list_samples("word") + data_store.list_samples("background"):
        if str(m.get("source", "")).startswith("import:"):
            by_label.setdefault(m["label"], []).append(m)
    arrays, metas = {}, []
    for label, ms in sorted(by_label.items()):
        rng.shuffle(ms)
        for m in ms[: args.per_class]:
            raw, _ = data_store.load_sample(m["id"])
            key = f"s{len(metas)}"
            arrays[key] = raw.astype(np.float16)
            metas.append({"key": key, "label": label, "category": m["category"], "source": m["source"],
                          "aspect": data_store.sample_aspect(m, raw), "fps": m.get("fps")})
    np.savez_compressed(PACK, meta=np.array(json.dumps(metas)), **arrays)
    print(f"{PACK}: {len(metas)} recordings, {len(by_label)} signs, {PACK.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
