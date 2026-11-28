"""End-to-end smoke test on SYNTHETIC landmark data (writes only to a temp folder).

    cd backend && python -m pytest tests -q
"""
import os
import sys
import tempfile
from pathlib import Path

_TMP = tempfile.mkdtemp(prefix="isl_test_")
os.environ["ISL_DATASET_DIR"] = os.path.join(_TMP, "dataset")
os.environ["ISL_CHECKPOINT_DIR"] = os.path.join(_TMP, "ckpt")
os.environ["ISL_REPORT_DIR"] = os.path.join(_TMP, "reports")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from ml import data_store  # noqa: E402
from ml.features import FEATURE_DIM, RAW_DIM, frames_to_features  # noqa: E402


def synth_sequence(kind: int, rng, n=24):
    """A fake signer: right hand follows a class-specific trajectory with class-specific finger spread."""
    raw = np.zeros((n, RAW_DIM), np.float32)
    for t in range(n):
        pose = np.zeros((33, 4), np.float32)
        pose[:, 3] = 0.9
        pose[11, :2], pose[12, :2], pose[0, :2] = (0.6, 0.5), (0.4, 0.5), (0.5, 0.3)
        u = t / (n - 1)
        if kind == 0:
            cx, cy = 0.35 + 0.2 * u, 0.6
        elif kind == 1:
            cx, cy = 0.4, 0.75 - 0.35 * u
        else:
            cx, cy = 0.4 + 0.08 * np.cos(6.28 * u), 0.55 + 0.08 * np.sin(6.28 * u)
        hand = np.zeros((21, 3), np.float32)
        hand[0, :2] = (cx, cy)
        spread = 0.02 + 0.015 * kind
        for i in range(1, 21):
            f, j = (i - 1) // 4, (i - 1) % 4 + 1
            hand[i, :2] = (cx + (f - 2) * spread, cy - 0.02 * j)
        hand[:, :2] += rng.normal(0, 0.003, (21, 2))
        raw[t, :132] = pose.ravel()
        raw[t, 195:] = hand.ravel()
    return raw


def test_full_pipeline():
    rng = np.random.default_rng(0)
    labels = ["HELLO", "YES", "THANK-YOU"]
    for k, lab in enumerate(labels):
        for _ in range(8):
            data_store.save_sample(synth_sequence(k, rng), lab, "word", fps=15)
    data_store.save_sample(np.concatenate([synth_sequence(0, rng), synth_sequence(1, rng)]), "HELLO YES", "sentence")
    s = data_store.summary()
    assert s["categories"]["word"]["count"] == 24 and s["categories"]["sentence"]["count"] == 1

    raw, _ = data_store.load_sample(data_store.list_samples("word")[0]["id"])
    assert frames_to_features(raw).shape == (24, FEATURE_DIM)

    from ml import evaluate, train
    from ml.paths import CTC_CKPT, ISOLATED_CKPT
    from ml.predict import CTCPredictor, IsolatedPredictor

    # synthetic classes differ only by movement direction, which mirroring would erase
    assert train.main(["--task", "isolated", "--epochs", "25", "--arch", "gru", "--categories", "word", "--mirror-prob", "0"]) == 0
    assert ISOLATED_CKPT.exists()
    for arch in ("lstm", "transformer"):
        assert train.main(["--task", "isolated", "--epochs", "2", "--arch", arch, "--categories", "word",
                           "--output", str(ISOLATED_CKPT.with_name(f"iso_{arch}.pt"))]) == 0
    assert evaluate.main(["--task", "isolated"]) == 0
    p = IsolatedPredictor.load()
    label, conf, _ = p.predict(synth_sequence(1, rng), aspect=0.75)  # same camera aspect as the stored samples
    assert label == "YES", (label, conf)

    assert train.main(["--task", "ctc", "--epochs", "3", "--synthetic", "64", "--arch", "gru"]) == 0
    assert CTC_CKPT.exists()
    CTCPredictor.load().decode(np.concatenate([synth_sequence(0, rng), synth_sequence(2, rng)]))
    assert evaluate.main(["--task", "ctc"]) == 0

    # continuous engine: two signs separated by a hands-down pause -> two commits, no per-frame spam
    from app.recognition.engine import EngineConfig, RecognitionEngine

    eng = RecognitionEngine(p, None, EngineConfig(mode="isolated", confidence_threshold=0.5))
    rest = np.zeros((10, RAW_DIM), np.float32)
    commits = []
    for seq in (synth_sequence(0, rng, 30), rest, synth_sequence(2, rng, 30), rest):
        for f in seq:
            commits += eng.step(f, bool(np.abs(f[132:]).sum() > 0), aspect=0.75)["commits"]
    glosses = [c["gloss"] for c in commits]
    assert glosses == ["HELLO", "THANK-YOU"], glosses


def test_nlp_fallback():
    from nlp import registry

    r = registry.text_to_gloss().translate("What is your name?")
    assert [g.gloss for g in r.glosses] == ["YOUR", "NAME", "WHAT"] and r.is_fallback
    assert registry.gloss_to_text().translate(["YOU", "LIVE", "WHERE"]).text == "Where do you live?"
    t = registry.text_to_gloss().translate("My friend Zubin")
    assert any(g.kind == "fingerspell" and g.letters == list("ZUBIN") for g in t.glosses)


if __name__ == "__main__":
    test_nlp_fallback()
    test_full_pipeline()
    print("ALL TESTS PASSED")
