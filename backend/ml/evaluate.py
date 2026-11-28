"""Evaluate trained checkpoints.

    python -m ml.evaluate --task isolated            # held-out validation split saved at training time
    python -m ml.evaluate --task isolated --all      # every sample in the dataset (optimistic!)
    python -m ml.evaluate --task ctc

Isolated: accuracy, macro/weighted precision, recall, F1, per-class report and confusion matrix.
CTC (continuous): gloss error rate (WER over glosses), sentence accuracy, and the same
classification metrics computed per sign for isolated samples run through the CTC model.
Reports are written to ml/reports/ as JSON (and confusion_matrix_<task>.png if matplotlib is available).
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from . import data_store
from .ctc_decode import edit_distance
from .paths import CHECKPOINT_DIR, CTC_CKPT, ISOLATED_CKPT, REPORT_DIR
from .predict import CTCPredictor, IsolatedPredictor


def _select(ids, categories, use_all):
    metas = [m for m in data_store.list_samples() if m["category"] in categories]
    if not use_all:
        ids = set(ids)
        metas = [m for m in metas if m["id"] in ids]
    return metas


def classification_report(y_true, y_pred, labels):
    acc = accuracy_score(y_true, y_pred)
    out = {"accuracy": acc, "num_samples": len(y_true)}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=avg, zero_division=0)
        out[avg] = {"precision": p, "recall": r, "f1": f}
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    out["per_class"] = {l: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                        for i, l in enumerate(labels)}
    out["labels"] = labels
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return out


def save_plot(report, task):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    cm = np.array(report["confusion_matrix"])
    labels = report["labels"]
    n = len(labels)
    big = n > 80  # hundreds of classes: cap the canvas, row-normalise, no per-cell numbers
    side = min(40.0, max(5.0, n * (0.08 if big else 0.45)))
    path = REPORT_DIR / f"confusion_matrix_{task}.png"
    fig, ax = plt.subplots(figsize=(side, side * (1.0 if big else 0.9)))
    try:
        shown = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1) if big else cm
        ax.imshow(shown, cmap="Blues", interpolation="nearest")
        fs = 7 if not big else max(2, min(6, int(400 / n)))
        ax.set_xticks(range(n), labels, rotation=90, fontsize=fs)
        ax.set_yticks(range(n), labels, fontsize=fs)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{task} confusion matrix (acc {report['accuracy']:.3f})" + (" - row-normalised" if big else ""))
        if not big:
            for i in range(n):
                for j in range(n):
                    if cm[i, j]:
                        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=6,
                                color="white" if cm[i, j] > cm.max() / 2 else "black")
        fig.tight_layout()
        fig.savefig(path, dpi=130 if not big else 110)
    except (MemoryError, ValueError) as exc:  # a plot must never break evaluation
        print(f"confusion matrix plot skipped: {exc}")
        return None
    finally:
        plt.close(fig)
    return str(path)


def eval_isolated(args):
    ckpt = CHECKPOINT_DIR / f"{args.name}.pt" if args.name else ISOLATED_CKPT
    if not ckpt.exists():
        print(f"No checkpoint {ckpt}. Train first: python -m ml.train --task isolated")
        return None
    pred = IsolatedPredictor.load(ckpt)
    cats = pred.payload["train_args"].get("categories", "alphabet,word,background").split(",")
    metas = _select(pred.payload.get("val_ids", []), cats, args.all)
    metas = [m for m in metas if m["label"] in pred.labels]
    if not metas:
        print("No held-out samples stored in the checkpoint (dataset too small for a split). Use --all.")
        return None
    y_true, y_pred, sources = [], [], []
    for m in metas:
        raw, _ = data_store.load_path(m["path"])
        y_true.append(m["label"])
        y_pred.append(pred.predict(raw, aspect=data_store.sample_aspect(m, raw))[0])
        src = m.get("source", "webapp")
        sources.append(src.split("/")[0] if src.startswith("import:") else "webapp")
    report = classification_report(y_true, y_pred, pred.labels)
    # accuracy per data source - shows whether one (e.g. near-duplicate video frames) inflates the total
    report["by_source"] = {
        s: {"n": sum(1 for x in sources if x == s),
            "accuracy": sum(t == p for t, p, x in zip(y_true, y_pred, sources) if x == s) / sum(1 for x in sources if x == s)}
        for s in sorted(set(sources))}
    report["split"] = "all" if args.all else "held-out validation"
    report["confusion_matrix_png"] = save_plot(report, args.name or "isolated")
    return report


def eval_ctc(args):
    if not CTC_CKPT.exists():
        print("No CTC checkpoint. Train first: python -m ml.train --task ctc")
        return None
    pred = CTCPredictor.load()
    report = {"split": "all" if args.all else "held-out validation"}
    sent = _select(pred.payload.get("val_ids", []), ["sentence"], args.all)
    if sent:
        errs = toks = exact = 0
        examples = []
        for m in sent:
            raw, _ = data_store.load_path(m["path"])
            hyp = [g for g, *_ in pred.decode(raw, aspect=data_store.sample_aspect(m, raw))]
            ref = m["glosses"]
            errs += edit_distance(ref, hyp)
            toks += len(ref)
            exact += int(ref == hyp)
            examples.append({"ref": " ".join(ref), "hyp": " ".join(hyp)})
        report.update({"gloss_error_rate": errs / max(toks, 1), "sentence_accuracy": exact / len(sent),
                       "num_sentences": len(sent), "examples": examples[:50]})
    # isolated recordings through the continuous model (single-sign sequences)
    iso = [m for m in data_store.list_samples() if m["category"] == "word" and m["label"] in pred.labels]
    if iso:
        y_true, y_pred = [], []
        for m in iso:
            raw, _ = data_store.load_path(m["path"])
            hyp = pred.decode(raw, aspect=data_store.sample_aspect(m, raw))
            y_true.append(m["label"])
            y_pred.append(max(hyp, key=lambda t: t[1])[0] if hyp else "<none>")
        rep = classification_report(y_true, y_pred, pred.labels)
        rep["note"] = "isolated samples include training data - optimistic"
        report["isolated_through_ctc"] = rep
        report["confusion_matrix_png"] = save_plot(rep, "ctc")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["isolated", "ctc"], default="isolated")
    p.add_argument("--name", default=None, help="isolated: checkpoint name (e.g. alphabet)")
    p.add_argument("--all", action="store_true", help="evaluate on every sample instead of the held-out split")
    args = p.parse_args(argv)
    report = eval_isolated(args) if args.task == "isolated" else eval_ctc(args)
    if report is None:
        return 1
    out = REPORT_DIR / f"eval_{args.name or args.task}.json"
    out.write_text(json.dumps(report, indent=1, default=float))
    if "accuracy" in report:
        for src, v in report.get("by_source", {}).items():
            print(f"  {src:40s} n={v['n']:4d}  accuracy {v['accuracy']:.4f}")
        print(f"accuracy {report['accuracy']:.4f}  macro-F1 {report['macro']['f1']:.4f}  "
              f"macro-P {report['macro']['precision']:.4f}  macro-R {report['macro']['recall']:.4f}  n={report['num_samples']}")
    if "gloss_error_rate" in report:
        print(f"gloss error rate {report['gloss_error_rate']:.4f}  sentence acc {report['sentence_accuracy']:.4f}")
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
