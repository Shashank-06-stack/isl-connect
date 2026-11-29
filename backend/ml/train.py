"""Train the custom ISL recognition models on the collected landmark dataset.

Examples (run from the ``backend`` folder):

    # isolated signs: alphabet + words (+ optional background/idle class)
    python -m ml.train --task isolated --arch lstm --epochs 80

    # alphabet only, transformer encoder
    python -m ml.train --task isolated --categories alphabet --arch transformer

    # continuous recognition (BiGRU + CTC) on sentence recordings + synthetic concatenations
    python -m ml.train --task ctc --arch gru --synthetic 3000
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .checkpoint import save_checkpoint
from .ctc_decode import edit_distance, greedy_decode
from .dataset import ContinuousSignDataset, IsolatedSignDataset, collate_ctc, load_records
from .features import FEATURE_DIM, correct_aspect
from .models import ARCHITECTURES, ModelConfig, build_model
from .paths import CHECKPOINT_DIR, CTC_CKPT, ISOLATED_CKPT, REPORT_DIR

JSON = False


def emit(event: str, **data):
    """Progress output. With --json-progress each line is machine-readable (used by the web UI)."""
    if JSON:
        print(json.dumps({"event": event, **data}), flush=True)
    else:
        msg = " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in data.items())
        print(f"[{event}] {msg}", flush=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def session_split(records, val_frac):
    """Per class, hold out the LAST-recorded fraction (sorted by source path / camera file number).
    Consecutive camera files usually come from one session/signer, so this approximates a session holdout and
    is much stricter than a random split (which puts near-identical repeat takes on both sides)."""
    import re as _re
    by_label = {}
    for r in records:
        by_label.setdefault(r["meta"]["label"], []).append(r)
    key = lambda r: [int(t) if t.isdigit() else t for t in _re.split(r"(\d+)", r["meta"].get("source", "") + r["meta"]["id"])]
    train, val = [], []
    for recs in by_label.values():
        recs = sorted(recs, key=key)
        n_val = int(round(len(recs) * val_frac)) if len(recs) >= 3 else 0
        train += recs[: len(recs) - n_val]
        val += recs[len(recs) - n_val:]
    return train, val


def stratified_split(records, val_frac, seed):
    """Per-class split; classes with < 3 samples stay entirely in training."""
    by_label = {}
    for r in records:
        by_label.setdefault(r["meta"]["label"], []).append(r)
    rng = random.Random(seed)
    train, val = [], []
    for recs in by_label.values():
        rng.shuffle(recs)
        n_val = int(round(len(recs) * val_frac)) if len(recs) >= 3 else 0
        val += recs[:n_val]
        train += recs[n_val:]
    return train, val


# ------------------------------------------------------------------- isolated
def _apply_aspect(records, args):
    """aspect_correct: put every recording in true proportions (y * height/width) before features."""
    if not args.aspect_correct:
        return
    for r in records:
        if r.get("aspect"):
            r["raw"] = correct_aspect(r["raw"], r["aspect"])
    seen = Counter(round(r["aspect"], 3) if r.get("aspect") else None for r in records)
    emit("info", message=f"aspect correction applied (height/width: count) {dict(seen)}")


def _load_replay_pack(per_class: int, rng, skip_labels: set) -> list[dict]:
    """Public recordings shipped in ml/replay_pack.npz (see tools/build_replay_pack.py)."""
    path = Path(__file__).resolve().parent / "replay_pack.npz"
    if not path.exists():
        return []
    import json as _json

    with np.load(path) as z:
        metas = _json.loads(str(z["meta"]))
        by_label = {}
        for m in metas:
            if m["label"] not in skip_labels:
                by_label.setdefault(m["label"], []).append(m)
        out = []
        for _lab, ms in sorted(by_label.items()):
            rng.shuffle(ms)
            for m in ms[:per_class]:
                meta = {"id": f"pack-{m['key']}", "label": m["label"], "category": m["category"],
                        "source": "import:replay-pack/" + m["source"].replace("import:", ""), "fps": m.get("fps")}
                out.append({"raw": z[m["key"]].astype(np.float32), "meta": meta, "aspect": m.get("aspect")})
    return out


def _is_own(rec) -> bool:
    """the user's own recordings (Dataset Collection page) - everything not imported from a public dataset"""
    return not rec["meta"].get("source", "").startswith("import:")


def _finetune_setup(args, records, labels):
    """Fine-tune mode: start from an existing checkpoint and train briefly on the user's own recordings
    plus a small replay sample of the public data per class (so the other signs are not forgotten)."""
    out = args.output or (CHECKPOINT_DIR / f"{args.name}.pt" if args.name else ISOLATED_CKPT)
    args.init = str(args.init or out)
    if not Path(args.init).exists():
        emit("error", message=f"fine-tune needs an existing model ({args.init}); train the full model first")
        return None, records, labels
    base = torch.load(args.init, map_location="cpu", weights_only=False)
    targs = base.get("train_args") or {}
    args.aspect_correct = bool(targs.get("aspect_correct", False))  # must match the model being fine-tuned
    args.close_prob = float(targs.get("close_prob", 0.0) or 0.0)  # keep close-to-camera robustness
    args.seq_len = base.get("seq_len") or args.seq_len
    args.hand_only = bool(targs.get("hand_only", args.hand_only))
    own = [r for r in records if _is_own(r)]
    if not own:
        emit("error", message="no own recordings found - record some signs on the Dataset Collection page first")
        return None, records, labels
    rng = random.Random(args.seed)
    by_label = {}
    for r in records:
        if not _is_own(r):
            by_label.setdefault(r["meta"]["label"], []).append(r)
    replay = []
    for _lab, recs in sorted(by_label.items()):
        rng.shuffle(recs)
        replay += recs[: args.replay]
    if len(by_label) < len(base["labels"]) // 2:
        # fresh install: the public dataset is not here, use the replay pack shipped with the code
        pack = _load_replay_pack(args.replay, rng, set(by_label))
        if pack:
            emit("info", message=f"public dataset not found locally: using {len(pack)} recordings from the replay pack")
        replay += pack
    if not replay:
        emit("error", message="no public recordings available to mix in (replay pack missing), so fine-tuning "
                              "would make the model forget the other signs; your recordings still work directly")
        return None, records, labels
    labels = sorted(set(base["labels"]) | {r["meta"]["label"] for r in own + replay})
    new = sorted({r["meta"]["label"] for r in own} - set(base["labels"]))
    emit("info", message=f"fine-tuning {Path(args.init).name}: {len(own)} own recordings "
                         f"({len({r['meta']['label'] for r in own})} signs), {len(replay)} replay samples"
                         + (f", new signs added: {', '.join(new)}" if new else ""))
    return base, own + replay, labels


def _transfer_weights(model, base, labels):
    """copy every matching tensor; the output layer is copied row-by-row by label so new signs can be added"""
    old_state, state = base["state_dict"], model.state_dict()
    old_idx = {l: i for i, l in enumerate(base["labels"])}
    out_w = [k for k in state if k.startswith("head.") and k.endswith(".weight")][-1]
    out_b = out_w[: -len("weight")] + "bias"
    for k, v in old_state.items():
        if k in (out_w, out_b) or k not in state:
            continue
        if state[k].shape == v.shape:
            state[k] = v.clone()
    for i, lab in enumerate(labels):
        if lab in old_idx:
            state[out_w][i] = old_state[out_w][old_idx[lab]]
            state[out_b][i] = old_state[out_b][old_idx[lab]]
    model.load_state_dict(state)


def train_isolated(args):
    cats = [c.strip() for c in args.categories.split(",") if c.strip()]
    records = load_records(cats)
    counts = Counter(r["meta"]["label"] for r in records)
    keep = {l for l, n in counts.items() if n >= args.min_samples}
    dropped = sorted(set(counts) - keep)
    if dropped:
        emit("warning", message=f"skipping classes with < {args.min_samples} samples: {', '.join(dropped)}")
    records = [r for r in records if r["meta"]["label"] in keep]
    labels = sorted(keep)
    if len(labels) < 2:
        emit("error", message="need at least 2 classes with enough samples to train a classifier")
        return 2
    base = None
    if args.finetune:
        base, records, labels = _finetune_setup(args, records, labels)
        if base is None:
            return 2
    _apply_aspect(records, args)
    l2i = {l: i for i, l in enumerate(labels)}
    if args.finetune:  # hold out some of the user's own takes AND some replay samples, separately
        own = [r for r in records if _is_own(r)]
        rep = [r for r in records if not _is_own(r)]
        (otr, ova), (rtr, rva) = (stratified_split(own, args.val_split, args.seed),
                                  stratified_split(rep, args.val_split, args.seed))
        train_recs, val_recs = otr + rtr, ova + rva
        own_val_ids = {r["meta"]["id"] for r in ova}
    else:
        train_recs, val_recs = (session_split(records, args.val_split) if args.split == "session"
                                else stratified_split(records, args.val_split, args.seed))
        own_val_ids = set()
    emit("data", split="finetune" if args.finetune else args.split, classes=len(labels), train=len(train_recs),
         val=len(val_recs), categories=",".join(cats))

    if args.finetune:  # show the user's own takes more often than the replay sample
        train_recs = train_recs + [r for r in train_recs if _is_own(r)] * 2
    train_ds = IsolatedSignDataset(train_recs, l2i, args.seq_len, augment=True, seed=args.seed,
                                   hand_only=args.hand_only, mirror_prob=args.mirror_prob,
                                   close_prob=args.close_prob if args.aspect_correct else 0.0)
    val_ds = IsolatedSignDataset(val_recs or train_recs, l2i, args.seq_len, augment=False, hand_only=args.hand_only)
    tl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0, drop_last=len(train_ds) > args.batch)
    vl = DataLoader(val_ds, batch_size=args.batch, shuffle=False)

    if base is not None:
        cfg = ModelConfig(**dict(base["model_config"], num_classes=len(labels)))
        model = build_model("isolated", cfg)
        _transfer_weights(model, base, labels)
    else:
        cfg = ModelConfig(FEATURE_DIM, len(labels), args.arch, args.hidden, args.layers, args.dropout)
        model = build_model("isolated", cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * max(1, len(tl)))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    def own_accuracy():
        """accuracy on the user's own held-out takes only (fine-tune mode)"""
        recs = [r for r in val_recs if r["meta"]["id"] in own_val_ids]
        if not recs:
            return None
        ds = IsolatedSignDataset(recs, l2i, args.seq_len, augment=False, hand_only=args.hand_only)
        c = 0
        with torch.no_grad():
            for x, y in DataLoader(ds, batch_size=args.batch):
                c += (model(x).argmax(1) == y).sum().item()
        return c / len(recs)

    def fmt(v):
        return "n/a (too few takes to hold any out)" if v is None else f"{v:.3f}"

    best, best_state, stale, history, best_val_acc = -1.0, None, 0, [], 0.0
    if base is not None:
        model.eval()
        emit("info", message=f"before fine-tuning: accuracy on your held-out takes = {fmt(own_accuracy())}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, correct, n = 0.0, 0, 0
        for x, y in tl:
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
        model.eval()
        vc, vn, vloss = 0, 0, 0.0
        with torch.no_grad():
            for x, y in vl:
                logits = model(x)
                vloss += loss_fn(logits, y).item() * len(y)
                vc += (logits.argmax(1) == y).sum().item()
                vn += len(y)
        val_acc = vc / max(vn, 1)
        row = dict(epoch=epoch, epochs=args.epochs, loss=tot / max(n, 1), acc=correct / max(n, 1),
                   val_loss=vloss / max(vn, 1), val_acc=val_acc)
        score = val_acc
        if base is not None:
            # fine-tune: weigh the user's own held-out takes equally with the replay set (which keeps the other
            # signs from being forgotten), otherwise the much larger replay set dominates model selection
            own_acc = own_accuracy()
            if own_acc is not None:
                n_own = len(own_val_ids)
                rep_acc = (vc - own_acc * n_own) / max(vn - n_own, 1)
                row.update(own_val_acc=own_acc)
                score = 0.5 * own_acc + 0.5 * rep_acc
        history.append(row)
        emit("epoch", **row)
        if score > best + 1e-4:
            best, stale, best_val_acc = score, 0, val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                emit("info", message=f"early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    metrics = {"val_accuracy": best_val_acc, "num_train": len(train_recs), "num_val": len(val_recs),
               "validation_is_train_set": not val_recs}
    out = args.output or (CHECKPOINT_DIR / f"{args.name}.pt" if args.name else ISOLATED_CKPT)
    if base is not None:
        model.eval()
        own_acc = own_accuracy()
        metrics.update(finetuned=True, base_checkpoint=str(args.init), own_val_accuracy=own_acc,
                       own_samples=sum(_is_own(r) for r in records))
        emit("info", message=f"after fine-tuning: accuracy on your held-out takes = {fmt(own_acc)}")
        if Path(out).exists():  # keep the model we started from
            backup = CHECKPOINT_DIR / "experiments" / f"{Path(out).stem}_before_finetune.pt"
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(out, backup)
            emit("info", message=f"previous model backed up to {backup}")
    save_checkpoint(out, "isolated", model, cfg, labels, seq_len=args.seq_len, metrics=metrics,
                    train_args=vars(args), val_ids=[r["meta"]["id"] for r in val_recs])
    (REPORT_DIR / f"train_{args.name or 'isolated'}_history.json").write_text(json.dumps(history, indent=1))
    emit("done", checkpoint=str(out), val_acc=best_val_acc, classes=len(labels))
    return 0


# ------------------------------------------------------------------------ ctc
def evaluate_ctc(model, loader, labels):
    model.eval()
    errs, toks, exact, n = 0, 0, 0, 0
    with torch.no_grad():
        for x, lengths, targets, tlen in loader:
            lp = model(x, lengths).numpy()
            lengths = model.out_lengths(lengths)
            offset = 0
            for i in range(len(x)):
                ref = targets[offset: offset + tlen[i]].tolist()
                offset += int(tlen[i])
                hyp = [c for c, *_ in greedy_decode(lp[i, : lengths[i]])]
                errs += edit_distance(ref, hyp)
                toks += len(ref)
                exact += int(ref == hyp)
                n += 1
    return {"wer": errs / max(toks, 1), "sentence_acc": exact / max(n, 1)}


def train_ctc(args):
    sent = load_records(["sentence"])
    # synthetic sequences use word recordings only (alphabet photos have no body pose -> different distribution)
    iso = load_records(["word"]) if args.synthetic > 0 else []
    _apply_aspect(sent + iso, args)
    vocab = set()
    for r in sent:
        vocab.update(r["meta"]["glosses"])
    counts = Counter(r["meta"]["label"] for r in iso)
    iso = [r for r in iso if counts[r["meta"]["label"]] >= args.min_samples]
    vocab.update(r["meta"]["label"] for r in iso)
    labels = sorted(vocab)
    if not labels or (not sent and len(iso) < 4):
        emit("error", message="no continuous data: record 'sentence' samples or isolated signs for synthetic sequences")
        return 2
    g2i = {g: i for i, g in enumerate(labels)}

    # per-sentence split: every validation sentence also has recordings in training (held-out *recordings*,
    # not unseen sentences - most corpus glosses occur in a single sentence, so unseen-sentence testing
    # would measure nothing meaningful).
    sent_train, sent_val = stratified_split(sent, args.val_split, args.seed) if len(sent) >= 5 else (sent, [])
    iso_train, iso_val = stratified_split(iso, args.val_split, args.seed) if iso else ([], [])
    train_ds = ContinuousSignDataset(sent_train, iso_train, g2i, synthetic=args.synthetic, augment=True, seed=args.seed)
    # model selection on REAL held-out sentences when available (synthetic sequences are easier and flatter WER)
    val_ds = ContinuousSignDataset(sent_val, iso_val or iso_train, g2i,
                                   synthetic=0 if sent_val else (max(50, args.synthetic // 10) if iso else 0),
                                   augment=False, seed=args.seed + 1)
    if len(val_ds) == 0:
        val_ds = ContinuousSignDataset(sent_train, [], g2i)
    emit("data", vocab=len(labels), real_sentences=len(sent), synthetic=args.synthetic,
         train=len(train_ds), val=len(val_ds))
    tl = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate_ctc)
    vl = DataLoader(val_ds, batch_size=args.batch, shuffle=False, collate_fn=collate_ctc)

    cfg = ModelConfig(FEATURE_DIM, len(labels), args.arch, args.hidden, args.layers, args.dropout, bidirectional=True,
                      subsample=args.subsample)
    model = build_model("ctc", cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * max(1, len(tl)))
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    best, best_state, stale, history = 1e9, None, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for x, lengths, targets, tlen in tl:
            opt.zero_grad()
            lp = model(x, lengths)  # (B, T, C)
            loss = ctc(lp.transpose(0, 1), targets, model.out_lengths(lengths), tlen)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item()
            nb += 1
        m = evaluate_ctc(model, vl, labels)
        row = dict(epoch=epoch, epochs=args.epochs, loss=tot / max(nb, 1), val_wer=m["wer"], val_sentence_acc=m["sentence_acc"])
        history.append(row)
        emit("epoch", **row)
        if m["wer"] < best - 1e-4:
            best, stale = m["wer"], 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                emit("info", message=f"early stopping at epoch {epoch}")
                break
    model.load_state_dict(best_state)
    metrics = {"val_wer": best, "real_sentences": len(sent), "synthetic_per_epoch": args.synthetic,
               "val_has_real_sentences": bool(sent_val)}
    out = args.output or CTC_CKPT
    save_checkpoint(out, "ctc", model, cfg, labels, seq_len=None, metrics=metrics, train_args=vars(args),
                    val_ids=[r["meta"]["id"] for r in sent_val])
    (REPORT_DIR / "train_ctc_history.json").write_text(json.dumps(history, indent=1))
    emit("done", checkpoint=str(out), val_wer=best, vocab=len(labels))
    return 0


def main(argv=None):
    global JSON
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=["isolated", "ctc"], default="isolated")
    p.add_argument("--arch", choices=ARCHITECTURES, default="lstm")
    p.add_argument("--categories", default="word,background", help="isolated task: dataset categories (alphabet has its own hand-shape model: --name alphabet --hand-only)")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--seq-len", type=int, default=32, help="isolated task: frames per resampled sequence")
    p.add_argument("--val-split", type=float, default=0.2)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--min-samples", type=int, default=2, help="minimum samples per class")
    p.add_argument("--synthetic", type=int, default=1500, help="ctc task: synthetic concatenated sequences per epoch")
    p.add_argument("--subsample", type=int, default=2, help="ctc task: temporal stride of the model front-end")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split", choices=["random", "session"], default="random",
                   help="isolated: random stratified split, or hold out the last-recorded videos per class")
    p.add_argument("--hand-only", action="store_true", help="isolated: hand-shape features only (fingerspelling)")
    p.add_argument("--mirror-prob", type=float, default=0.5, help="probability of left/right mirror augmentation")
    p.add_argument("--name", default=None, help="checkpoint name, e.g. 'alphabet' -> ml/checkpoints/alphabet.pt")
    p.add_argument("--output", default=None, help="checkpoint path (default ml/checkpoints/<task>.pt)")
    p.add_argument("--json-progress", action="store_true")
    p.add_argument("--close-prob", type=float, default=0.0,
                   help="probability of simulating a signer sitting close to the camera (needs aspect correction)")
    p.add_argument("--no-aspect-correct", dest="aspect_correct", action="store_false",
                   help="do not convert landmarks to true proportions (models trained before this option)")
    p.add_argument("--finetune", action="store_true",
                   help="isolated: quick update of an existing model with your own recordings (minutes, not hours)")
    p.add_argument("--init", default=None, help="fine-tune: checkpoint to start from (default: the output checkpoint)")
    p.add_argument("--replay", type=int, default=4, help="fine-tune: public-dataset samples per class mixed in")
    args = p.parse_args(argv)
    if args.finetune:  # small steps from the trained model, unless explicitly overridden
        given = set(argv if argv is not None else sys.argv[1:])
        if "--lr" not in given:
            args.lr = 5e-4
        if "--epochs" not in given:
            args.epochs = 15
        if "--patience" not in given:
            args.patience = 6
    JSON = args.json_progress
    set_seed(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    t0 = time.time()
    emit("start", task=args.task, arch=args.arch)
    code = train_isolated(args) if args.task == "isolated" else train_ctc(args)
    emit("finished", seconds=round(time.time() - t0, 1), code=code)
    return code


if __name__ == "__main__":
    sys.exit(main())
