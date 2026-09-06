#!/usr/bin/env python3
"""Train DistilBERT on the language-model labels and evaluate on the gold set.

This is the second half of the labelling-function comparison. The first half
trained on keyword labels and reached 39.20% against hand-annotated ground
truth. This trains the same architecture, with the same hyperparameters, on the
same number of examples, and measures it on the same 398 messages. The only
thing that differs is where the training labels came from.

Also trains TF-IDF with logistic regression on the same labels, since a large
gain there would show the improvement comes from the labels rather than from
anything specific to the transformer.

Runs on CPU in a few minutes for 10,000 examples, or on a Colab GPU in under a
minute. It does not need the splits/ directory: the labelled file is the input.

Usage:
  python3 11_train_on_llm_labels.py
  python3 11_train_on_llm_labels.py --epochs 4 --batch-size 16
"""
from __future__ import annotations

import argparse
import csv
import inspect
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LABELLED = ROOT / "data" / "llm_labelled.csv"
GOLD = ROOT / "data" / "gold" / "gold_labels_final.csv"
OUT = ROOT / "results" / "11_llm_label_training.json"
MODELS = ROOT / "models" / "distilbert_llm_labels"
SEED = 42


def load():
    rows = [r for r in csv.DictReader(open(LABELLED))
            if r["clean_text"].strip() and r["intent"].strip()]
    gold = [r for r in csv.DictReader(open(GOLD))
            if r["human_intent"].strip() and r["human_intent"].strip() != "unsure"]

    # Guard against leakage: nothing in training may appear in the test set.
    gset = {r["clean_text"] for r in gold}
    before = len(rows)
    rows = [r for r in rows if r["clean_text"] not in gset]
    if before != len(rows):
        print(f"  removed {before-len(rows)} training rows found in the gold set")

    labels = sorted({r["intent"] for r in rows} | {r["human_intent"] for r in gold})
    return rows, gold, labels


def report(name, truth, pred, labels):
    from sklearn.metrics import accuracy_score, f1_score, classification_report
    acc = accuracy_score(truth, pred)
    f1 = f1_score(truth, pred, average="macro", zero_division=0)
    rep = classification_report(truth, pred, labels=labels, output_dict=True,
                                zero_division=0)
    per = {k: {"precision": round(v["precision"], 4),
               "recall": round(v["recall"], 4),
               "f1-score": round(v["f1-score"], 4),
               "support": int(v["support"])}
           for k, v in rep.items() if k in labels}
    print(f"  {name:28} accuracy {acc*100:6.2f}%   macro-F1 {f1:.4f}")
    return {"accuracy": round(acc, 4), "macro_f1": round(f1, 4), "per_class": per}


def train_tfidf(rows, gold):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    t0 = time.time()
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                  max_features=50000, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, random_state=SEED, n_jobs=-1)),
    ])
    pipe.fit([r["clean_text"] for r in rows], [r["intent"] for r in rows])
    pred = pipe.predict([r["clean_text"] for r in gold])
    return pred, round(time.time() - t0, 1)


def train_distilbert(rows, gold, labels, epochs, bs, force_device=None):
    """Plain PyTorch training loop.

    The Hugging Face Trainer needs `accelerate`, which is awkward to install on
    some Python builds and adds nothing here: this is single-device supervised
    fine-tuning with a linear schedule, which is a few lines written directly.
    Hyperparameters match Section 6.3 exactly.
    """
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, get_linear_schedule_with_warmup)

    l2i = {l: i for i, l in enumerate(labels)}
    ck = "distilbert-base-uncased"
    tok = AutoTokenizer.from_pretrained(ck)

    class DS(Dataset):
        def __init__(self, texts, ys):
            self.enc = tok(texts, truncation=True, max_length=128)
            self.y = ys

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            d = {k: v[i] for k, v in self.enc.items()}
            d["labels"] = self.y[i]
            return d

    coll = DataCollatorWithPadding(tok)
    tr = DataLoader(DS([r["clean_text"] for r in rows],
                       [l2i[r["intent"]] for r in rows]),
                    batch_size=bs, shuffle=True, collate_fn=coll)
    te = DataLoader(DS([r["clean_text"] for r in gold],
                       [l2i[r["human_intent"]] for r in gold]),
                    batch_size=bs * 2, shuffle=False, collate_fn=coll)

    # Apple Silicon exposes an MPS backend, but it shares the machine's RAM and
    # will abort mid-run with kIOGPUCommandBufferCallbackErrorOutOfMemory when
    # that runs short. CPU is slower but cannot fail that way, so it is worth
    # having as an explicit choice rather than a fallback.
    if force_device:
        dev = force_device
    elif torch.cuda.is_available():
        dev = "cuda"
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        dev = "mps"
    else:
        dev = "cpu"
    print(f"  device: {dev}  batch size: {bs}")

    torch.manual_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(
        ck, num_labels=len(labels),
        id2label={i: l for l, i in l2i.items()}, label2id=l2i).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    total = len(tr) * epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)

    t0 = time.time()
    model.train()
    step = 0
    for ep in range(epochs):
        run = 0.0
        for batch in tr:
            batch = {k: v.to(dev) for k, v in batch.items()}
            out = model(**batch)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            run += out.loss.item(); step += 1
            if step % 50 == 0:
                print(f"    epoch {ep+1}/{epochs}  step {step}/{total}  "
                      f"loss {run/50:.4f}", flush=True)
                run = 0.0

    model.eval()
    preds = []
    with torch.no_grad():
        for batch in te:
            batch = {k: v.to(dev) for k, v in batch.items()}
            logits = model(**{k: v for k, v in batch.items() if k != "labels"}).logits
            preds.extend(logits.argmax(-1).cpu().tolist())
    pred = [labels[i] for i in preds]

    MODELS.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MODELS); tok.save_pretrained(MODELS)
    return pred, round(time.time() - t0, 1), dev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=None,
                    help="labelled CSV to train on "
                         "(default: data/llm_labelled.csv)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", choices=["cpu", "mps", "cuda"], default=None,
                    help="force a device; use cpu if MPS runs out of memory")
    args = ap.parse_args()

    import random
    random.seed(SEED); np.random.seed(SEED)

    global LABELLED
    if args.labels:
        LABELLED = Path(args.labels)
        if not LABELLED.is_absolute():
            LABELLED = ROOT / args.labels
    print(f"labels from {LABELLED.name}")
    rows, gold, labels = load()
    truth = [r["human_intent"] for r in gold]
    print(f"training rows {len(rows):,} | gold {len(gold)} | classes {len(labels)}")
    print("training label distribution:",
          dict(Counter(r["intent"] for r in rows).most_common()))
    print()

    res = {"step": "11_llm_label_training",
           "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "n_train": len(rows), "n_gold": len(gold), "seed": SEED,
           "labels_from": f"qwen2.5:7b, file {LABELLED.name} "
                          f"({'few-shot' if 'fewshot' in LABELLED.name else 'zero-shot'} prompt)",
           "models": {}}

    pred, secs = train_tfidf(rows, gold)
    res["models"]["tfidf_lr_llm_labels"] = {**report("TF-IDF + LR", truth, pred, labels),
                                            "seconds": secs}

    pred, secs, dev = train_distilbert(rows, gold, labels, args.epochs,
                                       args.batch_size, args.device)
    res["models"]["distilbert_llm_labels"] = {
        **report("DistilBERT", truth, pred, labels),
        "seconds": secs, "device": dev, "epochs": args.epochs}

    OUT.write_text(json.dumps(res, indent=2))

    prev = json.loads((ROOT / "results" / "02_gold_evaluation.json").read_text())
    zs = json.loads((ROOT / "results" / "09_llm_zeroshot.json").read_text())
    new = res["models"]["distilbert_llm_labels"]["accuracy"] * 100
    old = prev["models"]["distilbert_onnx_int8"]["accuracy"] * 100

    print("\n" + "=" * 62)
    print("  SAME MODEL, SAME HYPERPARAMETERS, DIFFERENT TRAINING LABELS")
    print("=" * 62)
    print(f"  keyword rules as labels        {old:6.2f}%")
    print(f"  language model as labels       {new:6.2f}%")
    print(f"  change                         {new-old:+6.2f} points")
    print()
    print(f"  zero-shot language model       {zs['accuracy']*100:6.2f}%  "
          f"(~330 ms per message)")
    print(f"  annotator against themselves    66.50%  <- ceiling")
    print("=" * 62)
    print(f"\n-> {OUT}")
    print("\nSend this output back.")


if __name__ == "__main__":
    main()
