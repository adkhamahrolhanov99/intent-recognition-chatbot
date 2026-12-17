#!/usr/bin/env python3
"""Preliminary validation run on Banking77.

Banking77 (Casanueva et al., 2020) is a curated intent-detection benchmark:
10,003 training and 3,080 test utterances over 77 banking intents, each written
to be separable. Running the same three systems used on the Twitter data gives a
control. If the pipeline scores well here and poorly there, the difference is in
the data rather than in the implementation.

Three systems, matching the Twitter evaluation:
  1. Keyword rules built from the intent label tokens
  2. TF-IDF with logistic regression
  3. DistilBERT fine-tuned

Latency is deliberately not measured here. It is a property of the architecture
and the machine, not of the dataset, and Section 6.5 measures it on the
deployment hardware. A figure produced on a Colab runtime would not be
comparable with those, and reporting both would invite exactly the kind of
inconsistency this run exists to remove.

Colab:
    !pip -q install transformers datasets scikit-learn accelerate
    !python 07_banking77.py

Local:
    python3 07_banking77.py --only tfidf     # rules | tfidf | distilbert
"""
from __future__ import annotations

import argparse
import inspect
import io
import json
import re
import sys
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42

# PolyAI publish Banking77 as two CSVs. The HuggingFace copy is tried first
# because it is the citable source; this is the fallback when the hub is
# unreachable or the datasets library is not installed.
RAW = ("https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
       "master/banking_data/{}.csv")


def _root() -> Path:
    """Write next to the other results, wherever this script has been dropped.

    On Colab the script is uploaded to /content with no repository around it, so
    the usual parent-of-scripts assumption produces '/'. Prefer an existing
    results/ directory, then /content, then the script's own folder.
    """
    here = Path(__file__).resolve().parent
    for cand in (here.parent, here, Path.cwd()):
        if (cand / "results").is_dir():
            return cand
    if Path("/content").is_dir():
        return Path("/content")
    return here


ROOT = _root()
RESULTS = ROOT / "results"
CACHE = ROOT / "data" / "banking77"


def set_seeds():
    import random
    random.seed(SEED)
    np.random.seed(SEED)
    try:
        import torch
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)
    except ImportError:
        pass


# ---------------------------------------------------------------- data
def load_banking77() -> tuple[pd.DataFrame, pd.DataFrame]:
    CACHE.mkdir(parents=True, exist_ok=True)
    tr_p, te_p = CACHE / "train.csv", CACHE / "test.csv"
    if tr_p.exists() and te_p.exists():
        print(f"  using cached copy in {CACHE}")
        return pd.read_csv(tr_p), pd.read_csv(te_p)

    try:
        from datasets import load_dataset
        print("  fetching via HuggingFace datasets…")
        ds = load_dataset("PolyAI/banking77")
        names = ds["train"].features["label"].names
        to_df = lambda split: pd.DataFrame({
            "text": ds[split]["text"],
            "category": [names[i] for i in ds[split]["label"]],
        })
        tr, te = to_df("train"), to_df("test")
    except Exception as e:
        print(f"  datasets unavailable ({type(e).__name__}); using the CSV mirror")
        rd = lambda s: pd.read_csv(io.StringIO(
            urllib.request.urlopen(RAW.format(s), timeout=60)
            .read().decode("utf-8")))
        tr, te = rd("train"), rd("test")

    tr.to_csv(tr_p, index=False)
    te.to_csv(te_p, index=False)
    return tr, te


STOP = {"or", "and", "the", "a", "an", "is", "it", "to", "of", "my", "i",
        "in", "for", "be", "do", "does", "not", "with", "on", "at"}


def label_keywords(labels) -> dict[str, set[str]]:
    """Keyword set per intent, derived from the label itself.

    The Twitter rules were hand-written regexes over intent vocabulary. The
    analogue for 77 machine-readable labels is to split each label into tokens
    and drop function words: 'lost_or_stolen_card' -> {lost, stolen, card}.
    Deriving them mechanically keeps the baseline reproducible and free of
    per-class tuning.
    """
    out = {}
    for lab in labels:
        toks = {t for t in re.split(r"[_\W]+", lab.lower()) if t and t not in STOP}
        out[lab] = toks
    return out


def run_rules(tr, te) -> dict:
    print("\n=== Keyword rules ===")
    t0 = time.time()
    kw = label_keywords(sorted(tr["category"].unique()))
    fallback = Counter(tr["category"]).most_common(1)[0][0]

    preds = []
    for text in te["text"].fillna(""):
        words = set(re.split(r"\W+", text.lower()))
        best, score = None, 0
        for lab, toks in kw.items():
            s = len(toks & words)
            # Longer labels matched in full beat short accidental overlaps.
            if s > score or (s == score and s > 0 and best and len(toks) > len(kw[best])):
                best, score = lab, s
        preds.append(best if score > 0 else fallback)

    from sklearn.metrics import accuracy_score, f1_score
    acc = accuracy_score(te["category"], preds)
    f1 = f1_score(te["category"], preds, average="macro")
    matched = sum(1 for p in preds if p != fallback)
    print(f"  accuracy {acc*100:.2f}%  macro-F1 {f1:.4f}  "
          f"({time.time()-t0:.0f}s)")
    print(f"  matched a rule: {matched}/{len(preds)} ({matched/len(preds)*100:.1f}%)")
    return {"accuracy": acc, "macro_f1": f1,
            "coverage": matched / len(preds),
            "seconds": round(time.time() - t0, 1)}


def run_tfidf(tr, te) -> dict:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import accuracy_score, f1_score

    print("\n=== TF-IDF + Logistic Regression ===")
    t0 = time.time()
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                  max_features=50000, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, random_state=SEED, n_jobs=-1)),
    ])
    pipe.fit(tr["text"].fillna(""), tr["category"])
    pred = pipe.predict(te["text"].fillna(""))
    acc = accuracy_score(te["category"], pred)
    f1 = f1_score(te["category"], pred, average="macro")
    print(f"  accuracy {acc*100:.2f}%  macro-F1 {f1:.4f}  ({time.time()-t0:.0f}s)")
    return {"accuracy": acc, "macro_f1": f1,
            "seconds": round(time.time() - t0, 1)}


def run_distilbert(tr, te, epochs, bs) -> dict:
    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments)
    from sklearn.metrics import accuracy_score, f1_score

    print("\n=== DistilBERT fine-tuned ===")
    t0 = time.time()
    labels = sorted(tr["category"].unique())
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}

    ck = "distilbert-base-uncased"
    tok = AutoTokenizer.from_pretrained(ck)

    def prep(df):
        d = Dataset.from_pandas(pd.DataFrame({
            "text": df["text"].fillna("").tolist(),
            "labels": [label2id[c] for c in df["category"]],
        }))
        # Tokenise without padding; the collator pads each batch to its own
        # longest row, which is both correct and faster than padding to 128.
        return d.map(lambda b: tok(b["text"], truncation=True, max_length=128),
                     batched=True, remove_columns=["text"])

    dtr, dte = prep(tr), prep(te)
    model = AutoModelForSequenceClassification.from_pretrained(
        ck, num_labels=len(labels), id2label=id2label, label2id=label2id)

    def metrics(p):
        pr = p.predictions.argmax(-1)
        return {"accuracy": accuracy_score(p.label_ids, pr),
                "macro_f1": f1_score(p.label_ids, pr, average="macro")}

    # TrainingArguments has churned between transformers releases; keep only
    # what the installed version accepts so this runs unchanged on whatever
    # Colab is shipping.
    wanted = dict(
        output_dir=str(ROOT / "models" / "banking77" / "_trainer"), seed=SEED,
        num_train_epochs=epochs, per_device_train_batch_size=bs,
        per_device_eval_batch_size=bs * 2, learning_rate=2e-5,
        warmup_ratio=0.1, weight_decay=0.01, logging_steps=100,
        eval_strategy="epoch", evaluation_strategy="epoch", save_strategy="no",
        fp16=torch.cuda.is_available(), report_to=[])
    accepted = set(inspect.signature(TrainingArguments.__init__).parameters)
    kwargs = {k: v for k, v in wanted.items() if k in accepted}
    dropped = sorted(set(wanted) - set(kwargs))
    if dropped:
        print(f"  (this transformers build does not accept: {', '.join(dropped)})")

    trainer = Trainer(model=model, args=TrainingArguments(**kwargs),
                      train_dataset=dtr, eval_dataset=dte,
                      compute_metrics=metrics,
                      data_collator=DataCollatorWithPadding(tok))
    trainer.train()
    ev = trainer.evaluate()
    print(f"  accuracy {ev['eval_accuracy']*100:.2f}%  "
          f"macro-F1 {ev['eval_macro_f1']:.4f}  ({time.time()-t0:.0f}s)")
    return {"accuracy": ev["eval_accuracy"], "macro_f1": ev["eval_macro_f1"],
            "epochs": epochs, "batch_size": bs,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "seconds": round(time.time() - t0, 1)}


def write_markdown(out):
    m = out["models"]
    rows = [("Keyword rules", "rule_based"),
            ("TF-IDF + Logistic Regression", "tfidf_lr"),
            ("DistilBERT fine-tuned", "distilbert")]
    lines = [
        "# Preliminary validation on Banking77",
        "",
        f"Run {out['run_at']}. Dataset: {out['dataset']['train']:,} training and "
        f"{out['dataset']['test']:,} test utterances over "
        f"{out['dataset']['n_classes']} intents.",
        "",
        "| System | Accuracy | Macro-F1 |",
        "|---|---|---|",
    ]
    for name, key in rows:
        if key in m:
            lines.append(f"| {name} | {m[key]['accuracy']*100:.2f}% | "
                         f"{m[key]['macro_f1']:.3f} |")
    lines += ["", "Latency is not measured here; see Section 6.5, which measures "
                  "it on the deployment machine.", ""]
    p = RESULTS / "07_banking77.md"
    p.write_text("\n".join(lines))
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["rules", "tfidf", "distilbert"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    set_seeds()
    print("Loading Banking77…")
    tr, te = load_banking77()
    n_classes = tr["category"].nunique()
    print(f"  train {len(tr):,} | test {len(te):,} | {n_classes} intents")
    if n_classes != 77:
        print(f"  WARNING: expected 77 intents, found {n_classes}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "07_banking77.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    out.update({
        "step": "07_banking77",
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED,
        "dataset": {"name": "Banking77 (Casanueva et al., 2020)",
                    "train": len(tr), "test": len(te), "n_classes": n_classes},
        "note": "Preliminary validation of the pipeline on curated benchmark "
                "data. Latency is not measured here; Section 6.5 measures it on "
                "the deployment machine.",
    })
    out.setdefault("models", {})

    steps = [args.only] if args.only else ["rules", "tfidf", "distilbert"]
    for s in steps:
        if s == "rules":
            out["models"]["rule_based"] = run_rules(tr, te)
        elif s == "tfidf":
            out["models"]["tfidf_lr"] = run_tfidf(tr, te)
        elif s == "distilbert":
            out["models"]["distilbert"] = run_distilbert(
                tr, te, args.epochs, args.batch_size)
        path.write_text(json.dumps(out, indent=2))

    md = write_markdown(out)
    print(f"\n-> {path}")
    print(f"-> {md}")
    print("\nSummary")
    for k, v in out["models"].items():
        print(f"  {k:14} accuracy {v['accuracy']*100:6.2f}%   "
              f"macro-F1 {v['macro_f1']:.3f}")
    print("\nDownload results/07_banking77.json and send it back.")


if __name__ == "__main__":
    main()
