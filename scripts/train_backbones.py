#!/usr/bin/env python3
"""Train several encoder backbones and score each against the gold test set.

One command, run unattended. Each model is trained, evaluated against the
hand-annotated gold labels, and appended to results/backbones.json. A failure on
one model does not stop the others.

Evaluating inside Colab means only a small JSON comes back, rather than several
gigabytes of checkpoints.

Usage:
  python3 train_backbones.py
  python3 train_backbones.py --models roberta-base,microsoft/deberta-v3-base
  python3 train_backbones.py --epochs 2 --keep-models
"""
import argparse, gc, json, time, traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# Each entry tests a different hypothesis about why accuracy might be limited.
DEFAULT_MODELS = [
    ("microsoft/deberta-v3-base", 32),   # strongest base-size encoder
    ("vinai/bertweet-base",       32),   # pretrained on 850M tweets - domain match
    ("cardiffnlp/twitter-roberta-base", 32),  # also tweet-pretrained, other corpus
    ("google/electra-base-discriminator", 32),  # different pretraining objective
    ("roberta-large",             16),   # 3x BERT-base - does scale help?
]


def root():
    here = Path(__file__).resolve().parent
    for c in (here, here.parent, Path.cwd()):
        if (c / "splits" / "train.csv").exists():
            return c, c / "splits"
        if (c / "data" / "splits" / "train.csv").exists():
            return c, c / "data" / "splits"
    raise SystemExit("splits/train.csv not found")


ROOT, SPLITS = root()
RESULTS = ROOT / "results"
GOLD = next((p for p in (ROOT / "gold_labels_final.csv",
                         ROOT / "data" / "gold" / "gold_labels_final.csv")
             if p.exists()), None)
SEED = 42


def report(y_true, y_pred, labels):
    per, f1s = {}, []
    for l in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == l and p == l)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != l and p == l)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == l and p != l)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        per[l] = {"precision": pr, "recall": rc, "f1-score": f1,
                  "support": float(sum(1 for t in y_true if t == l))}
        f1s.append(f1)
    return {"accuracy": sum(1 for t, p in zip(y_true, y_pred) if t == p) / len(y_true),
            "macro_f1": sum(f1s) / len(f1s), "per_class": per}


def run_one(checkpoint, bs, epochs, tr, va, gold_df, id2label, label2id, keep):
    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments)
    from sklearn.metrics import accuracy_score, f1_score
    import inspect

    name = checkpoint.split("/")[-1]
    print(f"\n{'='*62}\n{checkpoint}  (batch {bs}, {epochs} epochs)\n{'='*62}", flush=True)
    t0 = time.time()

    tok = AutoTokenizer.from_pretrained(checkpoint)

    def prep(df):
        d = Dataset.from_pandas(df[["clean_text", "label"]].rename(
            columns={"clean_text": "text", "label": "labels"}))
        return d.map(lambda b: tok(b["text"], truncation=True, max_length=128),
                     batched=True, remove_columns=["text"])

    dtr, dva = prep(tr), prep(va)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, num_labels=len(id2label),
        id2label={int(k): v for k, v in id2label.items()}, label2id=label2id)

    def metrics(p):
        pr = p.predictions.argmax(-1)
        return {"accuracy": accuracy_score(p.label_ids, pr),
                "macro_f1": f1_score(p.label_ids, pr, average="macro")}

    wanted = dict(
        output_dir=f"/tmp/_tr_{name}", seed=SEED, num_train_epochs=epochs,
        per_device_train_batch_size=bs, per_device_eval_batch_size=bs * 2,
        learning_rate=2e-5, warmup_ratio=0.1, weight_decay=0.01,
        logging_steps=200, eval_strategy="epoch", evaluation_strategy="epoch",
        save_strategy="no", fp16=torch.cuda.is_available(), report_to=[])
    ok = set(inspect.signature(TrainingArguments.__init__).parameters)
    args = TrainingArguments(**{k: v for k, v in wanted.items() if k in ok})

    trainer = Trainer(model=model, args=args, train_dataset=dtr, eval_dataset=dva,
                      compute_metrics=metrics,
                      data_collator=DataCollatorWithPadding(tok))
    trainer.train()
    ev = trainer.evaluate()
    train_s = time.time() - t0

    out = {"checkpoint": checkpoint,
           "params_millions": round(sum(p.numel() for p in model.parameters()) / 1e6, 1),
           "weak_val_accuracy": round(ev["eval_accuracy"] * 100, 2),
           "weak_val_macro_f1": round(ev["eval_macro_f1"], 4),
           "epochs": epochs, "batch_size": bs,
           "train_seconds": round(train_s, 1)}
    print(f"  weak-label val accuracy {out['weak_val_accuracy']}%  "
          f"({out['params_millions']}M params, {train_s:.0f}s)", flush=True)

    # --- score against the hand-annotated gold set
    if gold_df is not None:
        model.eval()
        texts = gold_df["clean_text"].fillna("").tolist()
        preds = []
        with torch.no_grad():
            for i in range(0, len(texts), 64):
                enc = tok(texts[i:i + 64], return_tensors="pt", truncation=True,
                          max_length=128, padding=True)
                enc = {k: v.to(model.device) for k, v in enc.items()}
                preds += [model.config.id2label[int(k)]
                          for k in model(**enc).logits.argmax(-1).tolist()]
        y = gold_df["human_intent"].tolist()
        labels = sorted(set(y), key=lambda x: (x == "other", x))
        r = report(y, preds, labels)
        out["gold_accuracy"] = round(r["accuracy"] * 100, 2)
        out["gold_macro_f1"] = round(r["macro_f1"], 4)
        out["gold_per_class"] = r["per_class"]
        print(f"  GOLD accuracy {out['gold_accuracy']}%  "
              f"macro-F1 {out['gold_macro_f1']}", flush=True)

    if keep:
        d = ROOT / "models" / name
        model.save_pretrained(d); tok.save_pretrained(d)

    del model, trainer
    gc.collect()
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", help="comma-separated checkpoints (overrides default)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--keep-models", action="store_true",
                    help="save checkpoints too (large download)")
    args = ap.parse_args()

    todo = ([(m.strip(), 16 if "large" in m else 32) for m in args.models.split(",")]
            if args.models else DEFAULT_MODELS)

    tr = pd.read_csv(SPLITS / "train.csv")
    va = pd.read_csv(SPLITS / "val.csv")
    id2label = json.loads((SPLITS / "id2label.json").read_text())
    label2id = {v: int(k) for k, v in id2label.items()}
    print(f"train {len(tr):,} | val {len(va):,} | {len(id2label)} classes")

    gold_df = None
    if GOLD:
        g = pd.read_csv(GOLD, dtype=str)
        gold_df = g[g.human_intent.notna() & ~g.human_intent.isin(["", "unsure"])]
        print(f"gold test set: {len(gold_df)} hand-annotated messages")
    else:
        print("NO gold_labels_final.csv found — weak-label validation only")

    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "backbones.json"
    done = json.loads(path.read_text()) if path.exists() else {"models": {}}

    for ckpt, bs in todo:
        if ckpt in done["models"]:
            print(f"\nskipping {ckpt} (already done)")
            continue
        try:
            done["models"][ckpt] = run_one(ckpt, bs, args.epochs, tr, va, gold_df,
                                           id2label, label2id, args.keep_models)
        except Exception as e:
            print(f"  FAILED: {type(e).__name__}: {e}")
            traceback.print_exc()
            done["models"][ckpt] = {"error": f"{type(e).__name__}: {e}"}
        done["run_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        path.write_text(json.dumps(done, indent=2))   # save after every model

    print(f"\n{'='*62}\nSUMMARY\n{'='*62}")
    print(f"{'model':<38}{'params':>8}{'weak':>9}{'GOLD':>9}")
    rows = [(k, v) for k, v in done["models"].items() if "error" not in v]
    for k, v in sorted(rows, key=lambda kv: -(kv[1].get("gold_accuracy") or 0)):
        print(f"{k:<38}{v.get('params_millions','?'):>7}M"
              f"{v.get('weak_val_accuracy','?'):>8}%"
              f"{v.get('gold_accuracy','—'):>8}%")
    for k, v in done["models"].items():
        if "error" in v:
            print(f"{k:<38}  FAILED: {v['error'][:40]}")
    print(f"\n-> {path}")


if __name__ == "__main__":
    main()
