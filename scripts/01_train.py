#!/usr/bin/env python3
"""Step 1 — train every model on the fresh splits.

Trains, in order: TF-IDF + Logistic Regression, DistilBERT, BERT-base. Then
exports DistilBERT to ONNX and quantises it to INT8 for the CPU benchmark.

Runs on Colab with a T4 (upload the splits/ folder first), or locally on CPU if
you are willing to wait. Nothing here touches the gold set.

Usage:
  python3 01_train.py                 # everything
  python3 01_train.py --only tfidf    # tfidf | distilbert | bert | onnx
  python3 01_train.py --epochs 3
"""
import argparse, json, os, pickle, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

def _root():
    """Where to read splits from and write models to.

    Normally this script sits in scripts/, so the project root is two levels
    up. On Colab it gets uploaded to /content next to splits/, where two levels
    up is '/', and the models land somewhere unhelpful. Anchor on wherever
    splits/ actually is instead.
    """
    here = Path(__file__).resolve().parent
    for cand in (here.parent, here, Path.cwd()):
        if (cand / "data" / "splits" / "train.csv").exists():
            return cand
        if (cand / "splits" / "train.csv").exists():
            return cand
    return here.parent


ROOT = _root()
SPLITS = (ROOT / "data" / "splits") if (ROOT / "data" / "splits").exists() \
    else (ROOT / "splits")
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
SEED = 42


def set_seeds():
    import random
    random.seed(SEED); np.random.seed(SEED)
    try:
        import torch
        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)
    except ImportError:
        pass


def load_splits():
    tr = pd.read_csv(SPLITS / "train.csv")
    va = pd.read_csv(SPLITS / "val.csv")
    id2label = json.loads((SPLITS / "id2label.json").read_text())
    label2id = {v: int(k) for k, v in id2label.items()}
    return tr, va, id2label, label2id


def train_tfidf(tr, va):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import accuracy_score, f1_score

    print("\n=== TF-IDF + Logistic Regression ===")
    t0 = time.time()
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000,
                                  sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, random_state=SEED, n_jobs=-1)),
    ])
    pipe.fit(tr["clean_text"].fillna(""), tr["intent"])
    pred = pipe.predict(va["clean_text"].fillna(""))
    acc = accuracy_score(va["intent"], pred)
    f1 = f1_score(va["intent"], pred, average="macro")
    print(f"  val accuracy {acc*100:.2f}%  macro-F1 {f1:.4f}  ({time.time()-t0:.0f}s)")

    MODELS.mkdir(parents=True, exist_ok=True)
    with open(MODELS / "tfidf_lr.pkl", "wb") as f:
        pickle.dump(pipe, f)
    return {"val_accuracy": acc, "val_macro_f1": f1,
            "train_seconds": round(time.time() - t0, 1)}


def train_transformer(name, checkpoint, tr, va, id2label, label2id, epochs, bs):
    import torch
    from datasets import Dataset
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments)
    from sklearn.metrics import accuracy_score, f1_score

    print(f"\n=== {name} ({checkpoint}) ===")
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
        preds = p.predictions.argmax(-1)
        return {"accuracy": accuracy_score(p.label_ids, preds),
                "macro_f1": f1_score(p.label_ids, preds, average="macro")}

    out = MODELS / name
    # TrainingArguments has churned between transformers versions — warmup_ratio
    # was dropped, evaluation_strategy was renamed to eval_strategy. Build the
    # full set, then keep only what the installed version actually accepts, so
    # this runs unchanged on whatever Colab is shipping this week.
    import inspect
    wanted = dict(
        output_dir=str(out / "_trainer"), seed=SEED,
        num_train_epochs=epochs, per_device_train_batch_size=bs,
        per_device_eval_batch_size=bs * 2, learning_rate=2e-5,
        warmup_ratio=0.1, warmup_steps=0, weight_decay=0.01, logging_steps=100,
        eval_strategy="epoch", evaluation_strategy="epoch", save_strategy="no",
        fp16=torch.cuda.is_available(), report_to=[])
    accepted = set(inspect.signature(TrainingArguments.__init__).parameters)
    kwargs = {k: v for k, v in wanted.items() if k in accepted}
    # eval_strategy and evaluation_strategy are the same option under two names;
    # passing both would be redundant, and only one will have survived anyway.
    dropped = sorted(set(wanted) - set(kwargs))
    if dropped:
        print(f"  (this transformers build does not accept: {', '.join(dropped)})")
    args = TrainingArguments(**kwargs)
    # Sequences are tokenised without padding above, so batches contain rows of
    # differing length. The default collator cannot stack those; this one pads
    # each batch to its own longest row, which is also faster than padding
    # everything to max_length.
    trainer = Trainer(model=model, args=args, train_dataset=dtr,
                      eval_dataset=dva, compute_metrics=metrics,
                      data_collator=DataCollatorWithPadding(tok))
    trainer.train()
    ev = trainer.evaluate()

    model.save_pretrained(out); tok.save_pretrained(out)
    print(f"  val accuracy {ev['eval_accuracy']*100:.2f}%  "
          f"macro-F1 {ev['eval_macro_f1']:.4f}  ({time.time()-t0:.0f}s)")
    return {"val_accuracy": ev["eval_accuracy"],
            "val_macro_f1": ev["eval_macro_f1"],
            "epochs": epochs, "device": "cuda" if torch.cuda.is_available() else "cpu",
            "train_seconds": round(time.time() - t0, 1)}


def export_onnx():
    """FP32 ONNX export plus dynamic INT8 quantisation, for the CPU benchmark."""
    from optimum.onnxruntime import ORTModelForSequenceClassification, ORTQuantizer
    from optimum.onnxruntime.configuration import AutoQuantizationConfig
    from transformers import AutoTokenizer

    print("\n=== ONNX export + INT8 quantisation ===")
    src = MODELS / "distilbert"
    fp32, int8 = MODELS / "distilbert_onnx_fp32", MODELS / "distilbert_onnx_int8"

    m = ORTModelForSequenceClassification.from_pretrained(src, export=True)
    tok = AutoTokenizer.from_pretrained(src)
    m.save_pretrained(fp32); tok.save_pretrained(fp32)

    q = ORTQuantizer.from_pretrained(fp32)
    q.quantize(save_dir=int8,
               quantization_config=AutoQuantizationConfig.avx512_vnni(
                   is_static=False, per_channel=False))
    tok.save_pretrained(int8)
    size = lambda p: sum(f.stat().st_size for f in Path(p).glob("*.onnx")) / 1e6
    print(f"  FP32 {size(fp32):.0f} MB -> INT8 {size(int8):.0f} MB")
    return {"fp32_mb": round(size(fp32), 1), "int8_mb": round(size(int8), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["tfidf", "distilbert", "bert", "onnx", "custom"])
    ap.add_argument("--checkpoint",
                    help="any Hugging Face encoder, e.g. roberta-base, "
                         "microsoft/deberta-v3-base, google/electra-base-discriminator")
    ap.add_argument("--name", help="folder name for the trained model "
                                   "(defaults to the checkpoint, slashes stripped)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    set_seeds()
    tr, va, id2label, label2id = load_splits()
    print(f"train {len(tr):,} | val {len(va):,} | {len(id2label)} classes")

    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "01_training.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    out["run_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    out["seed"] = SEED

    steps = [args.only] if args.only else ["tfidf", "distilbert", "bert", "onnx"]
    for s in steps:
        if s == "tfidf":
            out["tfidf_lr"] = train_tfidf(tr, va)
        elif s == "distilbert":
            out["distilbert"] = train_transformer(
                "distilbert", "distilbert-base-uncased", tr, va, id2label,
                label2id, args.epochs, args.batch_size)
        elif s == "bert":
            out["bert_base"] = train_transformer(
                "bert_base", "bert-base-uncased", tr, va, id2label,
                label2id, args.epochs, args.batch_size)
        elif s == "custom":
            if not args.checkpoint:
                raise SystemExit("--only custom requires --checkpoint")
            name = args.name or args.checkpoint.split("/")[-1].replace(".", "_")
            out[name] = train_transformer(
                name, args.checkpoint, tr, va, id2label, label2id,
                args.epochs, args.batch_size)
        elif s == "onnx":
            out["onnx"] = export_onnx()
        path.write_text(json.dumps(out, indent=2))

    print(f"\n-> {path}")
    print("Next: 02_evaluate_gold.py once annotations_rater_a.csv exists.")


if __name__ == "__main__":
    main()
