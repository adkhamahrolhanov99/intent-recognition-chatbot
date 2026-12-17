#!/usr/bin/env python3
"""Step 2 — score every model against the hand-annotated gold set.

This produces the headline numbers for the thesis. It reports two quantities and
never mixes them:

  accuracy vs gold     the model's agreement with human judgement  <- the result
  agreement vs weak    the model's agreement with the keyword rules <- diagnostic

The keyword rules are scored against the human labels too. Scoring them against
their own output would return 100% and describe nothing.

Usage:
  python3 02_evaluate_gold.py                       # auto-discovers models/
  python3 02_evaluate_gold.py --annotations ../data/gold/annotations_rater_a.csv
"""
import argparse, json, pickle, re, sys, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
GOLD = ROOT / "data" / "gold"
SPLITS = ROOT / "data" / "splits"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"


def report(y_true, y_pred, labels):
    """precision / recall / F1 / support per class, plus accuracy and macro-F1."""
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


def confusion(y_true, y_pred, labels):
    idx = {l: i for i, l in enumerate(labels)}
    m = [[0] * len(labels) for _ in labels]
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            m[idx[t]][idx[p]] += 1
    return m


def regex_predictor():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from intent_rules import INTENT_RULES as rules

    def predict(text):
        t = text.lower()
        for intent, pats in rules.items():
            if sum(1 for p in pats if re.search(p, t)) >= 2:
                return intent
        for intent, pats in rules.items():
            if any(re.search(p, t) for p in pats):
                return intent
        return "other"          # nothing matched; the labeller drops these
    return predict


def predict_onnx(model_dir, texts):
    """Load whichever ONNX layout 01b produced.

    The optimum route writes an optimum-shaped directory; the torch.onnx
    fallback writes a bare model.onnx. Try optimum, then plain onnxruntime.
    """
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    try:
        from optimum.onnxruntime import ORTModelForSequenceClassification
        m = ORTModelForSequenceClassification.from_pretrained(model_dir)
        id2label = m.config.id2label
        return [id2label[int(m(**tok(t, return_tensors="pt", truncation=True,
                                     max_length=128)).logits.argmax(-1))]
                for t in texts]
    except Exception:
        import numpy as np, onnxruntime as ort
        d = Path(model_dir)
        onnx_file = next(iter(sorted(d.glob("*.onnx"))), None)
        if onnx_file is None:
            raise FileNotFoundError(f"no .onnx file in {d}")
        sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
        names = {i.name for i in sess.get_inputs()}
        id2label = json.loads((d / "config.json").read_text())["id2label"]
        out = []
        for t in texts:
            enc = tok(t, return_tensors="np", truncation=True, max_length=128)
            feed = {k: v.astype("int64") for k, v in enc.items() if k in names}
            logits = sess.run(None, feed)[0]
            out.append(id2label[str(int(logits.argmax(-1)))])
        return out


def predict_torch(model_dir, texts):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    m = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    id2label = m.config.id2label
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            batch = texts[i:i + 32]
            enc = tok(batch, return_tensors="pt", truncation=True,
                      max_length=128, padding=True)
            for k in m(**enc).logits.argmax(-1).tolist():
                out.append(id2label[int(k)])
    return out


def predict_tfidf(pkl, texts):
    with open(pkl, "rb") as f:
        return list(pickle.load(f).predict(texts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations",
                    default=str(GOLD / "annotations_rater_a.csv"))
    ap.add_argument("--pool", default=str(GOLD / "gold_pool.csv"))
    args = ap.parse_args()

    ann_path = Path(args.annotations)
    if not ann_path.exists():
        sys.exit(f"No annotations at {ann_path}\n"
                 "Export from annotate.html and save it there first.")

    ann = pd.read_csv(ann_path, dtype=str)
    pool = pd.read_csv(args.pool, dtype=str)
    df = pool.merge(ann[["gold_id", "human_intent"]], on="gold_id", how="inner")

    total = len(df)
    df = df[df.human_intent.notna() & ~df.human_intent.isin(["", "unsure"])]
    n_unsure = total - len(df)
    if not len(df):
        sys.exit("No usable labels found.")

    texts = df.clean_text.fillna("").tolist()
    y = df.human_intent.tolist()
    # Prefer the 9-class label set if it exists — a model with a reject class
    # already lists 'other', and appending it again would duplicate the column.
    for cand in (SPLITS.parent / "splits_9class" / "id2label.json",
                 SPLITS / "id2label.json"):
        if cand.exists():
            classes = list(json.loads(cand.read_text()).values())
            break
    else:
        classes = sorted(set(y) - {"other"})
    labels = list(dict.fromkeys(classes + (["other"] if "other" in y else [])))

    print(f"Gold set: {len(df):,} usable  ({n_unsure} dropped as unsure/blank)")
    n_other = sum(1 for v in y if v == "other")
    print(f"  labelled 'other': {n_other} ({n_other/len(df)*100:.1f}%)\n")

    models, preds = {}, {}

    print("keyword rules ...")
    p = [regex_predictor()(t) for t in texts]
    preds["rule_based"] = p
    models["rule_based"] = report(y, p, labels)

    jobs = [("distilbert", MODELS / "distilbert", predict_torch),
            ("distilbert_onnx_int8", MODELS / "distilbert_onnx_int8", predict_onnx),
            ("bert_base", MODELS / "bert_base", predict_torch),
            ("tfidf_lr", MODELS / "tfidf_lr.pkl", predict_tfidf)]
    for name, path, fn in jobs:
        if not path.exists():
            print(f"{name} ... not found, skipping")
            continue
        print(f"{name} ...")
        try:
            t0 = time.time()
            p = fn(str(path), texts)
            preds[name] = p
            models[name] = report(y, p, labels)
            models[name]["seconds"] = round(time.time() - t0, 1)
        except Exception as e:
            print(f"  failed: {e}")

    # How well does each model reproduce the weak labeller? Diagnostic only.
    key = GOLD / "gold_pool_key.csv"
    agreement = {}
    if key.exists():
        k = pd.read_csv(key, dtype=str).set_index("gold_id")
        weak = [k.regex_intent.get(g) for g in df.gold_id]
        fired = [i for i, w in enumerate(weak) if isinstance(w, str) and w.strip()]
        for name, p in preds.items():
            if name == "rule_based":
                continue
            agreement[name] = round(
                sum(1 for i in fired if p[i] == weak[i]) / len(fired), 4) if fired else None
        rb = models["rule_based"]
        print(f"\nKeyword rules vs human labels: {rb['accuracy']*100:.1f}% accuracy")

    out = {
        "step": "02_evaluate_gold",
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": "Customer Support on Twitter — hand-annotated gold test set",
        "n_test": len(df), "n_unsure_dropped": n_unsure, "n_other": n_other,
        "intent_classes": labels,
        "models": models,
        "agreement_with_weak_labeller": agreement,
        "confusion_matrices": {n: confusion(y, p, labels) for n, p in preds.items()},
        "note": ("Ground truth is human annotation. 'accuracy' is agreement with a "
                 "human; 'agreement_with_weak_labeller' is a diagnostic showing how "
                 "far each model reproduces its noisy training signal. Never quote "
                 "the second as accuracy."),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "02_gold_evaluation.json").write_text(json.dumps(out, indent=2))

    print("\n" + "=" * 56)
    print(f"{'model':<26}{'accuracy':>13}{'macro-F1':>13}")
    for n, r in sorted(models.items(), key=lambda kv: -kv[1]["accuracy"]):
        print(f"{n:<26}{r['accuracy']*100:>12.2f}%{r['macro_f1']:>13.4f}")
    print(f"\n-> {RESULTS/'02_gold_evaluation.json'}")


if __name__ == "__main__":
    main()
