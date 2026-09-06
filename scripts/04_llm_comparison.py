#!/usr/bin/env python3
"""Step 4 — zero-shot local LLMs on the SAME gold set the other models were scored on.

Scoring a language model against the keyword rules would penalise it for
disagreeing with a heuristic rather than with a person, so it is scored against
the hand-annotated labels the other systems are scored against.

Requires Ollama running locally:  ollama serve
Pull whichever models you have room for, e.g.:
  ollama pull qwen2.5:7b && ollama pull mistral && ollama pull phi3.5

Usage:
  python3 04_llm_comparison.py                       # all installed models
  python3 04_llm_comparison.py --models qwen2.5:7b,mistral --n 200
"""
import argparse, json, re, time, urllib.error, urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
GOLD = ROOT / "data" / "gold"
SPLITS = ROOT / "data" / "splits"
RESULTS = ROOT / "results"
OLLAMA = "http://localhost:11434"

PROMPT = """Classify this customer support message into exactly one category.

Categories:
- escalation: wants a human agent, manager, or threatens action
- cancellation: wants to cancel, unsubscribe, or close an account
- refund_request: wants money back, disputes a charge
- tracking: asking where an order or delivery is
- technical_issue: something is broken, erroring, or will not work
- feedback: praise, thanks, or a recommendation
- complaint: expressing dissatisfaction without a specific request
- inquiry: asking a question or requesting information
- other: fits none of the above, or is not a support message

Message: {msg}

Reply with the category name only, nothing else."""


def call(model, msg, timeout=120):
    body = json.dumps({
        "model": model, "prompt": PROMPT.format(msg=msg), "stream": False,
        "options": {"temperature": 0, "seed": 42, "num_predict": 12},
    }).encode()
    req = urllib.request.Request(f"{OLLAMA}/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r).get("response", "")


VALID = ["escalation", "cancellation", "refund_request", "tracking",
         "technical_issue", "feedback", "complaint", "inquiry", "other"]


def parse(raw):
    """Map a free-text reply onto a class. Models add prose no matter what you ask."""
    t = raw.strip().lower()
    t = re.sub(r"<think>.*?</think>", " ", t, flags=re.S)   # reasoning models
    t = t.replace("-", "_").replace(" ", "_")
    for c in VALID:
        if re.search(rf"\b{c}\b", t):
            return c
    for c in VALID:                       # last resort: substring
        if c in t:
            return c
    return "unparseable"


def installed():
    try:
        with urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=10) as r:
            return [m["name"] for m in json.load(r).get("models", [])]
    except Exception:
        return []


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", default=str(GOLD / "annotations_rater_a.csv"))
    ap.add_argument("--pool", default=str(GOLD / "gold_pool.csv"))
    ap.add_argument("--models", help="comma-separated; default = all installed")
    ap.add_argument("--n", type=int, default=0, help="0 = the whole gold set")
    args = ap.parse_args()

    have = installed()
    if not have:
        raise SystemExit("Ollama is not responding on localhost:11434.\n"
                         "Start it with:  ollama serve")
    models = [m.strip() for m in args.models.split(",")] if args.models else have
    print(f"Installed: {', '.join(have)}")
    print(f"Evaluating: {', '.join(models)}\n")

    ann = pd.read_csv(args.annotations, dtype=str)
    pool = pd.read_csv(args.pool, dtype=str)
    df = pool.merge(ann[["gold_id", "human_intent"]], on="gold_id", how="inner")
    df = df[df.human_intent.notna() & ~df.human_intent.isin(["", "unsure"])]
    if args.n:
        df = df.sample(min(args.n, len(df)), random_state=42)
    texts, y = df.clean_text.fillna("").tolist(), df.human_intent.tolist()
    labels = sorted(set(y), key=lambda x: (x == "other", x))
    print(f"Gold set: {len(df):,} messages\n")

    out = {}
    for model in models:
        print(f"{model} ...", flush=True)
        preds, lat, bad = [], [], 0
        t0 = time.time()
        for i, t in enumerate(texts, 1):
            s = time.perf_counter()
            try:
                raw = call(model, t)
            except Exception as e:
                raw = ""
                if i <= 3:
                    print(f"  request failed: {e}")
            lat.append((time.perf_counter() - s) * 1000)
            p = parse(raw)
            if p == "unparseable":
                bad += 1
                p = "other"          # count as a miss rather than dropping the row
            preds.append(p)
            if i % 50 == 0:
                print(f"    {i}/{len(texts)}  ({time.time()-t0:.0f}s)", flush=True)

        r = report(y, preds, labels)
        a = np.array(lat)
        r["latency_ms"] = {"mean": round(float(a.mean()), 1),
                           "p50": round(float(np.percentile(a, 50)), 1),
                           "p95": round(float(np.percentile(a, 95)), 1)}
        r["unparseable_replies"] = bad
        r["n"] = len(texts)
        out[model] = r
        print(f"  accuracy {r['accuracy']*100:.2f}%  macro-F1 {r['macro_f1']:.4f}  "
              f"p95 {r['latency_ms']['p95']:.0f} ms  ({bad} unparseable)\n")

        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "04_llm_comparison.json").write_text(json.dumps({
            "step": "04_llm_comparison",
            "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "ground_truth": "hand-annotated gold set",
            "n": len(texts), "prompt": PROMPT, "temperature": 0, "seed": 42,
            "models": out,
            "note": ("Scored against the hand-annotated labels, so these figures "
                     "are comparable with the other systems in the same table and "
                     "not with any evaluation against the keyword rules."),
        }, indent=2))

    print("=" * 56)
    for m, r in sorted(out.items(), key=lambda kv: -kv[1]["accuracy"]):
        print(f"{m:<24}{r['accuracy']*100:>10.2f}%{r['macro_f1']:>10.4f}")
    print(f"\n-> {RESULTS/'04_llm_comparison.json'}")


if __name__ == "__main__":
    main()
