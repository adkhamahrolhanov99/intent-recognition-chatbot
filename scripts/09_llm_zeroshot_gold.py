#!/usr/bin/env python3
"""Zero-shot LLM classification of the gold test set.

Two purposes. First, it supplies a fourth baseline: how well a general-purpose
language model does on this task with no training at all, measured on exactly
the messages every other system was measured on. Second, and more useful, it
tests whether the ceiling reported in Chapter 6 comes from the labelling
function or from the taxonomy.

If the model reaches well above 39.20%, the regex weak labeller is the
bottleneck and relabelling the training data with an LLM should recover much of
the gap. If it lands near 39.20%, the classes themselves are not separable in
this data and no relabelling will help — which is worth knowing before spending
two hours on it.

Runs against Ollama on the local machine. About four minutes for 398 messages
with a 7B model.

Usage:
  python3 09_llm_zeroshot_gold.py
  python3 09_llm_zeroshot_gold.py --model qwen2.5:1.5b   # faster, weaker
  python3 09_llm_zeroshot_gold.py --limit 50             # quick smoke test
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOLD = ROOT / "data" / "gold" / "gold_labels_final.csv"
OUT = ROOT / "results" / "09_llm_zeroshot.json"
OLLAMA = "http://localhost:11434"

CLASSES = ["complaint", "technical_issue", "inquiry", "feedback", "escalation",
           "refund_request", "cancellation", "tracking", "other"]

# The definitions given to the model are the ones the human annotator worked
# from, so the comparison is like for like.
PROMPT = """You label customer support messages by intent. Reply with exactly one word from this list and nothing else:

complaint         - dissatisfaction with a product, service or experience
technical_issue   - something is broken, erroring, not loading or not working
inquiry           - a question or a request for information
feedback          - praise, thanks, or constructive comment
escalation        - asking for a manager, a human agent, or expressing urgency
refund_request    - asking for money back, a refund, or disputing a charge
cancellation      - cancelling an order, subscription or account
tracking          - asking where an order is, or about delivery status
other             - no customer support intent (spam, chatter, unrelated)

Message: {msg}

One word:"""


def ask(model, msg, timeout=60):
    payload = json.dumps({
        "model": model,
        "prompt": PROMPT.format(msg=msg[:600]),
        "stream": False,
        "options": {"temperature": 0, "num_predict": 8},
    }).encode()
    req = urllib.request.Request(f"{OLLAMA}/api/generate", data=payload,
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = json.loads(r.read()).get("response", "")
    word = re.sub(r"[^a-z_]", " ", raw.lower()).split()
    for w in word:
        if w in CLASSES:
            return w
    # tolerate near-misses such as "technical" or "refund"
    for w in word:
        for c in CLASSES:
            if w and (c.startswith(w) or w in c):
                return c
    return None


def load_gold():
    import csv
    rows = list(csv.DictReader(open(GOLD)))
    lab = next((c for c in rows[0] if c.lower() in
                ("label", "human_intent", "intent")), None)
    txt = next((c for c in rows[0] if "clean" in c.lower()), None) or "text"
    out = [(r[txt], r[lab].strip()) for r in rows
           if r.get(lab, "").strip() and r.get(lab).strip() != "unsure"]
    return out


def kappa_free_metrics(pairs):
    n = len(pairs)
    acc = sum(1 for a, b in pairs if a == b) / n
    per = {}
    for c in CLASSES:
        tp = sum(1 for a, b in pairs if a == c and b == c)
        fp = sum(1 for a, b in pairs if a != c and b == c)
        fn = sum(1 for a, b in pairs if a == c and b != c)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        per[c] = {"precision": round(p, 4), "recall": round(r, 4),
                  "f1": round(f, 4), "support": tp + fn}
    macro = sum(v["f1"] for v in per.values()) / len(per)
    return acc, macro, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    try:
        urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=5)
    except Exception:
        sys.exit("Ollama is not running. Start it with:  ollama serve")

    gold = load_gold()
    if args.limit:
        gold = gold[:args.limit]
    print(f"{len(gold)} gold messages, model {args.model}\n")

    pairs, unparsed = [], 0
    t0 = time.time()
    for i, (text, truth) in enumerate(gold, 1):
        try:
            pred = ask(args.model, text)
        except Exception as e:
            print(f"\n  request failed ({type(e).__name__}); retrying once")
            time.sleep(2)
            try:
                pred = ask(args.model, text)
            except Exception:
                pred = None
        if pred is None:
            unparsed += 1
            pred = "other"          # count an unusable reply as a wrong answer
        pairs.append((truth, pred))
        if i % 25 == 0 or i == len(gold):
            acc = sum(1 for a, b in pairs if a == b) / len(pairs)
            el = time.time() - t0
            print(f"  {i:4}/{len(gold)}  running accuracy {acc*100:5.2f}%  "
                  f"{el/i:.2f}s/msg  eta {(len(gold)-i)*el/i/60:.1f} min")

    acc, macro, per = kappa_free_metrics(pairs)
    secs = round(time.time() - t0, 1)

    res = {
        "step": "09_llm_zeroshot",
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": args.model, "n": len(pairs), "unparsed_replies": unparsed,
        "accuracy": round(acc, 4), "macro_f1": round(macro, 4),
        "per_class": per, "seconds": secs,
        "note": "Zero-shot, no fine-tuning, evaluated on the same hand-annotated "
                "messages used in Section 6.3.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2))

    print(f"\n{'='*58}")
    print(f"  zero-shot {args.model}")
    print(f"  accuracy   {acc*100:.2f}%      macro-F1 {macro:.3f}")
    print(f"  unparsed   {unparsed}")
    print(f"{'='*58}")
    print("  for comparison, from results/02_gold_evaluation.json:")
    print("    keyword rules        26.63%")
    print("    TF-IDF + LR          36.43%")
    print("    DistilBERT INT8      39.20%")
    print("    annotator vs self    66.50%   <- the ceiling")
    print(f"\n  most confused classes:")
    conf = collections.Counter((a, b) for a, b in pairs if a != b)
    for (a, b), n in conf.most_common(5):
        print(f"    {n:3}  {a:16} -> {b}")
    print(f"\n-> {OUT}")
    print("\nSend this output back.")


if __name__ == "__main__":
    main()
