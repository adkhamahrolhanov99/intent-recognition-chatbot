#!/usr/bin/env python3
"""Find the best available labelling model before relabelling at scale.

The distilled classifier cannot exceed the teacher that labels its training
data, so the teacher is worth choosing deliberately. qwen2.5:7b reached 61.06%
zero-shot, but several other models are installed and none has been tried, and
the prompt itself has not been varied.

This compares every model given, under two prompts, on a fixed subsample of the
gold set. Two conditions are tested:

  zero-shot   the class definitions only, as used in results/09_llm_zeroshot.json
  few-shot    the same definitions plus one worked example per class

The few-shot examples are written by hand rather than drawn from the data, so
no test message and no dataset label appears in the prompt.

A subsample keeps the comparison affordable; the winner should then be
confirmed on the full set with 09_llm_zeroshot_gold.py before relabelling.

Usage:
  python3 12_labeller_bakeoff.py
  python3 12_labeller_bakeoff.py --models qwen2.5:7b gemma3:12b phi4:latest
  python3 12_labeller_bakeoff.py --n 150          # faster, noisier
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOLD = ROOT / "data" / "gold" / "gold_labels_final.csv"
OUT = ROOT / "results" / "12_labeller_bakeoff.json"
OLLAMA = "http://localhost:11434"
SEED = 42

CLASSES = ["complaint", "technical_issue", "inquiry", "feedback", "escalation",
           "refund_request", "cancellation", "tracking", "other"]

DEFS = """complaint         - dissatisfaction with a product, service or experience
technical_issue   - something is broken, erroring, not loading or not working
inquiry           - a question or a request for information
feedback          - praise, thanks, or constructive comment
escalation        - asking for a manager, a human agent, or expressing urgency
refund_request    - asking for money back, a refund, or disputing a charge
cancellation      - cancelling an order, subscription or account
tracking          - asking where an order is, or about delivery status
other             - no customer support intent (spam, chatter, unrelated)"""

# Written for this prompt, not taken from the dataset, so nothing the model is
# tested on can appear as an example.
SHOTS = [
    ("this is the third time this week and nobody has fixed it, appalling service",
     "complaint"),
    ("the checkout page throws a 500 error every time i hit pay", "technical_issue"),
    ("what time does your support line open on saturdays?", "inquiry"),
    ("honestly your new app update is brilliant, well done", "feedback"),
    ("i need to speak to a manager right now, this is urgent", "escalation"),
    ("i want my money back for the order that never arrived", "refund_request"),
    ("please close my account and stop the monthly billing", "cancellation"),
    ("where is my parcel, it was due tuesday", "tracking"),
    ("lol same energy honestly", "other"),
]

ZERO = f"""You label customer support messages by intent. Reply with exactly one word from this list and nothing else:

{DEFS}

Message: {{msg}}

One word:"""

FEW = f"""You label customer support messages by intent. Reply with exactly one word from this list and nothing else:

{DEFS}

Examples:
""" + "\n".join(f'Message: {t}\nOne word: {l}' for t, l in SHOTS) + """

Message: {msg}

One word:"""


# Reasoning models emit a <think> block before answering. Capping output at a
# few tokens means they never reach the label, so they need a larger budget and
# the reasoning stripped before parsing.
THINKERS = ("qwen3", "deepseek-r1", "r1-", "marco-o1", "qwq")


def is_thinker(model):
    return any(t in model.lower() for t in THINKERS)


def ask(model, prompt, msg, timeout=90):
    thinking = is_thinker(model)
    body = prompt.format(msg=msg[:600])
    if thinking:
        # Qwen3 and similar honour an explicit instruction to skip reasoning.
        body += "\n/no_think"
    payload = json.dumps({
        "model": model, "prompt": body,
        "stream": False,
        "options": {"temperature": 0,
                    "num_predict": 512 if thinking else 8},
        "think": False,
    }).encode()
    req = urllib.request.Request(f"{OLLAMA}/api/generate", data=payload,
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = json.loads(r.read()).get("response", "")
    raw = re.sub(r"<think>.*?</think>", " ", raw, flags=re.S | re.I)
    raw = re.sub(r"<think>.*", " ", raw, flags=re.S | re.I)
    words = re.sub(r"[^a-z_]", " ", raw.lower()).split()
    hits = [w for w in words if w in CLASSES]
    if hits:
        return hits[-1]
    for w in words:
        for c in CLASSES:
            if w and (c.startswith(w) or w in c):
                return c
    return None


def installed():
    try:
        with urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=6) as r:
            return [m["name"] for m in json.loads(r.read()).get("models", [])]
    except Exception:
        sys.exit("Ollama is not running. Start it with:  ollama serve")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()

    have = installed()
    if args.models:
        models = [m for m in args.models if any(h.startswith(m.split(":")[0])
                                                for h in have)]
        missing = [m for m in args.models if m not in models]
        for m in missing:
            print(f"  skipping {m}: not installed")
    else:
        # A spread of families and sizes from whatever is present.
        want = ["qwen2.5:7b", "gemma3:12b", "phi4:latest", "qwen3:8b",
                "mistral-small:latest", "llama3:8b"]
        models = [m for m in want if m in have]
    if not models:
        sys.exit(f"None of the requested models are installed.\nHave: {have}")

    rows = [r for r in csv.DictReader(open(GOLD))
            if r["human_intent"].strip() and r["human_intent"].strip() != "unsure"]
    random.seed(SEED)
    sample = random.sample(rows, min(args.n, len(rows)))
    print(f"{len(sample)} messages, {len(models)} models, 2 prompts")
    print(f"models: {', '.join(models)}\n")

    prev = json.loads(OUT.read_text()) if OUT.exists() else {"runs": {}}
    results = prev["runs"]

    for model in models:
        for cond, prompt in (("zero-shot", ZERO), ("few-shot", FEW)):
            key = f"{model}|{cond}"
            if key in results:
                print(f"  {key:34} cached  {results[key]['accuracy']*100:5.2f}%")
                continue
            t0 = time.time()
            correct = unparsed = 0
            aborted = False
            for k, r in enumerate(sample, 1):
                try:
                    p = ask(model, prompt, r["clean_text"],
                            timeout=120 if is_thinker(model) else 60)
                except Exception:
                    p = None
                # A model averaging over 5 s per message would take longer to
                # label the training pool than the whole experiment allows.
                if k == 10 and (time.time() - t0) / 10 > 5.0:
                    print(f"    {model} {cond}: {(time.time()-t0)/10:.1f}s/msg "
                          f"— too slow to use as a labeller, skipping")
                    aborted = True
                    break
                if p is None:
                    unparsed += 1
                elif p == r["human_intent"].strip():
                    correct += 1
                if k % 50 == 0:
                    print(f"    {model} {cond}: {k}/{len(sample)} "
                          f"{correct/k*100:5.2f}%", flush=True)
            if aborted:
                results[key] = {"model": model, "condition": cond,
                                "accuracy": 0.0, "n": 0, "unparsed": 0,
                                "seconds_per_message": round((time.time()-t0)/10, 2),
                                "skipped": "too slow"}
                OUT.write_text(json.dumps({"run_at": datetime.now(timezone.utc)
                                           .isoformat(timespec="seconds"),
                                           "seed": SEED, "runs": results}, indent=2))
                continue
            acc = correct / len(sample)
            results[key] = {"model": model, "condition": cond,
                            "accuracy": round(acc, 4), "n": len(sample),
                            "unparsed": unparsed,
                            "seconds_per_message": round((time.time()-t0)/len(sample), 3)}
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps({"run_at": datetime.now(timezone.utc)
                                       .isoformat(timespec="seconds"),
                                       "seed": SEED, "runs": results}, indent=2))
            print(f"  {key:34} {acc*100:5.2f}%  "
                  f"({results[key]['seconds_per_message']:.2f}s/msg, "
                  f"{unparsed} unparsed)")

    print("\n" + "=" * 66)
    print(f"{'model':26} {'prompt':11} {'accuracy':>9} {'s/msg':>7}")
    print("=" * 66)
    for k, v in sorted((i for i in results.items() if not i[1].get("skipped")),
                       key=lambda x: -x[1]["accuracy"]):
        print(f"{v['model']:26} {v['condition']:11} "
              f"{v['accuracy']*100:8.2f}% {v['seconds_per_message']:7.2f}")
    print("=" * 66)
    usable = [v for v in results.values() if not v.get("skipped")]
    best = max(usable, key=lambda v: v["accuracy"])
    print(f"\nbest: {best['model']} {best['condition']} at "
          f"{best['accuracy']*100:.2f}% on {best['n']} messages")
    print("current teacher: qwen2.5:7b zero-shot at 61.06% on 398")
    print("annotator ceiling: 66.50%")
    print(f"\n-> {OUT}")
    print("\nSend this output back.")


if __name__ == "__main__":
    main()
