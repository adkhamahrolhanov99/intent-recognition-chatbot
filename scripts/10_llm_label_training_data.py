#!/usr/bin/env python3
"""Relabel a sample of the training pool with a local language model.

Section 6.3 showed that models trained on the keyword labels reproduce those
labels with 93-96% fidelity while agreeing with human judgement on 36-39%. The
zero-shot run in results/09_llm_zeroshot.json then showed that the same task is
separable: with no training at all, a 7B model reaches 61.06% against the same
hand-annotated messages, against an annotator ceiling of 66.5%.

Together those results locate the bottleneck in the labelling function. This
script tests the consequence directly: label a fresh sample of the pool with the
language model instead of the regex rules, so that a classifier can be trained
on that signal and measured on the same gold set. Only the labelling function
changes; the sampling, the model, the hyperparameters and the test set are all
held constant.

Two properties matter for the comparison to be sound. The sample is drawn at
random from the whole pool rather than from the keyword-matched subset, so it
carries the real class distribution including messages with no support intent.
And the gold messages are removed before sampling, so nothing the classifier
sees at training time appears in the test set.

The run is resumable: progress is appended to the output file after every
batch, and re-running continues where it stopped.

Usage:
  python3 10_llm_label_training_data.py                 # 10,000 messages
  python3 10_llm_label_training_data.py -n 4000         # shorter run
  python3 10_llm_label_training_data.py --model qwen2.5:1.5b
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POOL = ROOT / "data" / "cache" / "pool.parquet"
GOLD = ROOT / "data" / "gold" / "gold_labels_final.csv"
OUT = ROOT / "data" / "llm_labelled.csv"
META = ROOT / "results" / "10_llm_labelling.json"
OLLAMA = "http://localhost:11434"
SEED = 42

CLASSES = ["complaint", "technical_issue", "inquiry", "feedback", "escalation",
           "refund_request", "cancellation", "tracking", "other"]

# Identical to the prompt used for the zero-shot evaluation, so the labels here
# come from the same decision procedure that scored 61.06%.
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


FEW_PROMPT = (PROMPT.split("Message: {msg}")[0]
              + "Examples:\n"
              + "\n".join(f"Message: {t}\nOne word: {l}" for t, l in SHOTS)
              + "\n\nMessage: {msg}\n\nOne word:")


def ask(model, msg, timeout=60, few_shot=False):
    payload = json.dumps({
        "model": model,
        "prompt": (FEW_PROMPT if few_shot else PROMPT).format(msg=msg[:600]),
        "stream": False,
        "options": {"temperature": 0, "num_predict": 8},
    }).encode()
    req = urllib.request.Request(f"{OLLAMA}/api/generate", data=payload,
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = json.loads(r.read()).get("response", "")
    words = re.sub(r"[^a-z_]", " ", raw.lower()).split()
    for w in words:
        if w in CLASSES:
            return w
    for w in words:
        for c in CLASSES:
            if w and (c.startswith(w) or w in c):
                return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", "--count", type=int, default=10000)
    ap.add_argument("--model", default="qwen2.5:7b")
    ap.add_argument("--few-shot", action="store_true",
                    help="use the nine-example prompt that scored "
                         "70.50%% in the bake-off")
    args = ap.parse_args()

    try:
        urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=5)
    except Exception:
        sys.exit("Ollama is not running. Start it with:  ollama serve")

    global OUT, META
    if args.few_shot:
        OUT = OUT.with_name("llm_labelled_fewshot.csv")
        META = META.with_name("10_llm_labelling_fewshot.json")
    print(f"writing to {OUT.name}")

    import pandas as pd
    pool = pd.read_parquet(POOL)

    # Remove the gold messages before sampling. The pool was already built with
    # them held out, so this is belt and braces, and it is cheap.
    gold_txt = {r["clean_text"] for r in csv.DictReader(open(GOLD))}
    before = len(pool)
    pool = pool[~pool["clean_text"].isin(gold_txt)]
    print(f"pool {before:,} -> {len(pool):,} after removing gold messages "
          f"({before - len(pool)} removed)")

    sample = pool.sample(n=min(args.count, len(pool)), random_state=SEED)
    sample = sample.reset_index(drop=True)

    done = {}
    if OUT.exists():
        with open(OUT) as f:
            done = {r["clean_text"]: r["intent"] for r in csv.DictReader(f)}
        print(f"resuming: {len(done):,} already labelled")

    todo = [t for t in sample["clean_text"] if t not in done]
    print(f"to label: {len(todo):,} with {args.model} "
          f"({'few-shot' if args.few_shot else 'zero-shot'})\n")
    if not todo:
        print("nothing to do")
        return

    new = OUT.exists()
    f = open(OUT, "a", newline="")
    w = csv.writer(f)
    if not new:
        w.writerow(["clean_text", "intent"])

    t0 = time.time()
    unparsed = 0
    for i, text in enumerate(todo, 1):
        try:
            lab = ask(args.model, text, few_shot=args.few_shot)
        except Exception:
            time.sleep(2)
            try:
                lab = ask(args.model, text, few_shot=args.few_shot)
            except Exception:
                lab = None
        if lab is None:
            unparsed += 1
            continue                      # drop rather than guess
        w.writerow([text, lab])
        if i % 100 == 0:
            f.flush()
            el = time.time() - t0
            print(f"  {i:6,}/{len(todo):,}  {el/i:.2f}s/msg  "
                  f"eta {(len(todo)-i)*el/i/60:5.1f} min  unparsed {unparsed}")
    f.close()

    rows = list(csv.DictReader(open(OUT)))
    import collections
    dist = collections.Counter(r["intent"] for r in rows)
    META.parent.mkdir(parents=True, exist_ok=True)
    META.write_text(json.dumps({
        "step": "10_llm_labelling",
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": args.model, "prompt": "few-shot" if args.few_shot else "zero-shot",
        "requested": args.count, "labelled": len(rows),
        "unparsed": unparsed, "seed": SEED,
        "distribution": dict(dist.most_common()),
        "gold_removed_before_sampling": True,
        "seconds": round(time.time() - t0, 1),
        "note": "Labels produced by the same prompt that scored 61.06% "
                "zero-shot on the gold set (results/09_llm_zeroshot.json).",
    }, indent=2))

    print(f"\nlabelled {len(rows):,} messages -> {OUT.name}")
    print("distribution:")
    for k, v in dist.most_common():
        print(f"   {k:16} {v:6,}  ({v/len(rows)*100:5.1f}%)")
    print(f"\n-> {META}")
    print("\nNext: 11_train_on_llm_labels.py")


if __name__ == "__main__":
    main()
