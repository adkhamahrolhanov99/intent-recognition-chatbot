#!/usr/bin/env python3
"""Add a ninth 'other' class and rebuild the splits.

The evaluation showed the 8-class model has no way to reject a message that is
not a support request — 18.6% of real traffic — so every such message is an
automatic error. This adds a reject class trained on the messages the keyword
rules could not match, which are overwhelmingly exactly those cases.

This is a response to a finding, not tuning against the test set: the gold
labels are never read here, and the gold messages were already removed from the
pool in stage 1 of 00_build_dataset.py.

Usage:
  python3 00b_add_other_class.py
  python3 00b_add_other_class.py --n-other 7500
"""
import argparse, json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
CACHE = ROOT / "data" / "cache"
SPLITS9 = ROOT / "data" / "splits_9class"
RESULTS = ROOT / "results"
SEED = 42
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-other", type=int, default=5000,
                    help="how many unmatched messages to use as 'other'")
    ap.add_argument("--max-per-class", type=int, default=5000)
    args = ap.parse_args()

    src = CACHE / "labelled.parquet"
    if not src.exists():
        raise SystemExit(f"{src} missing — run 00_build_dataset.py first.")
    pool = pd.read_parquet(src)

    matched = pool[pool["intent"].notna()]
    unmatched = pool[pool["intent"].isna()]
    print(f"pool        {len(pool):,}")
    print(f"  matched   {len(matched):,}")
    print(f"  unmatched {len(unmatched):,}  <- source for the 'other' class\n")

    classes = sorted(matched["intent"].unique(),
                     key=lambda c: list(matched["intent"].unique()).index(c))
    # Keep the original eight in their existing order, then append 'other' as 8.
    from collections import OrderedDict
    order = []
    for c in matched["intent"]:
        if c not in order:
            order.append(c)
        if len(order) == 8:
            break
    classes = order + ["other"]
    label2id = {c: i for i, c in enumerate(classes)}
    print("classes:", classes, "\n")

    parts, dist = [], {}
    for c in classes[:-1]:
        sub = matched[matched["intent"] == c]
        take = min(len(sub), args.max_per_class)
        dist[c] = {"available": int(len(sub)), "taken": int(take)}
        parts.append(sub.sample(take, random_state=SEED))
        print(f"  {c:<18}{take:>6,}")

    take_other = min(args.n_other, len(unmatched))
    other = unmatched.sample(take_other, random_state=SEED).copy()
    other["intent"] = "other"
    other["confidence"] = 0.0          # no rule fired; that IS the signal
    dist["other"] = {"available": int(len(unmatched)), "taken": int(take_other)}
    parts.append(other)
    print(f"  {'other':<18}{take_other:>6,}  (from unmatched)\n")

    data = pd.concat(parts, ignore_index=True)
    data["label"] = data["intent"].map(label2id)

    tr, va, te = [], [], []
    for c in classes:
        sub = data[data["intent"] == c]
        n = len(sub)
        i, j = int(n * TRAIN_FRAC), int(n * (TRAIN_FRAC + VAL_FRAC))
        tr.append(sub.iloc[:i]); va.append(sub.iloc[i:j]); te.append(sub.iloc[j:])
    shuf = lambda p: pd.concat(p).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    train, val, weak_test = shuf(tr), shuf(va), shuf(te)

    SPLITS9.mkdir(parents=True, exist_ok=True)
    cols = ["tweet_id", "clean_text", "intent", "confidence", "label"]
    train[cols].to_csv(SPLITS9 / "train.csv", index=False)
    val[cols].to_csv(SPLITS9 / "val.csv", index=False)
    weak_test[cols].to_csv(SPLITS9 / "weak_test.csv", index=False)
    (SPLITS9 / "id2label.json").write_text(
        json.dumps({str(i): c for c, i in label2id.items()}, indent=2))
    print(f"train {len(train):,} | val {len(val):,} | weak_test {len(weak_test):,}")

    (RESULTS / "00b_dataset9_manifest.json").write_text(json.dumps({
        "step": "00b_add_other_class",
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED, "classes": classes,
        "rationale": ("The 8-class model could not reject out-of-scope messages, "
                      "which are 18.6% of the hand-annotated gold set. The reject "
                      "class is trained on messages the keyword rules failed to "
                      "match. Gold messages were excluded from the pool before "
                      "any of this, and gold labels are not used here."),
        "per_class": dist,
        "splits": {"train": len(train), "val": len(val),
                   "weak_test": len(weak_test)},
    }, indent=2))
    print(f"-> results/00b_dataset9_manifest.json")
    print(f"-> data/splits_9class/")


if __name__ == "__main__":
    main()
