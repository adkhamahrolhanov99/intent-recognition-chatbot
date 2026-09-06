#!/usr/bin/env python3
"""Step 0 — build training data from the raw dump, holding the gold set out.

Runs in three cached stages so a long run can be resumed rather than restarted:

  1  load, clean, deduplicate, remove the gold messages   -> cache/pool.parquet
  2  apply the weak labeller (vectorised)                 -> cache/labelled.parquet
  3  balance, split, write the manifest                   -> data/splits/

Each stage skips if its output already exists. Use --force to redo one.

Three properties of this stage matter for the evaluation later on:
  * the gold messages are removed before splitting, so test data cannot leak
  * labeller coverage is measured and recorded rather than assumed
  * every choice (seed, caps, split sizes) is written to the manifest

Usage:
  python3 00_build_dataset.py              # all stages, resuming
  python3 00_build_dataset.py --stage 2    # just one
  python3 00_build_dataset.py --force      # ignore the cache
"""
import argparse, json, re, sys, time, warnings
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
RAW = ROOT / "data" / "raw" / "twcs.csv"
GOLD = ROOT / "data" / "gold" / "gold_pool.csv"
CACHE = ROOT / "data" / "cache"
SPLITS = ROOT / "data" / "splits"
RESULTS = ROOT / "results"

SEED = 42
MAX_PER_CLASS = 5000
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15


def load_rules():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from intent_rules import INTENT_RULES
    return INTENT_RULES


# ---------------------------------------------------------------- stage 1
def stage1(force=False):
    out = CACHE / "pool.parquet"
    if out.exists() and not force:
        print(f"1. cached ({out.name})")
        return pd.read_parquet(out)

    print("1. loading raw dump")
    t0 = time.time()
    df = pd.read_csv(RAW, dtype=str)
    print(f"   {len(df):,} rows ({time.time()-t0:.0f}s)")

    inbound = df[df["inbound"].str.strip().str.lower() == "true"].copy()
    s = (inbound["text"].fillna("")
         .str.replace(r"@\w+", "", regex=True)
         .str.replace(r"http\S+|www\S+", "", regex=True)
         .str.replace(r"\s+", " ", regex=True).str.strip())
    inbound["clean_text"] = s
    inbound = inbound[inbound["clean_text"].str.len() > 5]
    inbound = inbound.drop_duplicates(subset="clean_text").reset_index(drop=True)
    print(f"   {len(inbound):,} cleaned, deduplicated inbound messages")

    # Hold the gold set out by text — tweet_id is not reliably stable.
    gold = set(pd.read_csv(GOLD, dtype=str)["clean_text"].dropna())
    before = len(inbound)
    inbound = inbound[~inbound["clean_text"].isin(gold)].reset_index(drop=True)
    removed = before - len(inbound)
    print(f"   held out {removed:,} gold messages of {len(gold):,}")
    if removed < len(gold) * 0.9:
        print("   WARNING: fewer removed than expected — check the join")

    inbound.attrs = {}
    keep = ["tweet_id", "clean_text"]
    CACHE.mkdir(parents=True, exist_ok=True)
    inbound[keep].to_parquet(out, index=False)
    (CACHE / "stage1_meta.json").write_text(json.dumps(
        {"cleaned_inbound": before, "gold_held_out": int(removed),
         "after_holdout": len(inbound), "raw_rows": len(df)}))
    print(f"   -> {out.name} ({time.time()-t0:.0f}s)")
    return inbound[keep]


# ---------------------------------------------------------------- stage 2
def stage2(pool, force=False):
    out = CACHE / "labelled.parquet"
    if out.exists() and not force:
        print(f"2. cached ({out.name})")
        return pd.read_parquet(out)

    print("2. applying the weak labeller (vectorised)")
    t0 = time.time()
    rules = load_rules()
    low = pool["clean_text"].str.lower()

    # Count pattern hits per class. Several patterns contain capture groups,
    # which pandas warns about; matching is unaffected, so silence it.
    # Each class is cached as it completes: the inquiry rules in particular are
    # slow, and losing 20 minutes of work to an interrupted run is avoidable.
    cdir = CACHE / "counts"
    cdir.mkdir(parents=True, exist_ok=True)
    counts = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for c, pats in rules.items():
            cf = cdir / f"{c}.parquet"
            if cf.exists() and not force:
                counts[c] = pd.read_parquet(cf)["n"]
                print(f"   {c:<18} {int((counts[c] > 0).sum()):>9,} messages hit (cached)")
                continue
            ct = sum(low.str.contains(p, regex=True, na=False).astype("int16")
                     for p in pats)
            pd.DataFrame({"n": ct}).to_parquet(cf, index=False)
            counts[c] = ct
            print(f"   {c:<18} {int((ct > 0).sum()):>9,} messages hit", flush=True)

    # Same semantics as the original label_text(): a first pass claiming
    # messages where >=2 patterns of one class agree (confidence 1.0), then a
    # second pass for single-pattern hits (0.7). Classes are tried in
    # definition order, most specific first.
    intent = pd.Series(pd.NA, index=pool.index, dtype="object")
    conf = pd.Series(0.0, index=pool.index, dtype="float32")
    for threshold, score in ((2, 1.0), (1, 0.7)):
        for c in rules:
            hit = intent.isna() & (counts[c] >= threshold)
            intent[hit] = c
            conf[hit] = score

    pool = pool.assign(intent=intent, confidence=conf)
    matched = pool["intent"].notna().sum()
    cov = matched / len(pool)
    print(f"   matched {matched:,} / {len(pool):,} ({cov*100:.1f}%)")
    print(f"   unmatched and discarded: {len(pool)-matched:,} ({(1-cov)*100:.1f}%)")

    pool.to_parquet(out, index=False)
    print(f"   -> {out.name} ({time.time()-t0:.0f}s)")
    return pool


# ---------------------------------------------------------------- stage 3
def stage3(pool):
    print("3. balancing and splitting")
    t0 = time.time()
    rules = load_rules()
    classes = list(rules)
    label2id = {c: i for i, c in enumerate(classes)}

    labelled = pool[pool["intent"].notna()]
    parts, dist = [], {}
    for c in classes:
        sub = labelled[labelled["intent"] == c]
        take = min(len(sub), MAX_PER_CLASS)
        dist[c] = {"available": int(len(sub)), "taken": int(take)}
        print(f"   {c:<18} {len(sub):>9,} available -> {take:>6,} taken")
        if take:
            parts.append(sub.sample(take, random_state=SEED))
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

    SPLITS.mkdir(parents=True, exist_ok=True)
    cols = ["tweet_id", "clean_text", "intent", "confidence", "label"]
    train[cols].to_csv(SPLITS / "train.csv", index=False)
    val[cols].to_csv(SPLITS / "val.csv", index=False)
    weak_test[cols].to_csv(SPLITS / "weak_test.csv", index=False)
    (SPLITS / "id2label.json").write_text(
        json.dumps({str(i): c for c, i in label2id.items()}, indent=2))
    print(f"   train {len(train):,} | val {len(val):,} | weak_test {len(weak_test):,}")

    meta = json.loads((CACHE / "stage1_meta.json").read_text())
    matched = int(pool["intent"].notna().sum())
    manifest = {
        "step": "00_build_dataset",
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": SEED,
        "source": {"file": RAW.name, "rows": meta["raw_rows"]},
        "pool": meta,
        "weak_labeller": {
            "rules_from": "scripts/intent_rules.py",
            "classes": classes,
            "n_patterns": sum(len(v) for v in rules.values()),
            "matched": matched,
            "coverage": round(matched / len(pool), 4),
            "discarded_unmatched": int(len(pool) - matched),
            "confidence_scheme": {"two_or_more_patterns": 1.0, "one_pattern": 0.7},
        },
        "balancing": {"max_per_class": MAX_PER_CLASS, "per_class": dist},
        "splits": {"train": len(train), "val": len(val), "weak_test": len(weak_test),
                   "fractions": [TRAIN_FRAC, VAL_FRAC,
                                 round(1 - TRAIN_FRAC - VAL_FRAC, 2)]},
        "note": ("weak_test diagnoses agreement with the labeller only. All reported "
                 "performance comes from the hand-annotated gold set, which was "
                 "removed from the pool before any split was made."),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "00_dataset_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"   -> results/00_dataset_manifest.json ({time.time()-t0:.0f}s)")

    cov = manifest["weak_labeller"]["coverage"]
    print(f"\nThe rules cover {cov*100:.1f}% of real customer messages;")
    print(f"{(1-cov)*100:.1f}% match nothing and are dropped before training.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2, 3])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    # --stage N runs that stage, reusing caches unless --force is also given.
    if args.stage == 1:
        stage1(force=args.force); return
    if args.stage == 2:
        stage2(stage1(), force=args.force); return
    if args.stage == 3:
        stage3(stage2(stage1())); return

    stage3(stage2(stage1(force=args.force), force=args.force))


if __name__ == "__main__":
    main()
