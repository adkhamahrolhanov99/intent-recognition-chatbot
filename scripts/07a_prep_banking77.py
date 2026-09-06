#!/usr/bin/env python3
"""Convert Banking77 into the splits layout 01_train.py already reads.

The point of the pilot is that the training code is not re-implemented. This
script writes banking77_splits/ with exactly the columns and files
01_train.py expects, so that script runs against Banking77 unchanged:

    python3 01_train.py --only distilbert

Everything downstream of the data is therefore identical to the Twitter run:
same model, same hyperparameters, same trainer, same metrics. The only thing
that differs is the input, which is the whole point of a control.

Banking77 (Casanueva et al., 2020) ships with human labels and an official test
split, so there is no weak labelling stage here and no gold set to hold out.
The official test split is written as val.csv, since 01_train.py evaluates
against val.csv.

Usage:
  python3 07a_prep_banking77.py
  python3 07a_prep_banking77.py --out /content/splits    # for Colab
"""
from __future__ import annotations

import argparse
import io
import json
import urllib.request
from pathlib import Path

import pandas as pd

RAW = ("https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/"
       "master/banking_data/{}.csv")
CACHE = Path(__file__).resolve().parent.parent / "data" / "banking77"


def fetch(split: str) -> pd.DataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    local = CACHE / f"{split}.csv"
    if local.exists():
        return pd.read_csv(local)
    try:
        from datasets import load_dataset
        ds = load_dataset("PolyAI/banking77")
        names = ds["train"].features["label"].names
        key = "train" if split == "train" else "test"
        df = pd.DataFrame({"text": ds[key]["text"],
                           "category": [names[i] for i in ds[key]["label"]]})
    except Exception:
        df = pd.read_csv(io.StringIO(
            urllib.request.urlopen(RAW.format(split), timeout=60)
            .read().decode("utf-8")))
    df.to_csv(local, index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None,
                    help="output directory (default: data/banking77_splits)")
    args = ap.parse_args()

    root = Path(__file__).resolve().parent.parent
    out = Path(args.out) if args.out else root / "data" / "banking77_splits"
    out.mkdir(parents=True, exist_ok=True)

    tr, te = fetch("train"), fetch("test")
    labels = sorted(tr["category"].unique())
    label2id = {l: i for i, l in enumerate(labels)}
    print(f"train {len(tr):,} | test {len(te):,} | {len(labels)} intents")

    def convert(df, start_id):
        # Same column names and order 01_train.py reads. confidence is 1.0
        # throughout: these are human annotations, not weak labels, so there is
        # no rule-match score to record.
        return pd.DataFrame({
            "tweet_id": range(start_id, start_id + len(df)),
            "clean_text": df["text"].fillna("").astype(str),
            "intent": df["category"],
            "confidence": 1.0,
            "label": [label2id[c] for c in df["category"]],
        })

    train = convert(tr, 0)
    val = convert(te, len(tr))          # 01_train.py evaluates against val.csv

    train.to_csv(out / "train.csv", index=False)
    val.to_csv(out / "val.csv", index=False)
    (out / "id2label.json").write_text(
        json.dumps({str(i): l for l, i in label2id.items()}, indent=2))

    print(f"\nwrote {out}")
    for f in ("train.csv", "val.csv", "id2label.json"):
        print(f"  {f:16} {(out / f).stat().st_size/1e6:.2f} MB")

    # Verify against the layout the Twitter splits use, so a mismatch surfaces
    # here rather than as a KeyError twenty minutes into training.
    ref = root / "data" / "splits" / "train.csv"
    if ref.exists():
        want = list(pd.read_csv(ref, nrows=1).columns)
        got = list(train.columns)
        print(f"\n  columns match the Twitter splits: {got == want}")
        if got != want:
            print(f"    expected {want}\n    got      {got}")
    print(f"  label ids contiguous 0..{len(labels)-1}: "
          f"{sorted(label2id.values()) == list(range(len(labels)))}")
    print("\nNext:  python3 01_train.py --only distilbert")


if __name__ == "__main__":
    main()
