#!/usr/bin/env python3
"""Inter-annotator agreement for the gold test set, plus regex-vs-human agreement.

Produces the three numbers §3.3 leaves as placeholders:
  1. Cohen's kappa between the two annotators on the overlap subset
  2. rule coverage   — how often the regex fired at all
  3. rule accuracy   — how often it was right when it did fire

Usage:
  python3 compute_kappa.py \
      --rater-a ../data/annotations_rater_a.csv \
      --rater-b ../data/annotations_rater_b.csv \
      --key     ../data/gold_pool_key.csv
"""
import argparse, itertools, json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent
CLASSES = ["escalation", "cancellation", "refund_request", "tracking",
           "technical_issue", "feedback", "complaint", "inquiry", "other"]

# Landis & Koch (1977) benchmarks.
BANDS = [(0.81, "almost perfect"), (0.61, "substantial"), (0.41, "moderate"),
         (0.21, "fair"), (0.00, "slight"), (-1.0, "poor")]


def band(k):
    return next(name for lo, name in BANDS if k >= lo)


def cohens_kappa(a, b, labels):
    """Unweighted Cohen's kappa. Written out rather than imported so the
    calculation is visible and checkable in the thesis appendix."""
    n = len(a)
    if n == 0:
        raise SystemExit("No overlapping annotations to compare.")
    idx = {l: i for i, l in enumerate(labels)}
    k = len(labels)
    m = [[0] * k for _ in range(k)]
    for x, y in zip(a, b):
        m[idx[x]][idx[y]] += 1

    po = sum(m[i][i] for i in range(k)) / n
    rows = [sum(m[i]) for i in range(k)]
    cols = [sum(m[i][j] for i in range(k)) for j in range(k)]
    pe = sum(rows[i] * cols[i] for i in range(k)) / (n * n)
    kappa = (po - pe) / (1 - pe) if pe != 1 else 1.0
    return kappa, po, pe, m


def load(path, col="human_intent"):
    df = pd.read_csv(path, dtype=str)
    if "gold_id" not in df or col not in df:
        raise SystemExit(f"{path} needs columns gold_id and {col}")
    df = df[df[col].notna() & (df[col].str.strip() != "")]
    return df.set_index("gold_id")[col].str.strip().to_dict()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rater-a", required=True)
    ap.add_argument("--rater-b", required=True)
    ap.add_argument("--key", default=str(ROOT / "data" / "gold_pool_key.csv"))
    ap.add_argument("--out", default=str(ROOT / "output" / "gold_set_reliability.json"))
    args = ap.parse_args()

    a, b = load(args.rater_a), load(args.rater_b)
    shared = sorted(set(a) & set(b))
    print(f"Rater A: {len(a):,} annotated")
    print(f"Rater B: {len(b):,} annotated")
    print(f"Overlap: {len(shared):,}")

    # 'unsure' from either annotator is excluded, per §3.3.3, and counted.
    unsure = [g for g in shared if "unsure" in (a[g], b[g])]
    usable = [g for g in shared if g not in unsure]
    print(f"Excluded as unsure: {len(unsure)}")
    print(f"Compared: {len(usable):,}\n")

    la = [a[g] for g in usable]
    lb = [b[g] for g in usable]
    labels = sorted(set(la) | set(lb), key=lambda x: (x not in CLASSES, x))

    kappa, po, pe, matrix = cohens_kappa(la, lb, labels)
    print(f"Observed agreement  po = {po:.4f}")
    print(f"Chance agreement    pe = {pe:.4f}")
    print(f"Cohen's kappa       κ  = {kappa:.4f}  ({band(kappa)},"
          f" Landis & Koch 1977)\n")

    disagreements = [(g, a[g], b[g]) for g in usable if a[g] != b[g]]
    if disagreements:
        pairs = {}
        for _, x, y in disagreements:
            pairs[tuple(sorted((x, y)))] = pairs.get(tuple(sorted((x, y))), 0) + 1
        print("Most common disagreements:")
        for (x, y), c in sorted(pairs.items(), key=lambda kv: -kv[1])[:8]:
            print(f"  {c:>3}x  {x} ↔ {y}")
        print()

    # The rules against the human labels, rather than against themselves.
    rule_stats = None
    key_path = Path(args.key)
    if key_path.exists():
        key = pd.read_csv(key_path, dtype=str).set_index("gold_id")
        gold = {g: a[g] for g in a if a[g] != "unsure"}
        common = [g for g in gold if g in key.index]
        fired = [g for g in common
                 if isinstance(key.loc[g, "regex_intent"], str)
                 and key.loc[g, "regex_intent"].strip() not in ("", "nan")]
        correct = [g for g in fired if key.loc[g, "regex_intent"] == gold[g]]
        cov = len(fired) / len(common) if common else 0
        acc_fired = len(correct) / len(fired) if fired else 0
        acc_all = len(correct) / len(common) if common else 0
        rule_stats = {"n": len(common), "fired": len(fired),
                      "coverage": cov, "accuracy_when_fired": acc_fired,
                      "accuracy_overall": acc_all}
        print("Regex labeller vs human ground truth")
        print(f"  coverage (rule fired at all)     {cov*100:>6.1f}%  "
              f"({len(fired):,}/{len(common):,})")
        print(f"  accuracy where it fired          {acc_fired*100:>6.1f}%")
        print(f"  accuracy over all messages       {acc_all*100:>6.1f}%")
        print(f"\n  → Table 6.5 currently reports the rule-based baseline at 100%.")
        print(f"    Against human labels it is {acc_all*100:.1f}%.")
    else:
        print(f"(no key file at {key_path} — skipping regex comparison)")

    out = {
        "n_rater_a": len(a), "n_rater_b": len(b),
        "n_overlap": len(shared), "n_excluded_unsure": len(unsure),
        "n_compared": len(usable),
        "cohens_kappa": kappa, "observed_agreement": po,
        "chance_agreement": pe, "interpretation": band(kappa),
        "labels": labels,
        "confusion_matrix": matrix,
        "disagreements": disagreements[:200],
        "rule_vs_human": rule_stats,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
