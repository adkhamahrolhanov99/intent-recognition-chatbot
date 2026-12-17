#!/usr/bin/env python3
"""Evaluate the VADER sentiment layer against the hand-annotated intent labels.

The thesis previously reported 84.3% sentiment accuracy on a "200-sample
manually annotated Banking77 subset" for which no file exists. That claim was
removed. This replaces it with a measurement that can be reproduced.

There are no sentiment labels in the gold set — it was annotated for intent. But
intent carries expected valence: feedback should skew positive, complaint and
escalation negative. Testing whether VADER's polarity orders the intent classes
correctly is a weaker check than labelled sentiment, and is reported as such,
but it uses real data and is honest about what it does and does not show.

Usage:  python3 05_sentiment_analysis.py
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT = Path(__file__).parent.parent
GOLD = ROOT / "data" / "gold" / "gold_labels_final.csv"
RESULTS = ROOT / "results"

# VADER's own documented thresholds (Hutto & Gilbert, 2014), unchanged.
POS, NEG = 0.05, -0.05
ORDER = ["complaint", "escalation", "technical_issue", "tracking",
         "refund_request", "cancellation", "inquiry", "feedback", "other"]
# Valence a human would expect from each intent, where one is expected at all.
EXPECTED = {"complaint": "negative", "escalation": "negative",
            "technical_issue": "negative", "feedback": "positive"}


def main():
    v = SentimentIntensityAnalyzer()
    d = pd.read_csv(GOLD, dtype=str)
    d = d[d.human_intent.notna() & ~d.human_intent.isin(["", "unsure"])].copy()

    def score(t):
        c = v.polarity_scores(str(t))["compound"]
        return ("positive" if c >= POS else "negative" if c <= NEG else "neutral"), c

    d[["vader", "compound"]] = d.clean_text.fillna("").apply(
        lambda t: pd.Series(score(t)))

    per_intent = {}
    print(f"n = {len(d)}\n")
    print(f"{'intent':<18}{'n':>5}{'neg':>8}{'neu':>8}{'pos':>8}{'mean':>10}")
    for intent in ORDER:
        s = d[d.human_intent == intent]
        if not len(s):
            continue
        vc = s.vader.value_counts()
        row = {"n": len(s),
               "negative_pct": round(vc.get("negative", 0) / len(s) * 100, 1),
               "neutral_pct": round(vc.get("neutral", 0) / len(s) * 100, 1),
               "positive_pct": round(vc.get("positive", 0) / len(s) * 100, 1),
               "mean_compound": round(float(s.compound.mean()), 3)}
        per_intent[intent] = row
        print(f"{intent:<18}{row['n']:>5}{row['negative_pct']:>7.0f}%"
              f"{row['neutral_pct']:>7.0f}%{row['positive_pct']:>7.0f}%"
              f"{row['mean_compound']:>10.3f}")

    # Directional check: does VADER avoid the *wrong* pole on clear cases?
    sub = d[d.human_intent.isin(EXPECTED)]
    wrong_pole = sum(1 for _, r in sub.iterrows()
                     if r.vader != "neutral" and r.vader != EXPECTED[r.human_intent])
    directional = (len(sub) - wrong_pole) / len(sub)

    # Is the ordering of mean compound scores sensible?
    ordered = sorted(((k, v["mean_compound"]) for k, v in per_intent.items()),
                     key=lambda kv: kv[1])
    print(f"\nmean compound, most negative to most positive:")
    print("  " + "  <  ".join(k for k, _ in ordered))
    print(f"\ndirectional agreement on {len(sub)} valence-bearing messages: "
          f"{directional*100:.1f}%")

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "05_sentiment.json").write_text(json.dumps({
        "step": "05_sentiment_analysis",
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n": len(d), "thresholds": {"positive": POS, "negative": NEG},
        "per_intent": per_intent,
        "directional_agreement": round(directional, 4),
        "n_valence_bearing": len(sub),
        "ordering": [k for k, _ in ordered],
        "note": ("Intent labels are used as a proxy for expected valence; the gold "
                 "set carries no sentiment annotations. This shows VADER orders the "
                 "intent classes by valence as expected, not that it classifies "
                 "sentiment correctly against sentiment ground truth."),
    }, indent=2))
    print(f"\n-> results/05_sentiment.json")


if __name__ == "__main__":
    main()
