#!/usr/bin/env python3
"""Generate the Chapter 6 figures from the results files.

  fig_latency        classifier latency by model and format   (needs 03)
  fig_per_class_f1   per-class F1 across models               (needs 02)
  fig_accuracy       accuracy vs agreement-with-weak-labels    (needs 02)

The last one is the figure the thesis has never had: it shows the gap between
what each model scores against human judgement and against the keyword rules.
That gap is the whole argument.

Skips any figure whose inputs are missing, so it can be run at any point.

Usage:  python3 make_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

LABEL = {"rule_based": "Keyword rules", "tfidf_lr": "TF-IDF + LR",
         "distilbert": "DistilBERT", "distilbert_onnx_int8": "DistilBERT INT8",
         "bert_base": "BERT-base", "distilbert_fp32": "DistilBERT FP32",
         "bert_base_fp32": "BERT-base FP32"}
BLUE, RED, GREY = "#1f77b4", "#d62728", "#8c8c8c"


def load(name):
    p = RESULTS / name
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    if isinstance(d, dict) and str(d.get("status", "")).startswith("PLACEHOLDER"):
        return None
    return d


def save(fig, stem):
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{stem}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  {stem}.png (+ .pdf)")


def fig_latency(lat):
    c = lat["classifier_latency"]
    order = [k for k in ("bert_base_fp32", "distilbert_fp32", "distilbert_onnx_int8")
             if k in c]
    if not order:
        return
    x = np.arange(len(order))
    w = 0.26
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, (stat, lab, col) in enumerate([("mean_ms", "Mean", GREY),
                                          ("p95_ms", "P95", BLUE),
                                          ("p99_ms", "P99", RED)]):
        vals = [c[k][stat] for k in order]
        bars = ax.bar(x + (i - 1) * w, vals, w, label=lab, color=col)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.2f}", (b.get_x() + b.get_width() / 2, v),
                        textcoords="offset points", xytext=(0, 3),
                        ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL.get(k, k) for k in order])
    ax.set_ylabel("Latency (ms)")
    dev = lat.get("device", {}).get("cpu", "CPU")
    n = lat.get("protocol", {}).get("measured_requests", "")
    ax.set_title(f"Single-request classifier latency — {dev}, CPU only "
                 f"(n={n})", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig_latency")


def fig_per_class(gold):
    models = [k for k in ("rule_based", "tfidf_lr", "distilbert",
                          "distilbert_onnx_int8", "bert_base")
              if k in gold["models"]]
    classes = gold["intent_classes"]
    if not models or not classes:
        return
    x = np.arange(len(classes))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(11, 4.6))
    cmap = plt.get_cmap("tab10")
    for i, m in enumerate(models):
        per = gold["models"][m]["per_class"]
        vals = [per.get(c, {}).get("f1-score", 0) for c in classes]
        ax.bar(x + (i - (len(models) - 1) / 2) * w, vals, w,
               label=LABEL.get(m, m), color=cmap(i))
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace("_", " ") for c in classes],
                       rotation=25, ha="right")
    ax.set_ylabel("F1-score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Per-class F1 against hand-annotated ground truth", fontsize=11)
    ax.legend(frameon=False, fontsize=9, ncol=len(models))
    ax.grid(axis="y", alpha=.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig_per_class_f1")


def fig_accuracy_gap(gold):
    """The central figure: human-label accuracy vs agreement with the rules."""
    agree = gold.get("agreement_with_weak_labeller", {})
    models = [k for k in ("tfidf_lr", "distilbert", "distilbert_onnx_int8",
                          "bert_base") if k in gold["models"]]
    if not models:
        return
    x = np.arange(len(models))
    w = 0.36
    acc = [gold["models"][m]["accuracy"] * 100 for m in models]
    agr = [(agree.get(m) or 0) * 100 for m in models]

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    b1 = ax.bar(x - w / 2, acc, w, label="Accuracy vs human labels", color=BLUE)
    b2 = ax.bar(x + w / 2, agr, w, label="Agreement with keyword rules", color=GREY)
    for bars in (b1, b2):
        for b in bars:
            if b.get_height() > 0:
                ax.annotate(f"{b.get_height():.1f}",
                            (b.get_x() + b.get_width() / 2, b.get_height()),
                            textcoords="offset points", xytext=(0, 3),
                            ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL.get(m, m) for m in models])
    ax.set_ylabel("Percent")
    ax.set_ylim(0, 105)
    ax.set_title("What the models actually learned: human ground truth vs the "
                 "labelling heuristic", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig_accuracy_vs_agreement")


def main():
    print("Generating figures")
    lat, gold = load("03_latency.json"), load("02_gold_evaluation.json")
    made = 0
    if lat:
        fig_latency(lat); made += 1
    else:
        print("  skipped fig_latency — run 03_benchmark_latency.py")
    if gold:
        fig_per_class(gold); fig_accuracy_gap(gold); made += 2
    else:
        print("  skipped fig_per_class_f1 and fig_accuracy_vs_agreement "
              "— run 02_evaluate_gold.py")
    print(f"\n{made} figure(s) in {FIGURES}")


if __name__ == "__main__":
    main()
