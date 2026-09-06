#!/usr/bin/env python3
"""Turn the raw Colab training log into a figure and a table.

The log holds real data worth reporting - per-epoch validation metrics, loss
curves, wall-clock training times - but it is buried under progress-bar noise.
Screenshotting it is unreadable at print size; this extracts the numbers.

Usage:
  python3 parse_training_log.py                     # ../results/colab_training_log.txt
  python3 parse_training_log.py --log path/to.txt
"""
import argparse, ast, json, re
from pathlib import Path

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def parse(text):
    """Pull the dicts transformers prints, and split them by model section."""
    models, current = {}, None
    header = re.compile(r"===\s*([\w\-\.]+)")
    # Trainer logs plain python dicts, one per line, mixed into the noise.
    entry = re.compile(r"\{'(?:loss|eval_loss|train_runtime)'.*?\}")

    for line in text.splitlines():
        h = header.search(line)
        if h:
            name = h.group(1).lower()
            if "tf-idf" in line.lower() or "tfidf" in name:
                current = "tfidf_lr"
            elif "distilbert" in name:
                current = "distilbert"
            elif "bert" in name:
                current = "bert_base"
            else:
                current = name
            models.setdefault(current, {"train": [], "eval": [], "summary": {}})
            continue
        if current is None:
            continue
        for m in entry.finditer(line):
            try:
                d = ast.literal_eval(m.group(0))
            except (ValueError, SyntaxError):
                continue
            if "eval_accuracy" in d:
                models[current]["eval"].append(d)
            elif "train_runtime" in d:
                models[current]["summary"] = d
            elif "loss" in d:
                models[current]["train"].append(d)
    return {k: v for k, v in models.items() if v["train"] or v["eval"]}


def make_figure(models, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    colours = {"distilbert": "#1f77b4", "bert_base": "#d62728"}
    label = {"distilbert": "DistilBERT", "bert_base": "BERT-base"}

    for name, d in models.items():
        c = colours.get(name, "#666666")
        if d["train"]:
            xs = [e["epoch"] for e in d["train"]]
            ys = [e["loss"] for e in d["train"]]
            ax1.plot(xs, ys, color=c, lw=1.6, label=label.get(name, name))
        if d["eval"]:
            xs = [e["epoch"] for e in d["eval"]]
            ys = [e["eval_accuracy"] * 100 for e in d["eval"]]
            ax2.plot(xs, ys, "o-", color=c, lw=1.6, ms=6,
                     label=label.get(name, name))
            for x, y in zip(xs, ys):
                ax2.annotate(f"{y:.2f}", (x, y), textcoords="offset points",
                             xytext=(0, 7), ha="center", fontsize=8, color=c)

    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Training loss")
    ax1.set_title("Training loss", fontsize=11)
    ax1.grid(alpha=.25); ax1.legend(frameon=False, fontsize=9)

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation accuracy (%)")
    # The y-label says what this actually measures, so the figure cannot be
    # mistaken for accuracy against human labels.
    ax2.set_title("Agreement with weak labels (validation split)", fontsize=11)
    ax2.grid(alpha=.25); ax2.legend(frameon=False, fontsize=9, loc="lower right")

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print(f"  figure -> {out.name} (+ .pdf)")


def make_table(models):
    rows = []
    for name, d in models.items():
        if not d["eval"]:
            continue
        last = d["eval"][-1]
        s = d["summary"]
        rows.append({
            "model": name,
            "epochs": int(last.get("epoch", 0)),
            "final_val_accuracy": round(last["eval_accuracy"] * 100, 2),
            "final_val_macro_f1": round(last.get("eval_macro_f1", 0), 4),
            "final_eval_loss": round(last.get("eval_loss", 0), 4),
            "train_seconds": round(s.get("train_runtime", 0), 1),
            "train_samples_per_second": round(s.get("train_samples_per_second", 0), 1),
            "per_epoch": [{"epoch": e["epoch"],
                           "accuracy": round(e["eval_accuracy"] * 100, 2),
                           "macro_f1": round(e.get("eval_macro_f1", 0), 4),
                           "loss": round(e.get("eval_loss", 0), 4)}
                          for e in d["eval"]],
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(RESULTS / "colab_training_log.txt"))
    args = ap.parse_args()

    p = Path(args.log)
    if not p.exists():
        raise SystemExit(f"No log at {p}\n"
                         "Copy the whole Colab output into that file first.")

    models = parse(p.read_text(errors="replace"))
    if not models:
        raise SystemExit("Parsed no training entries — is this the right log?")

    print(f"Parsed {len(models)} model sections: {', '.join(models)}")
    rows = make_table(models)

    print(f"\n{'model':<16}{'epochs':>8}{'val acc':>10}{'macro-F1':>11}{'train s':>10}")
    for r in rows:
        print(f"{r['model']:<16}{r['epochs']:>8}{r['final_val_accuracy']:>9.2f}%"
              f"{r['final_val_macro_f1']:>11.4f}{r['train_seconds']:>10.0f}")

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "01_training_curves.json").write_text(json.dumps(
        {"note": ("Validation accuracy here is agreement with the WEAK labels, "
                  "not accuracy against human annotation. Never quote these as "
                  "the headline result."),
         "models": rows}, indent=2))
    print(f"\n  data   -> results/01_training_curves.json")
    try:
        make_figure(models, FIGURES / "fig_training_curves.png")
    except ImportError:
        print("  (matplotlib not installed — pip install matplotlib for the figure)")


if __name__ == "__main__":
    main()
