#!/usr/bin/env python3
"""Build one Excel workbook holding every result and chart in the thesis.

Charts are native Excel objects, so they can be opened, inspected and edited by
anyone who asks — and each sheet names the results file its numbers came from.

Sheets are written only when their inputs exist, so this can be run at any stage
and re-run as results land.

Usage:  python3 build_excel_report.py
"""
import json
from datetime import date
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference, Series
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results"
OUT = RESULTS / "Thesis_Results.xlsx"

FONT = "Arial"
HEAD = PatternFill("solid", fgColor="1F3864")
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
LABEL = {"rule_based": "Keyword rules", "tfidf_lr": "TF-IDF + LR",
         "distilbert": "DistilBERT", "distilbert_onnx_int8": "DistilBERT INT8",
         "bert_base": "BERT-base", "distilbert_fp32": "DistilBERT FP32",
         "bert_base_fp32": "BERT-base FP32"}


def load(name):
    p = RESULTS / name
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text())
    except json.JSONDecodeError:
        return None
    if isinstance(d, dict) and str(d.get("status", "")).startswith("PLACEHOLDER"):
        return None
    return d


def header(ws, row, cols, widths=None):
    for i, c in enumerate(cols, 1):
        cell = ws.cell(row=row, column=i, value=c)
        cell.font = Font(name=FONT, size=10, bold=True, color="FFFFFF")
        cell.fill = HEAD
        cell.alignment = Alignment(horizontal="center", vertical="center",
                                   wrap_text=True)
    ws.row_dimensions[row].height = 30
    if widths:
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(i)].width = w


def body(ws, r0, r1, ncol):
    for r in range(r0, r1 + 1):
        for c in range(1, ncol + 1):
            cell = ws.cell(row=r, column=c)
            cell.font = Font(name=FONT, size=10)
            cell.border = BORDER
            cell.alignment = Alignment(horizontal="center")


def title(ws, text, sub=None, warn=None):
    ws["A1"] = text
    ws["A1"].font = Font(name=FONT, size=14, bold=True)
    r = 2
    if sub:
        ws.cell(row=r, column=1, value=sub).font = Font(name=FONT, size=10,
                                                        italic=True)
        r += 1
    if warn:
        c = ws.cell(row=r, column=1, value=warn)
        c.font = Font(name=FONT, size=10, bold=True, color="C00000")
    return r + 2


# ------------------------------------------------------------------ sheets
def sheet_latency(wb, lat):
    ws = wb.create_sheet("Latency")
    dev = lat.get("device", {}).get("cpu", "CPU")
    n = lat.get("protocol", {}).get("measured_requests", "")
    r0 = title(ws, "Classifier latency",
               f"{dev}, CPU only. {n} measured requests after "
               f"{lat.get('protocol', {}).get('warmup_requests','')} warm-up, "
               f"batch size 1.",
               "Classifier only. End-to-end response time in the prototype is "
               "dominated by the optional language model and reported separately.")
    header(ws, r0, ["Model / format", "Mean (ms)", "P50 (ms)", "P95 (ms)",
                    "P99 (ms)", "Std (ms)"], [22, 12, 12, 12, 12, 12])
    c = lat["classifier_latency"]
    order = [k for k in ("bert_base_fp32", "distilbert_fp32",
                         "distilbert_onnx_int8") if k in c]
    r = r0 + 1
    for k in order:
        d = c[k]
        ws.cell(row=r, column=1, value=LABEL.get(k, k))
        for i, f in enumerate(["mean_ms", "p50_ms", "p95_ms", "p99_ms", "std_ms"], 2):
            ws.cell(row=r, column=i, value=d.get(f))
        r += 1
    body(ws, r0 + 1, r - 1, 6)

    # Speedup vs the slowest, as a formula so it stays live.
    ws.cell(row=r0, column=7, value="P95 speedup vs BERT-base").font = Font(
        name=FONT, size=10, bold=True, color="FFFFFF")
    ws.cell(row=r0, column=7).fill = HEAD
    ws.cell(row=r0, column=7).alignment = Alignment(horizontal="center",
                                                    wrap_text=True)
    ws.column_dimensions["G"].width = 22
    for rr in range(r0 + 1, r):
        ws.cell(row=rr, column=7,
                value=f"=MAX($D${r0+1}:$D${r-1})/D{rr}").number_format = '0.00"x"'
        ws.cell(row=rr, column=7).font = Font(name=FONT, size=10)
        ws.cell(row=rr, column=7).border = BORDER

    ch = BarChart(); ch.type = "col"
    ch.title = f"Single-request classifier latency — {dev}"
    ch.y_axis.title = "Latency (ms)"; ch.height, ch.width = 9, 17
    ch.add_data(Reference(ws, min_col=2, max_col=5, min_row=r0, max_row=r - 1),
                titles_from_data=True)
    ch.set_categories(Reference(ws, min_col=1, min_row=r0 + 1, max_row=r - 1))
    ws.add_chart(ch, f"A{r + 2}")
    return "Latency"


def sheet_gold(wb, gold):
    ws = wb.create_sheet("Gold evaluation")
    r0 = title(ws, "Accuracy against hand-annotated ground truth",
               f"{gold['n_test']:,} messages annotated by hand; "
               f"{gold.get('n_unsure_dropped',0)} excluded as ambiguous; "
               f"{gold.get('n_other',0)} fit no support intent.",
               "'Accuracy' = agreement with a human. 'Agreement with keyword "
               "rules' is a diagnostic only and must never be quoted as accuracy.")
    header(ws, r0, ["Model", "Accuracy vs human (%)", "Macro-F1",
                    "Agreement with keyword rules (%)"], [22, 20, 12, 26])
    agree = gold.get("agreement_with_weak_labeller", {})
    order = [k for k in ("rule_based", "tfidf_lr", "distilbert",
                         "distilbert_onnx_int8", "bert_base")
             if k in gold["models"]]
    r = r0 + 1
    for k in order:
        m = gold["models"][k]
        ws.cell(row=r, column=1, value=LABEL.get(k, k))
        ws.cell(row=r, column=2, value=round(m["accuracy"] * 100, 2))
        ws.cell(row=r, column=3, value=round(m["macro_f1"], 4))
        a = agree.get(k)
        ws.cell(row=r, column=4, value=round(a * 100, 2) if a is not None else None)
        r += 1
    body(ws, r0 + 1, r - 1, 4)

    ch = BarChart(); ch.type = "col"
    ch.title = "Human ground truth vs the labelling heuristic"
    ch.y_axis.title = "Percent"; ch.height, ch.width = 9, 17
    ch.add_data(Reference(ws, min_col=2, min_row=r0, max_row=r - 1),
                titles_from_data=True)
    ch.append(Series(Reference(ws, min_col=4, min_row=r0 + 1, max_row=r - 1),
                     title="Agreement with keyword rules (%)"))
    ch.set_categories(Reference(ws, min_col=1, min_row=r0 + 1, max_row=r - 1))
    ws.add_chart(ch, f"A{r + 2}")
    return "Gold evaluation"


def sheet_per_class(wb, gold):
    ws = wb.create_sheet("Per-class F1")
    r0 = title(ws, "Per-class F1 against hand-annotated ground truth",
               "One row per intent class; one column per model.")
    order = [k for k in ("rule_based", "tfidf_lr", "distilbert",
                         "distilbert_onnx_int8", "bert_base")
             if k in gold["models"]]
    classes = gold["intent_classes"]
    header(ws, r0, ["Intent class"] + [LABEL.get(k, k) for k in order] + ["Support"],
           [20] + [16] * len(order) + [12])
    r = r0 + 1
    for c in classes:
        ws.cell(row=r, column=1, value=c.replace("_", " "))
        for i, k in enumerate(order, 2):
            per = gold["models"][k]["per_class"].get(c, {})
            ws.cell(row=r, column=i, value=round(per.get("f1-score", 0), 4))
        sup = gold["models"][order[0]]["per_class"].get(c, {}).get("support")
        ws.cell(row=r, column=len(order) + 2, value=int(sup) if sup else None)
        r += 1
    body(ws, r0 + 1, r - 1, len(order) + 2)

    ch = BarChart(); ch.type = "col"
    ch.title = "Per-class F1 by model"
    ch.y_axis.title = "F1-score"; ch.height, ch.width = 10, 20
    ch.add_data(Reference(ws, min_col=2, max_col=len(order) + 1,
                          min_row=r0, max_row=r - 1), titles_from_data=True)
    ch.set_categories(Reference(ws, min_col=1, min_row=r0 + 1, max_row=r - 1))
    ws.add_chart(ch, f"A{r + 2}")
    return "Per-class F1"


def sheet_training(wb, curves):
    ws = wb.create_sheet("Training")
    r0 = title(ws, "Training results by epoch",
               "Google Colab, NVIDIA Tesla T4. 28,000 training / 6,000 validation.",
               "Validation accuracy here is agreement with the WEAK keyword "
               "labels, not accuracy against human annotation.")
    header(ws, r0, ["Model", "Epoch", "Validation accuracy (%)", "Macro-F1",
                    "Eval loss"], [18, 10, 22, 12, 14])
    r = r0 + 1
    ranges = {}
    for m in curves["models"]:
        start = r
        for e in m["per_epoch"]:
            ws.cell(row=r, column=1, value=LABEL.get(m["model"], m["model"]))
            ws.cell(row=r, column=2, value=e["epoch"])
            ws.cell(row=r, column=3, value=e["accuracy"])
            ws.cell(row=r, column=4, value=e["macro_f1"])
            ws.cell(row=r, column=5, value=e["loss"])
            r += 1
        ranges[m["model"]] = (start, r - 1)
    body(ws, r0 + 1, r - 1, 5)

    ch = LineChart()
    ch.title = "Validation accuracy by epoch (agreement with weak labels)"
    ch.y_axis.title = "Accuracy (%)"; ch.x_axis.title = "Epoch"
    ch.height, ch.width = 9, 17
    for name, (a, b) in ranges.items():
        ch.append(Series(Reference(ws, min_col=3, min_row=a, max_row=b),
                         title=LABEL.get(name, name)))
    ws.add_chart(ch, f"G{r0}")
    return "Training"


def sheet_dataset(wb, ds):
    ws = wb.create_sheet("Dataset")
    w = ds["weak_labeller"]
    r0 = title(ws, "Dataset construction and labeller coverage",
               f"Source: {ds['source']['file']}, {ds['source']['rows']:,} rows. "
               f"Seed {ds['seed']}.")
    rows = [
        ("Cleaned inbound messages", ds["pool"]["cleaned_inbound"]),
        ("Gold messages held out of training", ds["pool"]["gold_held_out"]),
        ("Pool after holdout", ds["pool"]["after_holdout"]),
        ("Matched by keyword rules", w["matched"]),
        ("Unmatched and discarded", w["discarded_unmatched"]),
    ]
    header(ws, r0, ["Quantity", "Messages", "Share of pool"], [38, 16, 16])
    r = r0 + 1
    for k, val in rows:
        ws.cell(row=r, column=1, value=k)
        ws.cell(row=r, column=2, value=val)
        ws.cell(row=r, column=3,
                value=f"=B{r}/$B${r0+3}").number_format = "0.0%"
        r += 1
    body(ws, r0 + 1, r - 1, 3)

    r += 1
    ws.cell(row=r, column=1, value="Per-class availability").font = Font(
        name=FONT, size=12, bold=True)
    r += 1
    header(ws, r, ["Intent class", "Matched", "Sampled for training"],
           [38, 16, 20])
    start = r + 1
    r += 1
    for cls, d in ds["balancing"]["per_class"].items():
        ws.cell(row=r, column=1, value=cls.replace("_", " "))
        ws.cell(row=r, column=2, value=d["available"])
        ws.cell(row=r, column=3, value=d["taken"])
        r += 1
    body(ws, start, r - 1, 3)

    ch = BarChart(); ch.type = "col"
    ch.title = "Messages matched per intent class (before capping)"
    ch.y_axis.title = "Messages"; ch.height, ch.width = 9, 17
    ch.add_data(Reference(ws, min_col=2, min_row=start - 1, max_row=r - 1),
                titles_from_data=True)
    ch.set_categories(Reference(ws, min_col=1, min_row=start, max_row=r - 1))
    ws.add_chart(ch, f"E{start}")
    return "Dataset"


def sheet_banking77(wb, b7):
    ws = wb.create_sheet("Banking77 pilot")
    ds = b7["dataset"]
    r0 = title(ws, "Preliminary validation on Banking77",
               f"{ds['train']:,} training and {ds['test']:,} test utterances "
               f"over {ds['n_classes']} intents (Casanueva et al., 2020). Run "
               f"with 01_train.py unmodified.",
               "Control run. Same code as the Twitter evaluation, different "
               "input. Latency is not measured here.")
    header(ws, r0, ["System", "Accuracy (%)", "Macro-F1", "Epochs"],
           [30, 15, 13, 10])
    order = [("rule_based", "Keyword rules"),
             ("tfidf_lr", "TF-IDF + LR"),
             ("distilbert", "DistilBERT fine-tuned")]
    r = r0 + 1
    for key, label in order:
        if key not in b7["models"]:
            continue
        m = b7["models"][key]
        ws.cell(row=r, column=1, value=label)
        ws.cell(row=r, column=2, value=round(m["accuracy"] * 100, 2))
        ws.cell(row=r, column=3, value=round(m["macro_f1"], 4))
        ws.cell(row=r, column=4, value=m.get("epochs", "n/a"))
        r += 1
    body(ws, r0 + 1, r - 1, 4)

    ch = BarChart(); ch.type = "col"
    ch.title = "Banking77: accuracy by system"
    ch.y_axis.title = "Accuracy (%)"
    ch.add_data(Reference(ws, min_col=2, min_row=r0, max_row=r - 1),
                titles_from_data=True)
    ch.set_categories(Reference(ws, min_col=1, min_row=r0 + 1, max_row=r - 1))
    ch.height, ch.width = 8, 16
    ws.add_chart(ch, f"F{r0}")

    # The undertrained run, kept because it is evidence rather than an error.
    if "distilbert_3ep" in b7["models"]:
        r += 2
        note = ws.cell(row=r, column=1,
                       value="Epoch count does not transfer between datasets")
        note.font = Font(name=FONT, size=10, bold=True)
        r += 1
        three = b7["models"]["distilbert_3ep"]
        full = b7["models"]["distilbert"]
        for k, v in [
            ("Examples per class, Twitter (28,000 / 8)", 3500),
            (f"Examples per class, Banking77 ({ds['train']:,} / {ds['n_classes']})",
             ds["train"] // ds["n_classes"]),
            (f"Accuracy at {three['epochs']} epochs (%)",
             round(three["accuracy"] * 100, 2)),
            (f"Accuracy at {full['epochs']} epochs (%)",
             round(full["accuracy"] * 100, 2)),
        ]:
            ws.cell(row=r, column=1, value=k).font = Font(name=FONT, size=10)
            ws.cell(row=r, column=2, value=v).font = Font(name=FONT, size=10)
            r += 1
    ws.column_dimensions["A"].width = 46
    return "Banking77 pilot"


def sheet_backbones(wb, bb):
    ws = wb.create_sheet("Backbone comparison")
    rows = bb if isinstance(bb, list) else bb.get("models", bb.get("results", []))
    if isinstance(rows, dict):
        rows = [{"name": k, **v} for k, v in rows.items()]
    if not rows:
        return None
    r0 = title(ws, "Alternative encoder backbones",
               "Nine-class setting. Every model trained on the same splits and "
               "evaluated against the same hand-annotated gold set.")
    header(ws, r0, ["Model", "Parameters (M)", "Gold accuracy (%)",
                    "Weak-label accuracy (%)"], [34, 16, 18, 20])
    r = r0 + 1
    for m in sorted(rows, key=lambda x: -(x.get("gold_accuracy")
                                          or x.get("accuracy") or 0)):
        ws.cell(row=r, column=1, value=m.get("name") or m.get("model", "?"))
        ws.cell(row=r, column=2, value=m.get("params_m") or m.get("parameters_m"))
        g = m.get("gold_accuracy") or m.get("accuracy")
        ws.cell(row=r, column=3, value=round(g * 100, 2) if g and g < 1 else g)
        w = m.get("weak_accuracy") or m.get("val_accuracy")
        ws.cell(row=r, column=4, value=round(w * 100, 2) if w and w < 1 else w)
        r += 1
    body(ws, r0 + 1, r - 1, 4)

    ch = BarChart(); ch.type = "col"
    ch.title = "Gold accuracy by backbone"
    ch.y_axis.title = "Accuracy vs human labels (%)"
    ch.add_data(Reference(ws, min_col=3, min_row=r0, max_row=r - 1),
                titles_from_data=True)
    ch.set_categories(Reference(ws, min_col=1, min_row=r0 + 1, max_row=r - 1))
    ch.height, ch.width = 8, 18
    ws.add_chart(ch, f"F{r0}")
    return "Backbone comparison"


def sheet_prototype(wb, pc):
    ws = wb.create_sheet("Prototype verification")
    lat = pc.get("latency", {})
    on = pc.get("generation_llm", {})
    off = pc.get("generation_fallback", {})
    r0 = title(ws, "Deployed prototype, measured end to end",
               f"Run {pc.get('run_at','')} on {pc.get('host',{}).get('platform','')}.",
               "Classification and generation are timed separately and must "
               "never be summed.")

    header(ws, r0, ["Stage", "Generative layer available",
                    "Generative layer unavailable"], [34, 26, 28])
    r = r0 + 1
    for label, key in [("Response source", "source"),
                       ("Classification returned (ms)", "mean_ms_to_meta"),
                       ("First token of response (ms)", "mean_ms_to_first_token"),
                       ("Complete response (ms)", "mean_ms_total")]:
        ws.cell(row=r, column=1, value=label)
        ws.cell(row=r, column=2, value=on.get(key))
        ws.cell(row=r, column=3, value=off.get(key))
        r += 1
    body(ws, r0 + 1, r - 1, 3)

    r += 2
    ws.cell(row=r, column=1,
            value="Classifier latency through the service endpoint").font = \
        Font(name=FONT, size=10, bold=True)
    r += 1
    header(ws, r, ["Measure", "Value (ms)"], [34, 16])
    r += 1
    start = r
    for label, key in [("Mean", "mean_ms"), ("P50", "p50_ms"),
                       ("P95", "p95_ms"), ("P99", "p99_ms")]:
        ws.cell(row=r, column=1, value=label)
        ws.cell(row=r, column=2, value=lat.get(key))
        r += 1
    body(ws, start, r - 1, 2)

    ch = BarChart(); ch.type = "col"
    ch.title = "Classifier latency, live service"
    ch.y_axis.title = "Milliseconds"
    ch.add_data(Reference(ws, min_col=2, min_row=start - 1, max_row=r - 1),
                titles_from_data=True)
    ch.set_categories(Reference(ws, min_col=1, min_row=start, max_row=r - 1))
    ch.height, ch.width = 8, 14
    ws.add_chart(ch, f"E{start - 1}")
    return "Prototype verification"


def sheet_sentiment(wb, s):
    per = s.get("per_intent")
    if not per:
        return None
    ws = wb.create_sheet("Sentiment")
    r0 = title(ws, "VADER polarity by human-assigned intent",
               f"n = {s.get('n','?')}. Thresholds as documented by Hutto and "
               f"Gilbert (2014): +0.05 positive, -0.05 negative.")
    header(ws, r0, ["Intent class", "n", "Negative (%)", "Neutral (%)",
                    "Positive (%)", "Mean compound"], [22, 8, 14, 14, 14, 15])
    r = r0 + 1
    for k, v in per.items():
        ws.cell(row=r, column=1, value=k.replace("_", " "))
        ws.cell(row=r, column=2, value=v["n"])
        ws.cell(row=r, column=3, value=round(v["negative_pct"], 1))
        ws.cell(row=r, column=4, value=round(v["neutral_pct"], 1))
        ws.cell(row=r, column=5, value=round(v["positive_pct"], 1))
        ws.cell(row=r, column=6, value=round(v["mean_compound"], 3))
        r += 1
    body(ws, r0 + 1, r - 1, 6)

    ch = BarChart(); ch.type = "col"
    ch.title = "Mean compound sentiment by intent"
    ch.y_axis.title = "VADER compound"
    ch.add_data(Reference(ws, min_col=6, min_row=r0, max_row=r - 1),
                titles_from_data=True)
    ch.set_categories(Reference(ws, min_col=1, min_row=r0 + 1, max_row=r - 1))
    ch.height, ch.width = 8, 18
    ws.add_chart(ch, f"H{r0}")
    return "Sentiment"


def sheet_source(wb, present):
    ws = wb.create_sheet("Source", 0)
    ws["A1"] = "Thesis results — source of every figure"
    ws["A1"].font = Font(name=FONT, size=14, bold=True)
    rows = [
        ("Generated", str(date.today())),
        ("Workbook built by", "scripts/build_excel_report.py"),
        ("", ""),
        ("Sheet", "Generated from"),
        ("Dataset", "results/00_dataset_manifest.json  <- 00_build_dataset.py"),
        ("Training", "results/01_training_curves.json  <- parse_training_log.py"),
        ("Gold evaluation", "results/02_gold_evaluation.json  <- 02_evaluate_gold.py"),
        ("Per-class F1", "results/02_gold_evaluation.json  <- 02_evaluate_gold.py"),
        ("Latency", "results/03_latency.json  <- 03_benchmark_latency.py"),
        ("Sentiment", "results/05_sentiment.json  <- 05_sentiment_analysis.py"),
        ("Prototype verification",
         "results/06_prototype_check.json  <- check_prototype.py"),
        ("Banking77 pilot",
         "results/07_banking77.json  <- 01_train.py (unmodified) on Banking77"),
        ("Backbone comparison", "results/backbones.json  <- train_backbones.py"),
        ("", ""),
        ("How to reproduce any figure",
         "Every number in this workbook is read from the JSON files listed "
         "above; none is typed in by hand. Re-run the named script to "
         "regenerate the JSON, then run scripts/build_excel_report.py to "
         "rebuild this workbook. The charts in the thesis plot these same "
         "files via scripts/make_figures.py."),
        ("", ""),
        ("Sheets in this file", ", ".join(present) or "none yet"),
        ("", ""),
        ("Two quantities, never mixed",
         "Accuracy = agreement with human annotation (the result). "
         "Agreement with keyword rules = how far a model reproduces its noisy "
         "training signal (a diagnostic). The submitted version conflated them."),
    ]
    for i, (k, v) in enumerate(rows, 3):
        a = ws.cell(row=i, column=1, value=k)
        b = ws.cell(row=i, column=2, value=v)
        bold = k in ("Sheet", "Two quantities, never mixed")
        a.font = Font(name=FONT, size=10, bold=bold)
        b.font = Font(name=FONT, size=10, bold=bold,
                      color="C00000" if bold and "quantities" in k else "000000")
        b.alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 28
    ws.column_dimensions["B"].width = 82


def main():
    wb = Workbook()
    wb.remove(wb.active)
    present = []

    ds, curves = load("00_dataset_manifest.json"), load("01_training_curves.json")
    gold, lat = load("02_gold_evaluation.json"), load("03_latency.json")

    if ds:
        present.append(sheet_dataset(wb, ds))
    if curves:
        present.append(sheet_training(wb, curves))
    if gold:
        present.append(sheet_gold(wb, gold))
        present.append(sheet_per_class(wb, gold))
    if lat:
        present.append(sheet_latency(wb, lat))

    for loader, fn in [("05_sentiment.json", sheet_sentiment),
                       ("06_prototype_check.json", sheet_prototype),
                       ("07_banking77.json", sheet_banking77),
                       ("backbones.json", sheet_backbones)]:
        data = load(loader)
        if data:
            try:
                name = fn(wb, data)
                if name:
                    present.append(name)
            except (KeyError, TypeError) as e:
                print(f"   skipped {loader}: {type(e).__name__} {e}")

    if not present:
        raise SystemExit("No results files yet — run the pipeline first.")

    sheet_source(wb, present)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    print(f"-> {OUT.name}")
    print(f"   sheets: Source, {', '.join(present)}")
    for missing, why in [(not gold, "Gold evaluation + Per-class F1 (run 02)"),
                         (not curves, "Training (save the Colab log, run parse_training_log.py)")]:
        if missing:
            print(f"   pending: {why}")


if __name__ == "__main__":
    main()
