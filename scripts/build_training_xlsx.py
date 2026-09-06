#!/usr/bin/env python3
"""Build an Excel workbook of the training results, with native editable charts.

Reads results/01_training_curves.json (written by parse_training_log.py) so the
numbers trace back to the Colab log rather than being typed in by hand.

Usage:  python3 build_training_xlsx.py
"""
import json
from datetime import date
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

ROOT = Path(__file__).parent.parent
SRC = ROOT / "results" / "01_training_curves.json"
OUT = ROOT / "results" / "Training_Results.xlsx"

FONT = "Arial"
HEAD_FILL = PatternFill("solid", fgColor="1F3864")
LABEL = {"distilbert": "DistilBERT", "bert_base": "BERT-base",
         "tfidf_lr": "TF-IDF + LR"}
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def header(ws, row, cols):
    for i, c in enumerate(cols, 1):
        cell = ws.cell(row=row, column=i, value=c)
        cell.font = Font(name=FONT, size=10, bold=True, color="FFFFFF")
        cell.fill = HEAD_FILL
        cell.alignment = Alignment(horizontal="center", vertical="center",
                                   wrap_text=True)
    ws.row_dimensions[row].height = 30


def style_block(ws, r0, r1, c1):
    for r in range(r0, r1 + 1):
        for c in range(1, c1 + 1):
            cell = ws.cell(row=r, column=c)
            cell.font = Font(name=FONT, size=10)
            cell.border = BORDER
            cell.alignment = Alignment(horizontal="center")


def main():
    if not SRC.exists():
        raise SystemExit(f"No {SRC.name} — run parse_training_log.py first.")
    data = json.loads(SRC.read_text())
    # parse_training_log.py writes a list of row dicts; key them by model name.
    models = {m["model"]: m for m in data["models"]}

    wb = Workbook()

    # ---------------------------------------------------------- per-epoch
    ws = wb.active
    ws.title = "Per-epoch results"
    ws["A1"] = "Training results by epoch"
    ws["A1"].font = Font(name=FONT, size=14, bold=True)
    ws["A2"] = ("Customer Support on Twitter, 28,000 training / 6,000 validation "
                "examples, 8 intent classes. Trained on Google Colab, NVIDIA Tesla T4.")
    ws["A2"].font = Font(name=FONT, size=10, italic=True)
    ws["A3"] = ("NOTE: validation accuracy below is agreement with the WEAK "
                "(keyword-rule) labels, not accuracy against human annotation.")
    ws["A3"].font = Font(name=FONT, size=10, bold=True, color="C00000")

    header(ws, 5, ["Model", "Epoch", "Validation accuracy (%)", "Macro-F1",
                   "Evaluation loss"])
    row = 6
    ranges = {}
    for name, m in models.items():
        start = row
        for e in m["per_epoch"]:
            ws.cell(row=row, column=1, value=LABEL.get(name, name))
            ws.cell(row=row, column=2, value=e["epoch"])
            ws.cell(row=row, column=3, value=e["accuracy"])
            ws.cell(row=row, column=4, value=e["macro_f1"])
            ws.cell(row=row, column=5, value=e["loss"])
            row += 1
        ranges[name] = (start, row - 1)
    style_block(ws, 6, row - 1, 5)
    for col, w in zip("ABCDE", (18, 10, 22, 12, 16)):
        ws.column_dimensions[col].width = w

    chart = LineChart()
    chart.title = "Validation accuracy by epoch (agreement with weak labels)"
    chart.y_axis.title = "Accuracy (%)"
    chart.x_axis.title = "Epoch"
    chart.height, chart.width = 9, 17
    for name, (r0, r1) in ranges.items():
        ref = Reference(ws, min_col=3, min_row=r0, max_row=r1)
        chart.append(__import__("openpyxl").chart.Series(ref, title=LABEL.get(name, name)))
    ws.add_chart(chart, f"G5")

    # ------------------------------------------------------------ summary
    ws2 = wb.create_sheet("Summary")
    ws2["A1"] = "Final model comparison"
    ws2["A1"].font = Font(name=FONT, size=14, bold=True)
    header(ws2, 3, ["Model", "Epochs", "Validation accuracy (%)", "Macro-F1",
                    "Training time (s)", "Samples / second"])
    r = 4
    for name, m in models.items():
        ws2.cell(row=r, column=1, value=LABEL.get(name, name))
        ws2.cell(row=r, column=2, value=m["epochs"])
        ws2.cell(row=r, column=3, value=m["final_val_accuracy"])
        ws2.cell(row=r, column=4, value=m["final_val_macro_f1"])
        ws2.cell(row=r, column=5, value=m["train_seconds"])
        ws2.cell(row=r, column=6, value=m["train_samples_per_second"])
        r += 1
    last = r - 1
    # Relative training cost as a formula, so it recalculates if rows change.
    ws2.cell(row=3, column=7, value="Training time vs fastest").font = Font(
        name=FONT, size=10, bold=True, color="FFFFFF")
    ws2.cell(row=3, column=7).fill = HEAD_FILL
    ws2.cell(row=3, column=7).alignment = Alignment(horizontal="center",
                                                    wrap_text=True)
    for rr in range(4, last + 1):
        ws2.cell(row=rr, column=7,
                 value=f"=E{rr}/MIN($E$4:$E${last})").number_format = "0.0\"x\""
    style_block(ws2, 4, last, 7)
    for col, w in zip("ABCDEFG", (18, 9, 22, 12, 18, 17, 20)):
        ws2.column_dimensions[col].width = w

    bar = BarChart()
    bar.type = "col"
    bar.title = "Training time (seconds, Tesla T4)"
    bar.y_axis.title = "Seconds"
    bar.height, bar.width = 8, 13
    bar.add_data(Reference(ws2, min_col=5, min_row=3, max_row=last), titles_from_data=True)
    bar.set_categories(Reference(ws2, min_col=1, min_row=4, max_row=last))
    ws2.add_chart(bar, "A" + str(last + 3))

    # ------------------------------------------------------------- source
    ws3 = wb.create_sheet("Source")
    notes = [
        ("Field", "Value"),
        ("Generated", str(date.today())),
        ("Data source", "results/01_training_curves.json"),
        ("Produced by", "parse_training_log.py, from the raw Colab training log"),
        ("Training hardware", "Google Colab, NVIDIA Tesla T4, CUDA 13.0"),
        ("Dataset", "Customer Support on Twitter (Kaggle)"),
        ("Training / validation", "28,000 / 6,000, balanced across 8 classes"),
        ("Random seed", "42"),
        ("", ""),
        ("IMPORTANT", data["note"]),
    ]
    for i, (k, v) in enumerate(notes, 1):
        a = ws3.cell(row=i, column=1, value=k)
        b = ws3.cell(row=i, column=2, value=v)
        a.font = Font(name=FONT, size=10, bold=(i == 1 or k == "IMPORTANT"))
        b.font = Font(name=FONT, size=10,
                      bold=(k == "IMPORTANT"),
                      color="C00000" if k == "IMPORTANT" else "000000")
        b.alignment = Alignment(wrap_text=True, vertical="top")
    ws3.column_dimensions["A"].width = 24
    ws3.column_dimensions["B"].width = 78

    OUT.parent.mkdir(parents=True, exist_ok=True)
    wb.save(OUT)
    print(f"-> {OUT}")
    for name, m in models.items():
        print(f"   {LABEL.get(name, name):<14} {m['final_val_accuracy']:>6.2f}%  "
              f"{m['train_seconds']:>6.0f}s")


if __name__ == "__main__":
    main()
