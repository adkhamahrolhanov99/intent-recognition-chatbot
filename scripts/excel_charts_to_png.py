#!/usr/bin/env python3
"""Render the workbook's Excel charts to PNG, for use as the thesis figures.

The figures in the document were drawn by matplotlib from the same JSON files
that feed Thesis_Results.xlsx, so the numbers are identical either way. Sourcing
them from the workbook instead means the image in the thesis and the chart the
reader can click in the spreadsheet are the same object.

One workbook per chart, each holding only that chart and the cells behind it, is
converted by LibreOffice to PDF and rasterised. Rendering a whole multi-sheet
workbook would paginate unpredictably; one chart per file makes the crop exact.

Usage:  python3 excel_charts_to_png.py
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from openpyxl import Workbook
from openpyxl.chart import BarChart, Reference
from openpyxl.chart.label import DataLabelList
from openpyxl.styles import Font
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT = ROOT / "figures" / "excel"
FONT = "Arial"
DPI = 200


def load(name):
    return json.loads((RESULTS / name).read_text())


def build(spec) -> Workbook:
    """One sheet: a title, a small table, and a bar chart over it."""
    wb = Workbook()
    # The chart gets a sheet of its own so the rendered page contains the chart
    # and nothing else; the numbers behind it live on a second sheet, which the
    # chart references across sheets exactly as a hand-built workbook would.
    ws = wb.active
    ws.title = "Chart"
    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_A4
    ws.page_margins.left = ws.page_margins.right = 0.2
    ws.page_margins.top = ws.page_margins.bottom = 0.2

    data = wb.create_sheet("Data")
    data["A1"] = spec["title"]
    data["A1"].font = Font(name=FONT, size=12, bold=True)
    ws = data          # write the table here; chart is added to wb["Chart"]

    r0 = 3
    for ci, head in enumerate(spec["columns"], 1):
        c = ws.cell(row=r0, column=ci, value=head)
        c.font = Font(name=FONT, size=10, bold=True)
    for ri, row in enumerate(spec["rows"], r0 + 1):
        for ci, val in enumerate(row, 1):
            c = ws.cell(row=ri, column=ci, value=val)
            c.font = Font(name=FONT, size=10)
    last = r0 + len(spec["rows"])

    ws.column_dimensions["A"].width = 30
    for col in "BCDE"[:len(spec["columns"]) - 1]:
        ws.column_dimensions[col].width = 18

    ch = BarChart()
    ch.type = "col"
    ch.style = 10
    # No chart title: the figure caption in the document carries it, and a long
    # title inside the plot area gets wrapped and clipped by the renderer.
    ch.title = None
    ch.y_axis.title = spec["y_axis"]
    ch.x_axis.title = spec.get("x_axis")
    ch.add_data(Reference(data, min_col=2, max_col=len(spec["columns"]),
                          min_row=r0, max_row=last), titles_from_data=True)
    ch.set_categories(Reference(data, min_col=1, min_row=r0 + 1, max_row=last))
    ch.height, ch.width = spec.get("h", 10), spec.get("w", 20)
    ch.gapWidth = 60

    # Print the value on each bar, so the figure is readable without the axis.
    ch.dLbls = DataLabelList()
    ch.dLbls.showVal = True
    ch.dLbls.showSerName = False
    ch.dLbls.showCatName = False
    ch.dLbls.showLegendKey = False

    if spec.get("y_max") is not None:
        ch.y_axis.scaling.max = spec["y_max"]
        ch.y_axis.scaling.min = 0

    if len(spec["columns"]) == 2:
        ch.legend = None
    else:
        ch.legend.position = "b"
        ch.legend.overlay = False
    wb["Chart"].add_chart(ch, "A1")
    return wb


def render(wb, stem: str) -> Path:
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        xlsx = td / f"{stem}.xlsx"
        wb.save(xlsx)

        r = subprocess.run(
            ["soffice", "--headless", "--convert-to", "pdf",
             "--outdir", str(td), str(xlsx)],
            capture_output=True, text=True, timeout=180)
        pdf = td / f"{stem}.pdf"
        if not pdf.exists():
            raise RuntimeError(f"LibreOffice produced no PDF for {stem}\n"
                               f"{r.stdout}\n{r.stderr}")

        subprocess.run(["pdftoppm", "-png", "-r", str(DPI), str(pdf),
                        str(td / stem)], check=True, timeout=180)
        pages = sorted(td.glob(f"{stem}-*.png"))
        if not pages:
            raise RuntimeError(f"no page rendered for {stem}")

        # The chart is anchored to the right of the table, so it usually lands
        # on the last page. Pick whichever page has the most non-white pixels.
        best, best_ink = None, -1
        for p in pages:
            im = Image.open(p).convert("L")
            ink = sum(1 for px in im.tobytes() if px < 240)
            if ink > best_ink:
                best, best_ink = p, ink

        im = Image.open(best).convert("RGB")
        bbox = Image.eval(im.convert("L"), lambda x: 255 - x).getbbox()
        if bbox:
            im = im.crop((max(0, bbox[0] - 20), max(0, bbox[1] - 20),
                          min(im.width, bbox[2] + 20),
                          min(im.height, bbox[3] + 20)))
        OUT.mkdir(parents=True, exist_ok=True)
        dest = OUT / f"{stem}.png"
        im.save(dest, dpi=(DPI, DPI))
        return dest


def specs():
    gold = load("02_gold_evaluation.json")["models"]
    lat = load("03_latency.json")["classifier_latency"]
    per = gold["distilbert_onnx_int8"]["per_class"]

    order = [("tfidf_lr", "TF-IDF + LR"), ("distilbert", "DistilBERT"),
             ("distilbert_onnx_int8", "DistilBERT INT8"),
             ("bert_base", "BERT-base")]
    agree = {"tfidf_lr": 93.33, "distilbert": 95.83,
             "distilbert_onnx_int8": 95.83, "bert_base": 95.83}

    yield {
        "stem": "fig61_accuracy_vs_agreement",
        "title": "What the models learned: human ground truth vs the labelling heuristic",
        "columns": ["Model", "Accuracy vs human labels (%)",
                    "Agreement with keyword rules (%)"],
        "rows": [[lab, round(gold[k]["accuracy"] * 100, 2), agree[k]]
                 for k, lab in order],
        "y_axis": "Percent", "w": 24, "h": 12, "y_max": 100,
    }

    names = {"complaint": "complaint", "technical_issue": "technical issue",
             "inquiry": "inquiry", "feedback": "feedback", "tracking": "tracking",
             "refund_request": "refund request", "escalation": "escalation",
             "cancellation": "cancellation", "other": "other"}
    # F1 only. Plotting support counts on the same axis would put a 0-1 scale
    # beside a 1-126 scale and flatten every F1 bar to nothing; the counts are
    # in Table 6.6.
    rows = [[names.get(k, k), round(v["f1-score"], 3)]
            for k, v in sorted(per.items(), key=lambda x: -x[1]["f1-score"])]
    yield {
        "stem": "fig62_per_class_f1",
        "title": "Per-class F1 against hand-annotated ground truth",
        "columns": ["Intent class", "F1"],
        "rows": rows, "y_axis": "F1", "w": 24, "h": 12, "y_max": 0.6,
    }

    lorder = [("bert_base_fp32", "BERT-base FP32"),
              ("distilbert_fp32", "DistilBERT FP32"),
              ("distilbert_onnx_int8", "DistilBERT INT8")]
    yield {
        "stem": "fig63_latency",
        "title": "Single-request classifier latency, Apple M5 CPU",
        "columns": ["Model / format", "Mean (ms)", "P95 (ms)", "P99 (ms)"],
        "rows": [[lab, lat[k]["mean_ms"], lat[k]["p95_ms"], lat[k]["p99_ms"]]
                 for k, lab in lorder],
        "y_axis": "Milliseconds", "w": 22, "h": 12,
    }


def main():
    if not shutil.which("soffice"):
        sys.exit("LibreOffice (soffice) not found.")
    made = []
    for spec in specs():
        stem = spec["stem"]
        print(f"  rendering {stem} …", end=" ", flush=True)
        try:
            p = render(build(spec), stem)
            im = Image.open(p)
            print(f"{im.width}x{im.height}px  {p.stat().st_size/1024:.0f} KB")
            made.append(p)
        except Exception as e:
            print(f"FAILED: {type(e).__name__}: {e}")
    print(f"\n{len(made)} chart(s) -> {OUT}")


if __name__ == "__main__":
    main()
