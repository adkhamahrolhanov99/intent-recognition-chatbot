#!/usr/bin/env python3
"""Export DistilBERT to ONNX and quantise to INT8. Run this LOCALLY, not in Colab.

Split out of 01_train.py because Colab preinstalls `diffusers`, which pins a
newer huggingface_hub than `optimum` expects; optimum imports diffusers on the
way to the ONNX exporter and the import chain fails. Nothing to do with the
model. Exporting on the machine that will run the benchmark is also more honest
— the artefact you measure is the artefact you built.

Two paths, tried in order:
  1. optimum  — the intended route, gives ORT-native quantisation
  2. torch.onnx + onnxruntime.quantization — fallback with no optimum dependency

Usage:
  python3 01b_export_onnx.py
  python3 01b_export_onnx.py --model ../models/distilbert --force-fallback
"""
import argparse, json, shutil, time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).parent.parent
MODELS = ROOT / "models"
RESULTS = ROOT / "results"


def size_mb(d):
    return round(sum(f.stat().st_size for f in Path(d).glob("**/*.onnx")) / 1e6, 1)


def via_optimum(src, fp32, int8):
    from optimum.onnxruntime import ORTModelForSequenceClassification, ORTQuantizer
    from optimum.onnxruntime.configuration import AutoQuantizationConfig
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(src)
    m = ORTModelForSequenceClassification.from_pretrained(src, export=True)
    m.save_pretrained(fp32); tok.save_pretrained(fp32)

    q = ORTQuantizer.from_pretrained(fp32)
    q.quantize(save_dir=int8,
               quantization_config=AutoQuantizationConfig.avx512_vnni(
                   is_static=False, per_channel=False))
    tok.save_pretrained(int8)
    return "optimum"


def via_torch(src, fp32, int8):
    """Plain torch.onnx export plus onnxruntime dynamic quantisation.

    Dynamic axes on batch and sequence so the exported graph accepts any input
    length — without them the model only runs on sequences the exact length of
    the dummy input used at export time.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from onnxruntime.quantization import quantize_dynamic, QuantType

    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForSequenceClassification.from_pretrained(src).eval()

    fp32.mkdir(parents=True, exist_ok=True)
    int8.mkdir(parents=True, exist_ok=True)
    dummy = tok("where is my order", return_tensors="pt",
                truncation=True, max_length=128)
    export_kwargs = dict(
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                      "attention_mask": {0: "batch", 1: "seq"},
                      "logits": {0: "batch"}},
        opset_version=14, do_constant_folding=True)
    # torch >= 2.9 defaults to the dynamo exporter, whose graph fails ONNX shape
    # inference during quantisation ("Inferred shape and existing shape differ").
    # The TorchScript exporter produces a graph the quantiser accepts.
    try:
        torch.onnx.export(model, (dummy["input_ids"], dummy["attention_mask"]),
                          str(fp32 / "model.onnx"), dynamo=False, **export_kwargs)
    except TypeError:      # older torch has no dynamo argument
        torch.onnx.export(model, (dummy["input_ids"], dummy["attention_mask"]),
                          str(fp32 / "model.onnx"), **export_kwargs)

    quantize_dynamic(str(fp32 / "model.onnx"), str(int8 / "model.onnx"),
                     weight_type=QuantType.QInt8)

    for d in (fp32, int8):
        tok.save_pretrained(d)
        shutil.copy(Path(src) / "config.json", d / "config.json")
    return "torch.onnx"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(MODELS / "distilbert"))
    ap.add_argument("--force-fallback", action="store_true")
    args = ap.parse_args()

    src = Path(args.model)
    if not src.exists():
        raise SystemExit(f"No model at {src}\nUnzip trained_models.zip into "
                         f"{ROOT.name}/ first.")

    fp32 = MODELS / "distilbert_onnx_fp32"
    int8 = MODELS / "distilbert_onnx_int8"
    t0 = time.time()

    route = None
    if not args.force_fallback:
        try:
            route = via_optimum(src, fp32, int8)
        except Exception as e:
            print(f"optimum route unavailable ({type(e).__name__}), using fallback")
            print(f"  {str(e)[:160]}")
    if route is None:
        route = via_torch(src, fp32, int8)

    info = {"step": "01b_export_onnx",
            "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "route": route, "source": str(src),
            "fp32_mb": size_mb(fp32), "int8_mb": size_mb(int8),
            "seconds": round(time.time() - t0, 1)}
    print(f"\nexported via {route}")
    print(f"  FP32 {info['fp32_mb']} MB -> INT8 {info['int8_mb']} MB "
          f"({info['fp32_mb']/max(info['int8_mb'],0.1):.1f}x smaller)")

    RESULTS.mkdir(parents=True, exist_ok=True)
    p = RESULTS / "01_training.json"
    d = json.loads(p.read_text()) if p.exists() else {}
    d["onnx"] = info
    p.write_text(json.dumps(d, indent=2))
    print(f"-> {p}")
    print("\nNext: 03_benchmark_latency.py (on the Mac)")


if __name__ == "__main__":
    main()
