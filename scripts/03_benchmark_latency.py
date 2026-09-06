#!/usr/bin/env python3
"""Step 3: the latency benchmark. Run it on the deployment machine, not in a VM.

Every figure it writes is tagged with the model and the device that produced it,
since a latency number without a machine attached to it means nothing.

Classifier latency and end-to-end latency including the generative call are
measured and reported separately. They differ by two orders of magnitude and
summing them would describe neither.

Usage:
  python3 03_benchmark_latency.py
  python3 03_benchmark_latency.py --n 1000 --warmup 100
"""
import argparse, json, platform, statistics, subprocess, time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
MODELS = ROOT / "models"
GOLD = ROOT / "data" / "gold"
RESULTS = ROOT / "results"


def device_info():
    info = {"platform": platform.platform(), "machine": platform.machine(),
            "processor": platform.processor(), "python": platform.python_version()}
    if platform.system() == "Darwin":
        try:
            info["cpu"] = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
            info["cores"] = subprocess.check_output(
                ["sysctl", "-n", "hw.ncpu"], text=True).strip()
            mem = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True))
            info["memory_gb"] = round(mem / 1e9)
        except Exception:
            pass
    try:
        import torch
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return info


def stats(times):
    a = np.array(times)
    return {"mean_ms": round(float(a.mean()), 2), "std_ms": round(float(a.std()), 2),
            "p50_ms": round(float(np.percentile(a, 50)), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2),
            "p99_ms": round(float(np.percentile(a, 99)), 2),
            "min_ms": round(float(a.min()), 2), "max_ms": round(float(a.max()), 2),
            "n": len(times)}


def bench_onnx(path, texts, n, warmup):
    """Benchmark whichever ONNX layout 01b produced (optimum, or bare model.onnx)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    try:
        from optimum.onnxruntime import ORTModelForSequenceClassification
        m = ORTModelForSequenceClassification.from_pretrained(path)
        run = lambda t: m(**tok(t, return_tensors="pt", truncation=True,
                                max_length=128))
    except Exception:
        import onnxruntime as ort
        from pathlib import Path as _P
        onnx_file = next(iter(sorted(_P(path).glob("*.onnx"))), None)
        if onnx_file is None:
            raise FileNotFoundError(f"no .onnx file in {path}")
        sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
        names = {i.name for i in sess.get_inputs()}

        def run(t):
            enc = tok(t, return_tensors="np", truncation=True, max_length=128)
            sess.run(None, {k: v.astype("int64") for k, v in enc.items()
                            if k in names})
    return _loop(run, texts, n, warmup)


def bench_torch(path, texts, n, warmup):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    m = AutoModelForSequenceClassification.from_pretrained(path).eval()

    def run(t):
        with torch.no_grad():
            m(**tok(t, return_tensors="pt", truncation=True, max_length=128))
    return _loop(run, texts, n, warmup)


def _loop(run, texts, n, warmup):
    """Single-request latency. Warm up first so the first-call graph build and
    lazy allocations do not land in the measured distribution."""
    for i in range(warmup):
        run(texts[i % len(texts)])
    times = []
    for i in range(n):
        t = texts[i % len(texts)]
        s = time.perf_counter()
        run(t)
        times.append((time.perf_counter() - s) * 1000)
    return stats(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--threshold-ms", type=float, default=100.0,
                    help="latency target; see the note written into the results")
    args = ap.parse_args()

    pool = pd.read_csv(GOLD / "gold_pool.csv", dtype=str)
    texts = pool.clean_text.fillna("").tolist()

    dev = device_info()
    print("Device:", dev.get("cpu", dev["platform"]))
    if dev.get("cuda_available"):
        print("  WARNING: a GPU is visible. The thesis claims CPU-only deployment —")
        print("  run this on the Mac, or the numbers will not match the claim.")
    print(f"  {args.warmup} warm-up + {args.n} measured requests\n")

    targets = [("distilbert_fp32", MODELS / "distilbert", bench_torch),
               ("distilbert_onnx_int8", MODELS / "distilbert_onnx_int8", bench_onnx),
               ("bert_base_fp32", MODELS / "bert_base", bench_torch)]
    out = {}
    for name, path, fn in targets:
        if not path.exists():
            print(f"{name:<26} not found, skipping")
            continue
        print(f"{name} ...", flush=True)
        try:
            out[name] = fn(str(path), texts, args.n, args.warmup)
            r = out[name]
            print(f"  mean {r['mean_ms']:>7.2f}  p50 {r['p50_ms']:>7.2f}  "
                  f"p95 {r['p95_ms']:>7.2f}  p99 {r['p99_ms']:>7.2f} ms")
        except Exception as e:
            print(f"  failed: {e}")

    payload = {
        "step": "03_benchmark_latency",
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "device": dev,
        "protocol": {"warmup_requests": args.warmup, "measured_requests": args.n,
                     "batch_size": 1, "max_length": 128},
        "classifier_latency": out,
        "threshold_ms": args.threshold_ms,
        "note": (
            "Classifier latency only. End-to-end response time in the prototype "
            "is dominated by the optional local language model and is reported "
            "separately. Any latency target compared against these figures should "
            "come with a source for where the target itself came from."),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "03_latency.json").write_text(json.dumps(payload, indent=2))
    print(f"\n-> {RESULTS/'03_latency.json'}")
    if out:
        best = min(out.items(), key=lambda kv: kv[1]["p95_ms"])
        print(f"Lowest P95: {best[0]} at {best[1]['p95_ms']} ms")


if __name__ == "__main__":
    main()
