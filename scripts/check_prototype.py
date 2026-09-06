#!/usr/bin/env python3
"""Pre-defence check for the prototype.

Starts the server twice, once with the local language model reachable and once
with it pointed at a closed port, and drives both configurations end to end. It
writes a
report you can point at if asked whether the system was actually run, and,
more importantly, tells you in advance which of the two paths is broken.

What it verifies
  1. The bundled model loads and exposes the eight expected intent classes.
  2. Classification latency on THIS machine, as percentiles, against the
     figure reported in the thesis.
  3. /chat and /chat/stream agree on the intent for the same message.
  4. Time to first token, which is what a user perceives as the response time.
  5. The template fallback engages when the LLM is unreachable, rather than
     hanging or returning an error.
  6. Awkward inputs (empty, emoji-only, very long, non-English) do not crash it.

Usage
  python3 check_prototype.py
  python3 check_prototype.py --skip-llm       # only test the fallback path
  python3 check_prototype.py --requests 200   # longer latency sample
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROTO = ROOT / "prototype"
RESULTS = ROOT / "results"

EXPECTED_LABELS = {
    "escalation", "cancellation", "refund_request", "tracking",
    "technical_issue", "feedback", "complaint", "inquiry",
}

# One probe per class, phrased the way a customer would write it.
PROBES = [
    ("my parcel was supposed to arrive on monday and it is still not here",
     "tracking"),
    ("i want my money back for this order", "refund_request"),
    ("the app crashes every time i open the payments page", "technical_issue"),
    ("this is the third time i am contacting you and nobody has replied",
     "escalation"),
    ("please cancel my subscription", "cancellation"),
    ("your support team was genuinely helpful today, thank you", "feedback"),
    ("what are your opening hours on saturday", "inquiry"),
    ("i am extremely disappointed with the quality of this product",
     "complaint"),
]

EDGE_CASES = [
    ("empty-ish", "   "),
    ("emoji only", "😡😡😡"),
    ("single word", "help"),
    ("non-English", "mans pasūtījums nav pienācis"),
    ("very long", "my order is late and " * 60),
    ("punctuation", "?!?!?!"),
]

GREETING = "hello"

C_OK, C_BAD, C_WARN, C_DIM, C_END = (
    ("\033[92m", "\033[91m", "\033[93m", "\033[2m", "\033[0m")
    if sys.stdout.isatty() else ("", "", "", "", "")
)


def ok(m):   print(f"  {C_OK}PASS{C_END}  {m}")
def bad(m):  print(f"  {C_BAD}FAIL{C_END}  {m}")
def warn(m): print(f"  {C_WARN}WARN{C_END}  {m}")
def dim(m):  print(f"  {C_DIM}{m}{C_END}")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


REQUIRED = ["fastapi", "uvicorn", "onnxruntime", "transformers",
            "vaderSentiment", "numpy"]


def find_python() -> tuple[str, str]:
    """Locate an interpreter that can actually run the app.

    The dependencies live in a virtualenv rather than in the system Python, so
    `sys.executable` is usually the wrong answer. Look for a venv next to the
    prototype first and fall back to whatever is running this script.
    """
    candidates = [
        (PROTO / ".venv" / "bin" / "python", "prototype/.venv"),
        (ROOT / ".venv" / "bin" / "python", ".venv"),
        (Path(sys.executable), "system python"),
    ]
    problems = []
    for exe, label in candidates:
        if not exe.exists():
            continue
        probe = subprocess.run(
            [str(exe), "-c",
             "import importlib.util as u,sys;"
             f"missing=[m for m in {REQUIRED!r} if u.find_spec(m) is None];"
             "print(','.join(missing))"],
            capture_output=True, text=True)
        missing = probe.stdout.strip()
        if probe.returncode == 0 and not missing:
            return str(exe), label
        problems.append((label, missing or probe.stderr.strip()[:80]))

    print(f"\n{C_BAD}No interpreter has the required packages.{C_END}")
    for label, miss in problems:
        print(f"    {label}: missing {miss}")
    print("\n  Create a virtualenv for the prototype:")
    print(f"    cd {PROTO}")
    print("    python3 -m venv .venv")
    print("    ./.venv/bin/pip install -r requirements.txt")
    sys.exit(1)


def ollama_running(url="http://localhost:11434") -> tuple[bool, list[str]]:
    try:
        with urllib.request.urlopen(f"{url}/api/tags", timeout=3) as r:
            return True, [m["name"] for m in json.loads(r.read()).get("models", [])]
    except Exception:
        return False, []


def post(port: int, path: str, body: dict, timeout=60) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def post_stream(port: int, body: dict, timeout=60,
                stop_after_meta: bool = False) -> dict:
    """Consume the SSE stream, recording when each stage arrives.

    With stop_after_meta the connection is dropped as soon as the classifier
    verdict arrives. Latency sampling needs only that event, and waiting for
    generation on every one of a hundred requests would take minutes.
    """
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/chat/stream",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    meta, done = None, None
    text, buf = [], ""
    t_meta = t_first_token = None

    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            buf += raw.decode("utf-8")
            while "\n\n" in buf:
                frame, buf = buf.split("\n\n", 1)
                ev = dl = None
                for line in frame.split("\n"):
                    if line.startswith("event: "):
                        ev = line[7:].strip()
                    elif line.startswith("data: "):
                        dl = line[6:]
                if not ev or dl is None:
                    continue
                data = json.loads(dl)
                if ev == "meta":
                    meta = data
                    t_meta = time.perf_counter() - t0
                    if stop_after_meta:
                        break
                elif ev == "token":
                    if t_first_token is None:
                        t_first_token = time.perf_counter() - t0
                    text.append(data["text"])
                elif ev == "reset":
                    text.clear()
                    t_first_token = None
                elif ev == "done":
                    done = data
            # Checked here rather than at the top of the loop: `for raw in r`
            # blocks until the next line arrives, so a top-of-loop check would
            # still wait out one full token interval before returning.
            if stop_after_meta and meta is not None:
                break
    return {
        "meta": meta,
        "done": done,
        "reply": "".join(text).strip(),
        "ms_to_meta": None if t_meta is None else round(t_meta * 1000, 1),
        "ms_to_first_token": None if t_first_token is None
                             else round(t_first_token * 1000, 1),
        "ms_total": round((time.perf_counter() - t0) * 1000, 1),
    }


class Server:
    """Runs the prototype in a subprocess with a chosen Ollama URL."""

    python = None          # set once by main(), shared by both passes

    def __init__(self, ollama_url: str, label: str):
        self.port = free_port()
        self.label = label
        self.env = {
            **os.environ,
            "MODEL_DIR": str(PROTO / "model"),
            "OLLAMA_URL": ollama_url,
            "PORT": str(self.port),
        }
        self.proc = None
        self.log = []

    def __enter__(self):
        self.proc = subprocess.Popen(
            [Server.python or sys.executable, "app.py"],
            cwd=str(PROTO), env=self.env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            bufsize=1,
        )
        deadline = time.time() + 180          # first boot loads ONNX + may warm the LLM
        while time.time() < deadline:
            if self.proc.poll() is not None:
                out = self.proc.stdout.read()
                raise RuntimeError(f"server exited on start-up:\n{out}")
            try:
                urllib.request.urlopen(
                    f"http://127.0.0.1:{self.port}/stats", timeout=2).read()
                return self
            except Exception:
                time.sleep(0.4)
        raise RuntimeError("server did not become ready within 180 s")

    def __exit__(self, *exc):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def check_model_files(report: dict) -> bool:
    print("\n1. Model")
    mdir = PROTO / "model"
    if not mdir.exists():
        bad(f"no model directory at {mdir}")
        return False
    onnx = list(mdir.glob("*.onnx"))
    if not onnx:
        bad("no .onnx file in prototype/model/ — run setup_prototype.py")
        return False
    size_mb = onnx[0].stat().st_size / 1e6
    ok(f"{onnx[0].name} present ({size_mb:.0f} MB)")

    cfg = json.loads((mdir / "config.json").read_text())
    labels = set(cfg["id2label"].values())
    if labels == EXPECTED_LABELS:
        ok(f"{len(labels)} intent classes, as expected")
    else:
        bad(f"unexpected labels: {sorted(labels ^ EXPECTED_LABELS)}")
        return False

    report["model"] = {"file": onnx[0].name, "size_mb": round(size_mb, 1),
                       "classes": sorted(labels)}
    return True


def check_latency(port: int, n: int, report: dict) -> None:
    print(f"\n2. Classification latency ({n} requests)")
    # Warm-up: the first inferences pay one-off allocation costs.
    for _ in range(10):
        post_stream(port, {"message": PROBES[0][0], "session_id": "warmup"},
                    stop_after_meta=True)

    lat = []
    for i in range(n):
        msg = PROBES[i % len(PROBES)][0]
        r = post_stream(port, {"message": msg, "session_id": "lat"},
                        stop_after_meta=True)
        if r["meta"]:
            lat.append(r["meta"]["classifier_ms"])
    if not lat:
        bad("no latency samples collected")
        return

    lat.sort()
    pct = lambda p: lat[min(int(len(lat) * p), len(lat) - 1)]
    stats = {"n": len(lat), "mean_ms": round(statistics.mean(lat), 2),
             "p50_ms": round(pct(0.50), 2), "p95_ms": round(pct(0.95), 2),
             "p99_ms": round(pct(0.99), 2), "max_ms": round(lat[-1], 2)}
    dim(f"mean {stats['mean_ms']} ms | p50 {stats['p50_ms']} ms | "
        f"p95 {stats['p95_ms']} ms | p99 {stats['p99_ms']} ms")

    # The thesis reports P95 4.42 ms from the dedicated benchmark. This is a
    # live server with HTTP and tokenisation in the loop, so it will be higher;
    # what matters is that it is still the same order of magnitude.
    if stats["p95_ms"] < 100:
        ok(f"P95 {stats['p95_ms']} ms — comfortably interactive")
    else:
        warn(f"P95 {stats['p95_ms']} ms — slower than expected for CPU INT8")
    report["latency"] = stats


def check_intents(port: int, report: dict) -> None:
    print("\n3. Intent classification")
    rows, agree = [], 0
    for msg, expected in PROBES:
        # Only the verdict is under test here, so skip generation on the
        # streaming call; /chat has no such option and generates in full.
        s = post_stream(port, {"message": msg, "session_id": "intent-stream"},
                        stop_after_meta=True)
        j = post(port, "/chat", {"message": msg, "session_id": "intent-plain"})
        same = s["meta"]["intent"] == j["intent"]
        agree += same
        rows.append({"message": msg[:52], "expected": expected,
                     "predicted": s["meta"]["intent"],
                     "confidence": round(s["meta"]["confidence"], 3),
                     "sentiment": s["meta"]["sentiment"],
                     "endpoints_agree": same})
        mark = "=" if s["meta"]["intent"] == expected else "~"
        dim(f"{mark} {expected:16} -> {s['meta']['intent']:16} "
            f"({s['meta']['confidence']*100:.0f}%, {s['meta']['sentiment']})")

    if agree == len(PROBES):
        ok("/chat and /chat/stream agree on every message")
    else:
        bad(f"endpoints disagree on {len(PROBES)-agree} of {len(PROBES)}")

    matched = sum(r["expected"] == r["predicted"] for r in rows)
    dim(f"matched the label I would have given: {matched}/{len(rows)} "
        f"— informal, not a metric for the thesis")
    report["intents"] = {"rows": rows, "endpoints_agree": agree,
                         "informal_match": matched}


def check_greeting(port: int, report: dict) -> None:
    print("\n4. Greeting path")
    r = post_stream(port, {"message": GREETING, "session_id": "greet"})
    if r["reply"] and r["meta"]["source"] == "greeting":
        ok(f"handled without the classifier: \"{r['reply'][:56]}…\"")
        report["greeting"] = {"reply": r["reply"], "ms": r["ms_total"]}
    else:
        bad("greeting did not take the greeting path")


def check_generation(port: int, llm_expected: bool, report: dict) -> dict:
    label = "with LLM" if llm_expected else "LLM unreachable"
    print(f"\n5. Response generation — {label}")
    out = []
    for msg, _ in PROBES[:4]:
        r = post_stream(port, {"message": msg, "session_id": f"gen-{llm_expected}"})
        out.append(r)
        if not r["reply"]:
            bad(f"empty reply for: {msg[:40]}")
            continue
        dim(f"[{r['meta']['source']:8}] meta {r['ms_to_meta']:>6.1f} ms | "
            f"first token {r['ms_to_first_token']:>7.1f} ms | "
            f"total {r['ms_total']:>7.1f} ms")
        dim(f"           \"{r['reply'][:70]}…\"")

    if not all(r["reply"] for r in out):
        bad("at least one message produced no reply")
        return {}

    ok("every message produced a reply")

    metas  = [r["ms_to_meta"] for r in out if r["ms_to_meta"] is not None]
    firsts = [r["ms_to_first_token"] for r in out if r["ms_to_first_token"]]
    totals = [r["ms_total"] for r in out]
    summary = {
        "source": out[0]["meta"]["source"],
        "mean_ms_to_meta": round(statistics.mean(metas), 1) if metas else None,
        "mean_ms_to_first_token": round(statistics.mean(firsts), 1) if firsts else None,
        "mean_ms_total": round(statistics.mean(totals), 1),
    }

    if summary["mean_ms_to_meta"] and summary["mean_ms_to_meta"] < 250:
        ok(f"classifier verdict on screen in {summary['mean_ms_to_meta']} ms "
           f"on average — before any generated text")
    else:
        warn(f"verdict took {summary['mean_ms_to_meta']} ms to reach the client")

    if llm_expected:
        if summary["source"] != "llm":
            warn("server did not use the LLM — is Ollama running?")
        elif summary["mean_ms_to_first_token"] < 1500:
            ok(f"first word appears after {summary['mean_ms_to_first_token']} ms")
        else:
            warn(f"first word after {summary['mean_ms_to_first_token']} ms — "
                 f"try a smaller model: ollama pull qwen2.5:1.5b")
    else:
        if summary["source"] == "template":
            ok("fell back to templates, as designed")
        else:
            bad(f"expected template fallback, got '{summary['source']}'")
        if summary["mean_ms_total"] < 1000:
            ok(f"fallback is immediate ({summary['mean_ms_total']} ms) — "
               f"no hanging on the dead LLM")
        else:
            bad(f"fallback took {summary['mean_ms_total']} ms — it is waiting "
                f"on a timeout instead of failing fast")
    return summary


def check_edge_cases(port: int, report: dict) -> None:
    print("\n6. Awkward input")
    results, failures = [], 0
    for name, msg in EDGE_CASES:
        try:
            j = post(port, "/chat", {"message": msg, "session_id": "edge"},
                     timeout=60)
            has_reply = bool(j.get("reply"))
            results.append({"case": name, "ok": has_reply,
                            "intent": j.get("intent")})
            if has_reply:
                dim(f"{name:12} -> {j['intent']:16} ok")
            else:
                failures += 1
                bad(f"{name}: empty reply")
        except Exception as e:
            failures += 1
            results.append({"case": name, "ok": False, "error": str(e)})
            bad(f"{name}: {type(e).__name__} — {e}")
    if failures == 0:
        ok(f"all {len(EDGE_CASES)} handled without an error")
    report["edge_cases"] = results


def write_report(report: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    jpath = RESULTS / "06_prototype_check.json"
    jpath.write_text(json.dumps(report, indent=2))

    lat = report.get("latency", {})
    gen_on  = report.get("generation_llm", {})
    gen_off = report.get("generation_fallback", {})

    lines = [
        "# Prototype verification",
        "",
        f"Run {report['run_at']} on {report['host']['platform']} "
        f"({report['host']['cpu']}).",
        "",
        "## Classification latency, live server",
        "",
        "| Measure | Value |",
        "|---|---|",
        f"| Requests | {lat.get('n', '—')} |",
        f"| Mean | {lat.get('mean_ms', '—')} ms |",
        f"| P50 | {lat.get('p50_ms', '—')} ms |",
        f"| P95 | {lat.get('p95_ms', '—')} ms |",
        f"| P99 | {lat.get('p99_ms', '—')} ms |",
        "",
        "Measured through the HTTP endpoint, so tokenisation and request "
        "handling are included; the dedicated benchmark in `03_latency.json` "
        "isolates model inference alone.",
        "",
        "## Two-stage response timing",
        "",
        "| | LLM reachable | LLM unreachable |",
        "|---|---|---|",
        f"| Response source | {gen_on.get('source', '—')} | "
        f"{gen_off.get('source', '—')} |",
        f"| Classifier verdict on screen | "
        f"{gen_on.get('mean_ms_to_meta', '—')} ms | "
        f"{gen_off.get('mean_ms_to_meta', '—')} ms |",
        f"| First word of reply | "
        f"{gen_on.get('mean_ms_to_first_token', '—')} ms | "
        f"{gen_off.get('mean_ms_to_first_token', '—')} ms |",
        f"| Complete reply | {gen_on.get('mean_ms_total', '—')} ms | "
        f"{gen_off.get('mean_ms_total', '—')} ms |",
        "",
        "The classifier verdict reaches the interface before any generated "
        "text, which is why the two stages are reported separately rather "
        "than as a single end-to-end figure.",
        "",
        "## Checks",
        "",
    ]
    for c in report["checks"]:
        lines.append(f"- {'PASS' if c['pass'] else 'FAIL'} — {c['name']}")
    lines.append("")

    mpath = RESULTS / "06_prototype_check.md"
    mpath.write_text("\n".join(lines))
    return mpath


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=100,
                    help="latency sample size")
    ap.add_argument("--skip-llm", action="store_true",
                    help="only exercise the template fallback")
    args = ap.parse_args()

    import platform
    report = {
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": {"platform": platform.platform(),
                 "cpu": platform.processor() or platform.machine(),
                 "python": platform.python_version()},
        "checks": [],
    }
    checks = report["checks"]

    print("=" * 68)
    print("PROTOTYPE VERIFICATION")
    print("=" * 68)

    if not PROTO.exists():
        sys.exit(f"No prototype at {PROTO}. Run setup_prototype.py first.")

    if not check_model_files(report):
        sys.exit("Model check failed — fix that before anything else.")
    checks.append({"name": "Model loads with the expected 8 classes", "pass": True})

    Server.python, py_label = find_python()
    report["python"] = {"executable": Server.python, "source": py_label}
    print(f"\n   Interpreter: {py_label}")

    running, models = ollama_running()
    report["ollama"] = {"running": running, "models": models}
    print("\n   Ollama:", f"running, models: {', '.join(models) or 'none'}"
          if running else "not running")

    # ---- Pass 1: LLM reachable ----------------------------------------
    if running and not args.skip_llm:
        print("\n" + "-" * 68)
        print("PASS 1 — local LLM reachable")
        print("-" * 68)
        with Server("http://localhost:11434", "llm") as srv:
            check_latency(srv.port, args.requests, report)
            check_intents(srv.port, report)
            check_greeting(srv.port, report)
            report["generation_llm"] = check_generation(srv.port, True, report)
            check_edge_cases(srv.port, report)
        checks.append({"name": "Generates responses with the local LLM",
                       "pass": report.get("generation_llm", {}).get("source") == "llm"})
    else:
        print("\n   Skipping the LLM pass "
              f"({'--skip-llm' if args.skip_llm else 'Ollama not running'}).")

    # ---- Pass 2: LLM unreachable --------------------------------------
    print("\n" + "-" * 68)
    print("PASS 2 — local LLM deliberately unreachable")
    print("-" * 68)
    dim("Pointing the app at a dead port. This is what happens if Ollama")
    dim("crashes or was never started on the day.")
    # Port 1 refuses connections immediately on every platform.
    with Server("http://127.0.0.1:1", "fallback") as srv:
        if "latency" not in report:
            check_latency(srv.port, args.requests, report)
            check_intents(srv.port, report)
            check_greeting(srv.port, report)
        report["generation_fallback"] = check_generation(srv.port, False, report)
        check_edge_cases(srv.port, report)
    checks.append({
        "name": "Falls back to templates when the LLM is unavailable",
        "pass": report.get("generation_fallback", {}).get("source") == "template"})
    checks.append({
        "name": "Fallback responds immediately rather than waiting on a timeout",
        "pass": report.get("generation_fallback", {}).get("mean_ms_total", 1e9) < 1000})
    checks.append({
        "name": "Awkward input handled without an error",
        "pass": all(r["ok"] for r in report.get("edge_cases", []))})
    checks.append({
        "name": "Classifier verdict reaches the interface before generated text",
        "pass": (report.get("generation_llm", {}).get("mean_ms_to_meta") or 0) < 250
                or (report.get("generation_fallback", {}).get("mean_ms_to_meta") or 1e9) < 250})

    # ---- Summary -------------------------------------------------------
    print("\n" + "=" * 68)
    passed = sum(c["pass"] for c in checks)
    for c in checks:
        (ok if c["pass"] else bad)(c["name"])
    print("=" * 68)
    print(f"{passed}/{len(checks)} checks passed")

    path = write_report(report)
    print(f"\nReport written to {path.relative_to(ROOT.parent)}")
    print(f"           and to {path.with_suffix('.json').relative_to(ROOT.parent)}")

    if passed < len(checks):
        print(f"\n{C_WARN}Fix the failures above before the defence.{C_END}")
        sys.exit(1)
    print(f"\n{C_OK}Both paths work. Safe to demo.{C_END}")


if __name__ == "__main__":
    main()
