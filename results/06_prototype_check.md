# Prototype verification

Run 2026-08-31T11:39:37+00:00 on macOS-27.0-arm64-arm-64bit-Mach-O (arm).

## Classification latency, live server

| Measure | Value |
|---|---|
| Requests | 100 |
| Mean | 5.88 ms |
| P50 | 5.87 ms |
| P95 | 12.0 ms |
| P99 | 17.65 ms |

Measured through the HTTP endpoint, so tokenisation and request handling are included; the dedicated benchmark in `03_latency.json` isolates model inference alone.

## Two-stage response timing

| | LLM reachable | LLM unreachable |
|---|---|---|
| Response source | llm | template |
| Classifier verdict on screen | 6.7 ms | 6.2 ms |
| First word of reply | 133.3 ms | 6.3 ms |
| Complete reply | 635.4 ms | 7.2 ms |

The classifier verdict reaches the interface before any generated text, which is why the two stages are reported separately rather than as a single end-to-end figure.

## Checks

- PASS — Model loads with the expected 8 classes
- PASS — Generates responses with the local LLM
- PASS — Falls back to templates when the LLM is unavailable
- PASS — Fallback responds immediately rather than waiting on a timeout
- PASS — Awkward input handled without an error
- PASS — Classifier verdict reaches the interface before generated text
