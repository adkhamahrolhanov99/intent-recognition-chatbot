# Preliminary validation on Banking77

Run 2026-09-01T10:33:39+00:00. Dataset: 10,003 training and 3,080 test utterances over 77 intents.

| System | Accuracy | Macro-F1 |
|---|---|---|
| Keyword rules | 31.17% | 0.318 |
| TF-IDF + Logistic Regression | 85.88% | 0.858 |

Latency is not measured here; see Section 6.5, which measures it on the deployment machine.
