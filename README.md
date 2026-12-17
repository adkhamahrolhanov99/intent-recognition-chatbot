# Intent recognition for a CRM support chatbot

Bachelor thesis code and data. Adkhamjon Ahrolhanov, student ID 221ADB222,
Riga Technical University, Faculty of Computer Science, Information Technology
and Energy, 2026. Adviser: Dr.oec., Assoc. Prof. Ingars Eriņš.

Thesis title: *Improving CRM Chatbot Performance Through Personalization,
Intent Detection, and Response Time Optimization.*

The system sorts customer support messages into eight intents with a DistilBERT
model, quantised to INT8 through ONNX Runtime so it runs on a laptop CPU. VADER
scores the same message for sentiment, and the two together pick a reply from a
fixed grid. A local language model can optionally rewrite that reply.

Everything in the thesis tables comes from a file in `results/`, and every file
in `results/` is written by a numbered script in `scripts/`. The table below is
the map between them.

## The result

All figures are measured against 398 messages that were annotated by hand. Those
messages were drawn from the pool *before* any labelling rule touched it and
removed from every training split, which matters more than it sounds like it
should, and is the reason the numbers are what they are.

| System | Trained on | Accuracy | Macro-F1 |
|---|---|---|---|
| Keyword rules, i.e. the labeller itself | nothing | 26.63% | 0.189 |
| TF-IDF + logistic regression | keyword labels | 36.43% | 0.296 |
| DistilBERT, ONNX INT8 | keyword labels | 39.20% | 0.276 |
| TF-IDF + logistic regression | language-model labels | 60.80% | 0.351 |
| DistilBERT | language-model labels | **64.82%** | **0.509** |
| qwen2.5:7b, zero-shot | nothing | 61.06% | 0.492 |
| The annotator against themselves | — | 66.50% | — |

Two things come out of that table.

The first is that evaluating a weakly supervised model against its own weak
labels is close to meaningless. The same models that agree with a person on
36 to 39% of messages agree with the keyword rules that trained them on 93.85
to 98.62%. That second number says how faithfully a model copied its labelling
heuristic. It is easy to mistake for accuracy and it is roughly 60 points too
high. The rules themselves agree with a person on 26.63% of messages and match
only 30.9% of real traffic at all.

The second is that the labelling function was the thing holding the whole system
back, not the model. Six architectures between 67M and 355M parameters, trained
on the same keyword labels, land within three points of each other; RoBERTa-large
is the biggest and the worst. Swapping the keyword labeller for a local language
model and retraining the *same* DistilBERT configuration on 11,972 messages it
labelled moves accuracy from 39.20% to 64.82%. That is 1.7 points off the
annotator's own consistency with themselves, which is the ceiling any model is
being measured against here.

On speed, quantising to INT8 takes the classifier's 95th percentile from 9.04 ms
to 4.42 ms and the model on disk from 268 MB to 67 MB. BERT-base measures
16.96 ms on the same machine. Through the running service, HTTP and all, the
95th percentile is 12.00 ms.

## Layout

```
scripts/      numbered pipeline stages, run in order
results/      one JSON per stage, the source of every number in the thesis
data/gold/    the 400 hand-annotated messages and both annotation passes
data/         weak-labelled splits, the language-model-labelled sample, Banking77
prototype/    the FastAPI service and its 67 MB model
figures/      the four figures, PNG and PDF
```

| Script | Writes | Thesis section |
|---|---|---|
| `00_build_dataset.py` | cleaning, weak labelling, the 5,000-per-class cap, splits, gold hold-out → `00_dataset_manifest.json` | 3.3, 6.2 |
| `01_train.py` | TF-IDF baseline, DistilBERT, BERT-base → `01_training.json` | 6.3 |
| `01b_export_onnx.py` | ONNX export and INT8 quantisation | 6.7 |
| `02_evaluate_gold.py` | everything against the gold set → `02_gold_evaluation.json` | 6.3, 6.4 |
| `03_benchmark_latency.py` | `03_latency.json` | 6.7 |
| `05_sentiment_analysis.py` | `05_sentiment.json` | 6.8 |
| `07a_prep_banking77.py`, `07_banking77.py` | the Banking77 control run → `07_banking77.json` | 5.7 |
| `09_llm_zeroshot_gold.py` | zero-shot language model on the gold set → `09_llm_zeroshot.json` | 6.5 |
| `12_labeller_bakeoff.py` | model against prompt comparison → `12_labeller_bakeoff.json` | 6.5 |
| `10_llm_label_training_data.py --few-shot` | 11,972 language-model labels → `10_llm_labelling_fewshot.json` | 6.5 |
| `11_train_on_llm_labels.py --labels data/llm_labelled_fewshot.csv` | the retraining → `11_llm_label_training.json` | 6.5 |
| `train_backbones.py` | six encoders on identical data → `backbones.json` | 6.10 |
| `check_prototype.py` | end-to-end check of the running service → `06_prototype_check.json` | 6.12 |
| `compute_kappa.py` | agreement between the two annotation passes | 6.1 |

`intent_rules.py` holds the 39 keyword patterns that stages 00 and 02 both use.

## Running it

```bash
cd prototype && python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt && python3 app.py     # http://localhost:7860

python3 scripts/check_prototype.py      # the check from Section 6.12
python3 scripts/03_benchmark_latency.py # re-measure latency on your own CPU
```

Fine-tuning ran on a Colab GPU, because doing it on the CPU takes hours per
model. Every number reported anywhere in the thesis was measured on the CPU
machine described in Table 5.1. Seeds are 42 throughout.

The raw Kaggle dataset is not in the repository, since it is not mine to
redistribute; `00_build_dataset.py` expects it at `data/raw/`. The 400
hand-annotated messages are here in full, so the evaluation can be repeated
without it.

## What this does not establish

One person annotated the gold set. Agreement between their two passes is 66.5%,
Cohen's κ 0.589, and that is an upper bound on what any model can score against
those labels. A second annotator would give a real inter-annotator ceiling and
would probably put it lower.

The response quality evaluation is 38 ratings over 14 sessions, all in a single
condition, with evaluators who knew the author. It shows that people found the
replies reasonable. It does not show that the sentiment conditioning is why.

None of this is connected to a CRM platform, and no business outcome is measured.
