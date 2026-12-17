# CRM chatbot prototype

Adkhamjon Ahrolhanov, student ID 221ADB222
Bachelor thesis, Riga Technical University, Faculty of Computer Science,
Information Technology and Energy, 2026

This is the deployable half of the thesis: the classifier, the sentiment module
and the response grid running as a service, with the interface that was used to
collect the response-quality ratings.

## How a message is handled

An inbound message is checked against a short list of greetings first, since
"hi" does not need a classifier. Anything else goes to the DistilBERT model,
exported to ONNX and quantised to INT8, which returns an intent and a confidence
score in about 4 ms. VADER scores the same message for sentiment in well under a
millisecond. The intent and the sentiment together pick one of 24 responses from
the grid in `templates.py`.

If a local Ollama server is reachable, that response is handed to a language
model to rephrase, which takes roughly half a second and is the only slow part
of the pipeline. If Ollama is not running, the grid response is sent as written
and the reply arrives in about 7 ms.

The two stages are timed separately everywhere, in the logs and in the
interface. The 4.42 ms figure quoted in the thesis is the classifier alone.
Adding the generation time to it would describe neither number.

The model in `model/` is the one the thesis reports. It was trained on splits
built after the hand-annotated test set had been removed from the pool.

## Running it

```bash
cd prototype
./run.sh
# http://localhost:7860
```

`run.sh` points `MODEL_DIR` at the bundled model and starts the server. Nothing
outside this folder is needed.

## Intent classes

| Label | Meaning |
|---|---|
| `inquiry` | General questions, how-to |
| `complaint` | Dissatisfaction with service or product |
| `escalation` | Wants a human, or says it is urgent |
| `cancellation` | Cancel an order or subscription |
| `refund_request` | Asking for money back |
| `tracking` | Order status and delivery |
| `technical_issue` | App or website errors |
| `feedback` | Praise or constructive comment |

## The optional language model

Everything the thesis measures works without it. Classification, sentiment and
response selection are local and have no external dependency; Ollama only
changes the wording of a reply that has already been chosen.

```bash
brew install ollama          # or download from https://ollama.com/download
ollama serve                 # separate terminal
ollama pull qwen2.5:1.5b
```

The default is a 1.5B model. Rewriting a two-sentence support reply is not a
task that needs a large one, and a 7B model takes several times longer for a
result that reads about the same. Any model `ollama list` shows will work:

```bash
OLLAMA_MODEL=qwen2.5:7b ./run.sh
OLLAMA_MODEL=llama3.2:3b ./run.sh
```

At start-up the app prints what it resolved to, either

```
[Ollama] Running. Model 'qwen2.5:1.5b' available.
```

or

```
[Ollama] Not running. Using template responses.
```

When Ollama is unreachable, stops mid-generation, or the requested model is
missing, the service falls back to the grid response. It does not hang and does
not raise. That path is worth exercising before any live demonstration, and
`scripts/check_prototype.py` does exactly that by pointing the app at a closed
port.

## Streaming

`/chat/stream` sends the classifier verdict as soon as it exists, usually within
a few milliseconds, then streams the reply as it is generated. The interface
shows the intent, sentiment, confidence and measured classification time before
the first word of the reply appears, so the fast stage is visible instead of
being hidden behind the slow one.

`/chat` is the non-streaming equivalent and returns one JSON object. The
interface falls back to it if streaming is unavailable.

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_DIR` | `./model` | Directory holding the ONNX model and tokenizer |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama API address |
| `OLLAMA_MODEL` | `qwen2.5:1.5b` | Generation model |
| `LLM_NUM_PREDICT` | `60` | Cap on generated tokens |
| `PORT` | `7860` | Server port |

## API

### POST /chat

```json
{ "message": "my order still hasn't arrived", "session_id": "abc-123" }
```

```json
{
  "reply": "I'm sorry your order is delayed…",
  "intent": "tracking",
  "confidence": 0.94,
  "sentiment": "negative",
  "conversation_id": 42
}
```

### POST /chat/stream

Same request body, returned as server-sent events:

| Event | Payload |
|---|---|
| `meta` | `intent`, `confidence`, `sentiment`, `classifier_ms`, `source` |
| `token` | `text`, one fragment of the reply |
| `reset` | generation failed; discard what arrived and wait for the template |
| `done` | `conversation_id`, `classifier_ms`, `llm_ms` |

### POST /rate

```json
{ "conversation_id": 42, "relevance": 5, "tone_ok": true, "empathy_ok": true }
```

### GET /stats, GET /export

Aggregate ratings, and a CSV of every logged conversation.

## For evaluation participants

Open the link, hold a conversation of at least four or five messages, and mix
the kinds of message you send: a greeting, a complaint, a question, some
feedback. Rate every reply for relevance on a 1 to 5 scale and answer the two
yes/no questions about tone and empathy. Closing the browser is enough, the
ratings are written as you go.

The database ships empty.

## What it does not do

The classifier agrees with hand-annotated labels on 39.20% of messages when
trained on the keyword labels, and 64.82% when trained on labels from a language
model. Neither is production quality. This is the artefact the thesis measures
and argues about, not a system anyone should route real customers through.

There is no out-of-scope class at inference time, so a message that is not a
support request still comes back as one of the eight intents. About one message
in five in real traffic is in that position.

The language model cannot see order data. It rewrites a reply that has already
been selected, so it has no way to tell a customer anything true about their
particular account.
