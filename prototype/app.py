"""FastAPI service for the thesis prototype.

A message goes through:

    greeting check      instant, skips the classifier for "hi" and the like
    DistilBERT ONNX     intent and confidence, about 4 ms
    VADER               sentiment, under a millisecond
    response grid       one of 24 replies, chosen by intent and sentiment
    Ollama              optional, rephrases the chosen reply, about 0.6 s

The last step is the only slow one and the only optional one. With Ollama
unreachable the grid reply is sent as written and the whole request finishes in
roughly 7 ms.
"""
from __future__ import annotations

import os, re, time, random, uuid, json, threading
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from database  import init_db, save_conversation, save_rating, export_csv, get_stats
from templates import GREETING_RESPONSES, get_response

# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────
MODEL_DIR    = os.environ.get("MODEL_DIR",
                   os.path.join(os.path.dirname(__file__), "twitter_onnx_int8"))
OLLAMA_URL   = os.environ.get("OLLAMA_URL",   "http://localhost:11434")
# Smaller models generate far faster and are entirely adequate for rephrasing a
# short support reply. Override without editing code:
#   OLLAMA_MODEL=qwen2.5:1.5b python3 app.py
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:1.5b")
# Support replies are 2-3 sentences; 60 tokens is ample and halves generation
# time compared with the previous 120.
LLM_NUM_PREDICT = int(os.environ.get("LLM_NUM_PREDICT", "60"))

# ──────────────────────────────────────────────────────────────────────────────
# Greeting detection
# ──────────────────────────────────────────────────────────────────────────────
_GREETING_WORDS = {
    "hi", "hii", "hiii", "hello", "helloo", "hellooo", "hey",
    "howdy", "greetings", "hiya", "helo", "heloo",
    "sup", "yo", "salut", "bonjour", "ola", "hola", "ciao", "namaste",
}
_GREETING_PREFIX_RE = re.compile(
    r"^(good\s*(morning|afternoon|evening|day)|what'?s\s*up)",
    re.IGNORECASE,
)
_STRIP_PUNCT = re.compile(r"[!.,?;:'\-]+")

def is_greeting(text: str) -> bool:
    clean = _STRIP_PUNCT.sub(" ", text.strip()).strip().lower()
    words = clean.split()
    if not words:
        return False
    if len(words) == 1 and words[0] in _GREETING_WORDS:
        return True
    if len(words) == 2 and words[0] in _GREETING_WORDS and \
       words[1] in {"there", "everyone", "all", "team", "sir", "maam"}:
        return True
    if _GREETING_PREFIX_RE.match(clean):
        return len(words) <= 3
    return False

# ──────────────────────────────────────────────────────────────────────────────
# Ollama LLM response generation
# ──────────────────────────────────────────────────────────────────────────────
_INTENT_DESCRIPTIONS = {
    "inquiry":         "a general question or request for information",
    "complaint":       "a complaint about a product or service",
    "escalation":      "an urgent issue that needs immediate attention",
    "cancellation":    "a request to cancel an order or subscription",
    "refund_request":  "a request for a refund or money back",
    "tracking":        "a question about order status or delivery tracking",
    "technical_issue": "a technical problem with an app, website, or device",
    "feedback":        "positive or constructive feedback about a service",
}

_SYSTEM_PROMPT = (
    "You are a professional, friendly CRM customer support agent. "
    "Your replies must be:\n"
    "- Concise: 2-3 sentences maximum\n"
    "- Directly relevant to what the customer actually said\n"
    "- Warm and empathetic when the customer is upset\n"
    "- Upbeat and appreciative when the customer is happy\n"
    "- Practical: always suggest a concrete next step\n"
    "Do NOT mention intent classification, AI, or internal systems. "
    "Do NOT start your reply with 'Of course', 'Certainly', or 'Absolutely'."
)

def _build_prompt(user_msg: str, intent: str, sentiment: str) -> str:
    intent_desc = _INTENT_DESCRIPTIONS.get(intent, intent)
    sentiment_guidance = {
        "positive": "The customer is in a positive mood — match their energy warmly.",
        "negative": "The customer is frustrated or upset — be especially empathetic and reassuring.",
        "neutral":  "The customer is neutral — be helpful and professional.",
    }.get(sentiment, "")

    return (
        f"{_SYSTEM_PROMPT}\n\n"
        f"Customer message: \"{user_msg}\"\n"
        f"Detected intent: {intent_desc}\n"
        f"Customer sentiment: {sentiment}. {sentiment_guidance}\n\n"
        f"Reply:"
    )

def _build_messages(user_msg: str, intent: str, sentiment: str,
                    session_id: str) -> list[dict]:
    """System prompt + recent history + this turn, annotated with the
    classifier and sentiment output."""
    intent_desc = _INTENT_DESCRIPTIONS.get(intent, intent)
    sentiment_guidance = {
        "positive": "The customer is in a positive mood — match their energy warmly.",
        "negative": "The customer is frustrated or upset — be especially empathetic and reassuring.",
        "neutral":  "The customer is neutral — be helpful and professional.",
    }.get(sentiment, "")
    context_note = (
        f"[Context: detected intent = {intent_desc}, "
        f"sentiment = {sentiment}. {sentiment_guidance}]"
    )
    history = _session_history.get(session_id, [])
    messages = [{"role": "system", "content": _SYSTEM_PROMPT}]
    messages += history[-(_MAX_HISTORY * 2):]          # keep last N exchanges
    messages.append({"role": "user", "content": f"{context_note}\n{user_msg}"})
    return messages


def _remember(session_id: str, user_msg: str, reply: str) -> None:
    history = _session_history.setdefault(session_id, [])
    history.append({"role": "user",      "content": user_msg})
    history.append({"role": "assistant", "content": reply})


def _ollama_payload(messages: list[dict], stream: bool) -> bytes:
    return json.dumps({
        "model":    OLLAMA_MODEL,
        "messages": messages,
        "stream":   stream,
        "options": {
            "temperature": 0.4,
            "num_predict": LLM_NUM_PREDICT,
            "top_p": 0.9,
        }
    }).encode()


def get_llm_response(user_msg: str, intent: str, sentiment: str,
                     session_id: str = "") -> str | None:
    """
    Call Ollama chat API with full conversation history so follow-up questions
    are understood in context. Returns None if Ollama is unavailable.
    """
    try:
        import urllib.request
        messages = _build_messages(user_msg, intent, sentiment, session_id)
        req = urllib.request.Request(
            f"{OLLAMA_URL}/api/chat",
            data=_ollama_payload(messages, stream=False),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            data  = json.loads(r.read())
            reply = data.get("message", {}).get("content", "").strip()
            if reply:
                _remember(session_id, user_msg, reply)
                return reply
    except Exception as e:
        print(f"[Ollama] Unavailable ({e}) — using template fallback.")
    return None


def stream_llm_response(user_msg: str, intent: str, sentiment: str,
                        session_id: str = ""):
    """Yield generated text chunks as they arrive from Ollama.

    Perceived response time is set by the *first* chunk, not the last, so the
    reply starts appearing while the rest is still being generated. Raises on
    failure so the caller can fall back to a template.
    """
    import urllib.request
    messages = _build_messages(user_msg, intent, sentiment, session_id)
    req = urllib.request.Request(
        f"{OLLAMA_URL}/api/chat",
        data=_ollama_payload(messages, stream=True),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    parts: list[str] = []
    with urllib.request.urlopen(req, timeout=30) as r:
        for raw in r:                       # Ollama emits one JSON object per line
            line = raw.decode("utf-8").strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            chunk = obj.get("message", {}).get("content", "")
            if chunk:
                parts.append(chunk)
                yield chunk
            if obj.get("done"):
                break
    reply = "".join(parts).strip()
    if reply:
        _remember(session_id, user_msg, reply)


def warm_up_llm() -> None:
    """Force the model into memory at start-up.

    Ollama loads weights lazily on the first request, so without this the first
    message of a demo pays several seconds of load time that no later message
    pays. Runs in a background thread; failure is harmless.
    """
    if not _ollama_available:
        return
    try:
        import urllib.request
        t0 = time.perf_counter()
        req = urllib.request.Request(
            f"{OLLAMA_URL}/api/chat",
            data=json.dumps({
                "model": OLLAMA_MODEL,
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
                "options": {"num_predict": 1},
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120):
            pass
        print(f"[Ollama] Model warm ({time.perf_counter() - t0:.1f}s load).")
    except Exception as e:
        print(f"[Ollama] Warm-up skipped ({e}).")

def check_ollama() -> bool:
    """Return True if Ollama is running with a usable model.

    Resolves OLLAMA_MODEL to a tag that is actually installed. A loose
    base-name match is not enough: 'qwen2.5:1.5b' and 'qwen2.5:7b' share a base
    name, so matching on that alone would report success and then fail on every
    request with a model-not-found error.
    """
    global OLLAMA_MODEL
    try:
        import urllib.request
        with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=3) as r:
            data = json.loads(r.read())
            models = [m["name"] for m in data.get("models", [])]
    except Exception:
        print("[Ollama] Not running — will use template responses as fallback.")
        return False

    if not models:
        print("[Ollama] ✓ Running but no models installed. "
              f"Run: ollama pull {OLLAMA_MODEL}")
        return False

    # Exact tag, then the same tag with a quantisation suffix.
    for m in models:
        if m == OLLAMA_MODEL or m.startswith(OLLAMA_MODEL + "-"):
            print(f"[Ollama] ✓ Running. Model '{m}' available.")
            OLLAMA_MODEL = m
            return True

    # Nothing exact — fall back to any installed model rather than failing the
    # demo, but say clearly which one is being used and how to get the intended
    # one.
    print(f"[Ollama] ✓ Running but '{OLLAMA_MODEL}' is not installed.")
    print(f"[Ollama]   For the fast default:  ollama pull {OLLAMA_MODEL}")
    print(f"[Ollama]   Falling back to '{models[0]}' (installed: {', '.join(models)})")
    OLLAMA_MODEL = models[0]
    return True

_ollama_available = False

# ──────────────────────────────────────────────────────────────────────────────
# Session conversation history  (in-memory, per session_id)
# ──────────────────────────────────────────────────────────────────────────────
_session_history: dict[str, list] = {}   # session_id → [{"role": ..., "content": ...}]
_MAX_HISTORY = 10   # keep last 10 exchanges (20 messages) to avoid huge prompts

# ──────────────────────────────────────────────────────────────────────────────
# ONNX intent classifier
# ──────────────────────────────────────────────────────────────────────────────
_session   = None
_tokenizer = None
_id2label  = None
_model_ready = False

def _load_model():
    global _session, _tokenizer, _id2label, _model_ready
    if _model_ready:
        return _session is not None
    _model_ready = True
    # Accept whichever ONNX filename the export produced: optimum writes
    # model_quantized.onnx, a plain torch.onnx export writes model.onnx.
    import glob as _glob
    _candidates = sorted(_glob.glob(os.path.join(MODEL_DIR, "*.onnx")))
    model_file = _candidates[0] if _candidates else os.path.join(
        MODEL_DIR, "model_quantized.onnx")
    if not os.path.exists(MODEL_DIR) or not os.path.exists(model_file):
        print(f"[WARN] Model not found at {MODEL_DIR} — demo mode.")
        return False
    try:
        import onnxruntime as ort
        from transformers import AutoTokenizer
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        so = ort.SessionOptions()
        # 0 lets ONNX Runtime choose based on the CPU. The previous hard cap of
        # 2 threads throttled inference well below the benchmarked figure.
        so.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "0"))
        _session = ort.InferenceSession(model_file, sess_options=so,
                                        providers=["CPUExecutionProvider"])
        with open(os.path.join(MODEL_DIR, "config.json")) as f:
            cfg = json.load(f)
        _id2label = {int(k): v for k, v in cfg["id2label"].items()}
        print(f"[INFO] DistilBERT loaded. Labels: {list(_id2label.values())}")
        return True
    except Exception as e:
        print(f"[ERROR] Model load failed: {e}")
        _session = None
        return False

# Keyword overrides for patterns the Twitter model mis-maps
_CONFIDENCE_THRESHOLD = 0.87

_KEYWORD_RULES: list[tuple] = [
    (re.compile(r"\b(lost|stolen|blocked|missing)\s+(my\s+)?card\b", re.I), "escalation"),
    (re.compile(r"\bcard\s+(is\s+)?(lost|stolen|blocked|missing|gone|declined|not\s+work)\b", re.I), "escalation"),
    (re.compile(r"\bmy\s+card\b.*\b(lost|stolen|blocked|missing|gone|declined)\b", re.I), "escalation"),
    (re.compile(r"\b(account|password|login|log\s*in|profile|sign\s*in|username)\b", re.I),
     lambda msg: None if re.search(r"\b(cancel|close|delete|remove)\b", msg, re.I) else "inquiry"),
    (re.compile(r"\bwhere\s+is\s+(my\s+)?(order|package|parcel|delivery|shipment)\b", re.I), "tracking"),
]

def _apply_keyword_rules(text: str, intent: str, confidence: float) -> str:
    for pattern, target in _KEYWORD_RULES:
        if pattern.search(text):
            result = target(text) if callable(target) else target
            if result is not None:
                return result
    if confidence < _CONFIDENCE_THRESHOLD:
        return "inquiry"
    return intent

def classify(text: str) -> tuple[str, float, float]:
    ready = _load_model()
    if not ready or _session is None:
        demo = ["inquiry","complaint","refund_request","tracking","technical_issue","cancellation"]
        return random.choice(demo), 0.85, 0.0
    t0  = time.perf_counter()
    # No padding: a single request is a batch of one, so the sequence only
    # needs to be as long as the message. Padding every message to 128 tokens
    # made a 20-token message cost the same as a 128-token one, which is the
    # bulk of the difference between this path and the reported benchmark.
    enc = _tokenizer(text, return_tensors="np", truncation=True,
                     max_length=128)
    feed    = {k: v for k, v in enc.items()
               if k in {inp.name for inp in _session.get_inputs()}}
    logits  = _session.run(None, feed)[0][0]
    exp_l   = np.exp(logits - np.max(logits))
    probs   = exp_l / exp_l.sum()
    pred_id = int(np.argmax(probs))
    conf    = float(probs[pred_id])
    label   = _apply_keyword_rules(text, _id2label[pred_id], conf)
    ms      = (time.perf_counter() - t0) * 1000
    return label, round(conf, 4), round(ms, 2)

# ──────────────────────────────────────────────────────────────────────────────
# Sentiment (VADER)
# ──────────────────────────────────────────────────────────────────────────────
_vader = SentimentIntensityAnalyzer()

def get_sentiment(text: str) -> tuple[str, float]:
    c = _vader.polarity_scores(text)["compound"]
    label = "positive" if c >= 0.05 else "negative" if c <= -0.05 else "neutral"
    return label, round(c, 4)

# ──────────────────────────────────────────────────────────────────────────────
# App lifecycle
# ──────────────────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global _ollama_available
    init_db()
    _load_model()
    _ollama_available = check_ollama()
    # Warm the LLM in the background so the server accepts requests immediately
    # and the first demo message does not pay the model-load cost.
    threading.Thread(target=warm_up_llm, daemon=True).start()
    yield

app = FastAPI(title="CRM Chatbot", lifespan=lifespan)
_STATIC_DIR = os.path.dirname(__file__) or "."

# ──────────────────────────────────────────────────────────────────────────────
# Schemas
# ──────────────────────────────────────────────────────────────────────────────
class ChatRequest(BaseModel):
    message:    str
    session_id: str = ""

class ChatResponse(BaseModel):
    reply:           str
    intent:          str
    confidence:      float
    sentiment:       str
    conversation_id: int

class RateRequest(BaseModel):
    conversation_id: int
    relevance:       int
    tone_ok:         bool
    empathy_ok:      bool = True

# ──────────────────────────────────────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def root():
    with open(os.path.join(_STATIC_DIR, "index.html"), encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    msg        = req.message.strip()
    session_id = req.session_id or str(uuid.uuid4())

    if is_greeting(msg):
        reply  = random.choice(GREETING_RESPONSES)
        intent = "inquiry"
        conf   = 1.0
        lat_ms = 0.0
        sent   = "positive"
    else:
        intent, conf, lat_ms = classify(msg)
        sent, _              = get_sentiment(msg)

        # Try Ollama first for a contextual response
        reply = None
        if _ollama_available:
            reply = get_llm_response(msg, intent, sent, session_id)

        # Fall back to templates if Ollama is unavailable or returned nothing
        if not reply:
            reply = get_response(intent, sent)

    # lat_ms is the CLASSIFIER latency only. Generation time is a property of
    # the optional LLM layer and is not mixed into the figure the thesis
    # reports for intent classification.
    conv_id = save_conversation(session_id, msg, intent, conf, sent, reply, lat_ms)

    return ChatResponse(
        reply           = reply,
        intent          = intent,
        confidence      = conf,
        sentiment       = sent,
        conversation_id = conv_id,
    )


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """Server-sent events version of /chat.

    Emits the classifier verdict as soon as it exists — typically within a few
    milliseconds — then streams the generated reply token by token. The two
    stages are timed and reported separately.
    """
    msg        = req.message.strip()
    session_id = req.session_id or str(uuid.uuid4())

    def sse(event: str, data: dict) -> str:
        return f"event: {event}\ndata: {json.dumps(data)}\n\n"

    def generate():
        if is_greeting(msg):
            intent, conf, lat_ms, sent = "inquiry", 1.0, 0.0, "positive"
            reply = random.choice(GREETING_RESPONSES)
            yield sse("meta", {"intent": intent, "confidence": conf,
                               "sentiment": sent, "classifier_ms": lat_ms,
                               "source": "greeting"})
            yield sse("token", {"text": reply})
            llm_ms = 0.0
        else:
            intent, conf, lat_ms = classify(msg)
            sent, _              = get_sentiment(msg)

            # Stage 1 result goes out immediately, before generation starts.
            yield sse("meta", {"intent": intent, "confidence": conf,
                               "sentiment": sent, "classifier_ms": lat_ms,
                               "source": "llm" if _ollama_available else "template"})

            parts: list[str] = []
            t0 = time.perf_counter()
            if _ollama_available:
                try:
                    for chunk in stream_llm_response(msg, intent, sent, session_id):
                        parts.append(chunk)
                        yield sse("token", {"text": chunk})
                except Exception as e:
                    print(f"[Ollama] Stream failed ({e}) — using template fallback.")
                    parts.clear()
                    yield sse("reset", {})

            if not parts:
                reply = get_response(intent, sent)
                parts.append(reply)
                yield sse("token", {"text": reply})
            llm_ms = round((time.perf_counter() - t0) * 1000, 1)
            reply = "".join(parts).strip()

        conv_id = save_conversation(session_id, msg, intent, conf, sent, reply, lat_ms)
        yield sse("done", {"conversation_id": conv_id,
                           "classifier_ms": lat_ms, "llm_ms": llm_ms})

    return StreamingResponse(generate(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache",
                                      "X-Accel-Buffering": "no"})

@app.post("/rate")
async def rate(req: RateRequest):
    save_rating(req.conversation_id, req.relevance, req.tone_ok, req.empathy_ok)
    return {"status": "ok"}

@app.get("/stats")
async def stats():
    return get_stats()

@app.get("/export", response_class=PlainTextResponse)
async def export():
    return PlainTextResponse(
        content    = export_csv(),
        media_type = "text/csv",
        headers    = {"Content-Disposition": "attachment; filename=conversations.csv"},
    )

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
