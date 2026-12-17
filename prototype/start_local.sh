#!/usr/bin/env bash
# CRM Chatbot v2 — local startup script
# Usage: bash start_local.sh
# The Twitter ONNX model is bundled in ./twitter_onnx_int8/

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "========================================"
echo "  CRM Chatbot v2 — Local Mode"
echo "========================================"
echo ""

MODEL_DIR="${1:-$SCRIPT_DIR/twitter_onnx_int8}"

if [ ! -d "$MODEL_DIR" ]; then
  echo "⚠️  Model not found at: $MODEL_DIR"
  echo "   Running in DEMO MODE (random intents returned)."
else
  echo "✓  Model found at: $MODEL_DIR"
fi

# ── Optional: Ollama LLM (contextual responses) ─────────────────────────────
echo ""
echo "── Ollama LLM (optional) ───────────────────────────────────────────────"
OLLAMA_MODEL="${OLLAMA_MODEL:-qwen2.5:7b}"

if command -v ollama &>/dev/null; then
  echo "✓  ollama CLI found."
  # Check if Ollama server is already running
  if curl -s --max-time 2 "http://localhost:11434/api/tags" >/dev/null 2>&1; then
    echo "✓  Ollama server is running."
  else
    echo "   Ollama server is NOT running."
    echo "   Starting Ollama in background..."
    ollama serve &>/dev/null &
    sleep 3
    if curl -s --max-time 2 "http://localhost:11434/api/tags" >/dev/null 2>&1; then
      echo "✓  Ollama server started."
    else
      echo "⚠️  Could not start Ollama. Falling back to template responses."
    fi
  fi

  # Check if the model is available; pull if not
  if ollama list 2>/dev/null | grep -q "${OLLAMA_MODEL%%:*}"; then
    echo "✓  Model '$OLLAMA_MODEL' is available."
  else
    echo "   Model '$OLLAMA_MODEL' not found locally."
    echo "   Pulling now (this may take a few minutes on first run)..."
    ollama pull "$OLLAMA_MODEL"
  fi
else
  echo "   ollama not installed — chatbot will use template responses."
  echo "   To enable AI responses: https://ollama.com/download"
  echo "   Then run:  ollama pull $OLLAMA_MODEL"
fi
echo "────────────────────────────────────────────────────────────────────────"
echo ""

# ── Detect Python and pip ────────────────────────────────────────────────────
if command -v python3 &>/dev/null; then
  PYTHON=python3
elif command -v python &>/dev/null; then
  PYTHON=python
else
  echo "❌  Python not found. Please install Python 3 from https://python.org"
  exit 1
fi

if command -v pip3 &>/dev/null; then
  PIP=pip3
elif command -v pip &>/dev/null; then
  PIP=pip
else
  echo "pip not found — using '$PYTHON -m pip' instead."
  PIP="$PYTHON -m pip"
fi

echo "Using: $PYTHON  |  pip: $PIP"

# ── Virtual environment ──────────────────────────────────────────────────────
VENV_DIR="$SCRIPT_DIR/.venv"
if [ ! -d "$VENV_DIR" ]; then
  echo "Creating virtual environment..."
  $PYTHON -m venv "$VENV_DIR"
fi
source "$VENV_DIR/bin/activate"
PYTHON="$VENV_DIR/bin/python"
PIP="$VENV_DIR/bin/pip"
# ─────────────────────────────────────────────────────────────────────────────

echo "Installing dependencies..."
$PIP install -q -r "$SCRIPT_DIR/requirements.txt"

echo ""
echo "Starting server at http://localhost:7860"
echo "Open your browser and go to: http://localhost:7860"
echo "Press Ctrl+C to stop."
echo ""

cd "$SCRIPT_DIR"
OLLAMA_MODEL="$OLLAMA_MODEL" MODEL_DIR="$MODEL_DIR" $PYTHON app.py
