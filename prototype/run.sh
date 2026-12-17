#!/usr/bin/env bash
# Start the prototype against the retrained model.
set -e
cd "$(dirname "$0")"

export MODEL_DIR="$(pwd)/model"

# Small model: generates several times faster than 7b and is ample for
# rephrasing a two-sentence support reply. Override to compare:
#   OLLAMA_MODEL=qwen2.5:7b ./run.sh
export OLLAMA_MODEL="${OLLAMA_MODEL:-qwen2.5:1.5b}"
export PORT="${PORT:-7860}"

# The dependencies live in a virtualenv, not in the system Python. Prefer a
# venv beside this script, then the one the app was developed against.
PY=""
for c in "./.venv/bin/python" "../../crm_chatbot_v2/.venv/bin/python"; do
  if [ -x "$c" ] && "$c" -c "import fastapi, onnxruntime, vaderSentiment" 2>/dev/null; then
    PY="$c"; break
  fi
done
if [ -z "$PY" ]; then
  if python3 -c "import fastapi, onnxruntime, vaderSentiment" 2>/dev/null; then
    PY="python3"
  else
    echo "Dependencies are not installed. Create a virtualenv for the prototype:"
    echo "    cd $(pwd)"
    echo "    python3 -m venv .venv"
    echo "    ./.venv/bin/pip install -r requirements.txt"
    exit 1
  fi
fi

echo "python        = $PY"
echo "MODEL_DIR     = $MODEL_DIR"
echo "OLLAMA_MODEL  = $OLLAMA_MODEL"
echo "->  http://localhost:$PORT"
exec "$PY" app.py "$@"
