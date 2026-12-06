#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Prefer Python 3.12/3.11/3.10 when creating the venv: Kokoro TTS needs
# <3.13, while 3.13+ remains usable for the API with Groq/device voices.
PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "$PYTHON_BIN" ]; then
  for candidate in python3.12 python3.11 python3.10 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then PYTHON_BIN="$candidate"; break; fi
  done
fi

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python 3.10+ is required. Install Python and run this script again."
  exit 1
fi
if ! command -v npm >/dev/null 2>&1 || ! command -v node >/dev/null 2>&1; then
  echo "Node.js 20+ and npm are required. Install Node.js and run this script again."
  exit 1
fi
NODE_MAJOR="$(node -p 'Number(process.versions.node.split(".")[0])')"
if [ "$NODE_MAJOR" -lt 20 ]; then
  echo "Found Node.js $(node --version). VOX requires Node.js 20 or newer."
  exit 1
fi
if ! "$PYTHON_BIN" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)'; then
  echo "VOX requires Python 3.10 or newer."
  exit 1
fi

port_is_busy() {
  local port="$1"
  if command -v lsof >/dev/null 2>&1; then
    lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1
  else
    return 1
  fi
}

BACKEND_BUSY=0
FRONTEND_BUSY=0
if port_is_busy 8000; then BACKEND_BUSY=1; fi
if port_is_busy 5173; then FRONTEND_BUSY=1; fi

if [ "$BACKEND_BUSY" -eq 1 ] && [ "$FRONTEND_BUSY" -eq 1 ]; then
  echo "VOX already appears to be running."
  echo "Frontend: http://127.0.0.1:5173"
  echo "Backend:  http://127.0.0.1:8000/api/health"
  exit 0
fi

PY_VERSION="$($PYTHON_BIN -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [ ! -d "$ROOT_DIR/backend/.venv" ]; then
  echo "[1/4] Creating Python virtual environment with Python $PY_VERSION..."
  "$PYTHON_BIN" -m venv "$ROOT_DIR/backend/.venv"
fi

VENV_PYTHON="$ROOT_DIR/backend/.venv/bin/python"
VENV_UVICORN="$ROOT_DIR/backend/.venv/bin/uvicorn"
echo "[2/4] Checking backend packages..."
if ! "$VENV_PYTHON" -c "import fastapi, uvicorn, dotenv, multipart, groq, httpx" >/dev/null 2>&1; then
  "$VENV_PYTHON" -m pip install --upgrade pip
  "$VENV_PYTHON" -m pip install -r "$ROOT_DIR/backend/requirements.txt"
fi
if ! "$VENV_PYTHON" -c "import kokoro, soundfile" >/dev/null 2>&1; then
  echo "Installing Kokoro TTS (free local voices; Python 3.10-3.12 required)..."
  "$VENV_PYTHON" -m pip install -r "$ROOT_DIR/backend/requirements-kokoro.txt" \
    || echo "Warning: Kokoro install failed (needs Python 3.10-3.12). VOX will use Groq/device voices."
fi

if [ ! -f "$ROOT_DIR/backend/.env" ]; then
  cp "$ROOT_DIR/backend/.env.example" "$ROOT_DIR/backend/.env"
  echo "Created backend/.env. Add GROQ_API_KEY there, then restart VOX."
fi

if [ ! -d "$ROOT_DIR/frontend/node_modules" ]; then
  echo "[3/4] Installing frontend packages (internet connection required)..."
  (cd "$ROOT_DIR/frontend" && npm install --no-audit --no-fund)
else
  echo "[3/4] Frontend packages are already installed."
fi

PIDS=()
if [ "$BACKEND_BUSY" -eq 1 ]; then
  echo "Backend already running on port 8000; reusing it."
else
  echo "Starting FastAPI backend on port 8000..."
  (cd "$ROOT_DIR/backend" && exec "$VENV_UVICORN" app.main:app --reload --host 127.0.0.1 --port 8000) &
  PIDS+=("$!")
fi

if [ "$FRONTEND_BUSY" -eq 1 ]; then
  echo "Frontend already running on port 5173; reusing it."
else
  echo "Starting Vite frontend on port 5173..."
  (cd "$ROOT_DIR/frontend" && exec npm run dev -- --host 127.0.0.1) &
  PIDS+=("$!")
fi

cleanup() {
  for pid in "${PIDS[@]}"; do
    kill "$pid" 2>/dev/null || true
  done
  for pid in "${PIDS[@]}"; do
    wait "$pid" 2>/dev/null || true
  done
}
trap cleanup EXIT INT TERM

echo "VOX AI 3.1 is ready."
echo "Frontend: http://127.0.0.1:5173"
echo "Backend:  http://127.0.0.1:8000/api/health"
echo "Tools:    http://127.0.0.1:8000/api/tools"
echo "API docs: http://127.0.0.1:8000/docs"
echo "Press Ctrl+C to stop services started by this script."

while true; do
  for pid in "${PIDS[@]}"; do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "A VOX service stopped. Check its terminal output for the error."
      exit 1
    fi
  done
  sleep 1
done
