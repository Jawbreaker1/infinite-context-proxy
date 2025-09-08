#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$here"

usage() {
  cat <<EOF
Usage: scripts/dev.sh [dev|setup|start|reindex]
  setup    Create venv, install deps, build index (if missing)
  start    Start the proxy (uvicorn) and tail logs
  dev      setup + start (default)
  reindex  Force rebuild of the Chroma index
EOF
}

need() { command -v "$1" >/dev/null 2>&1 || { echo "Missing: $1" >&2; exit 1; }; }

setup() {
  need python3
  python3 -m venv .venv || true
  # shellcheck disable=SC1091
  source .venv/bin/activate
  python -m pip install -U pip
  if [ -f requirements.txt ]; then
    pip install -r requirements.txt
  else
    pip install fastapi uvicorn pyyaml httpx chromadb sentence-transformers tiktoken
  fi
  mkdir -p logs
  if [ ! -d .chroma ] || [ "${1:-}" = "--force" ]; then
    echo "[setup] Building index…"
    python -m indexer.build_index config.yaml
  else
    echo "[setup] Index exists (.chroma); skip. Use 'reindex' to force."
  fi
}

start() {
  # shellcheck disable=SC1091
  source .venv/bin/activate
  export ICP_CONFIG="config.yaml"
  mkdir -p logs && : > logs/proxy.log
  echo "[start] Launching proxy on http://127.0.0.1:8001 …"
  uvicorn proxy.rag_proxy:app --host 127.0.0.1 --port 8001 --reload &
  PROXY_PID=$!
  echo "[start] Proxy PID: $PROXY_PID"
  echo "[start] Tailing logs (Ctrl+C to stop)…"
  trap 'kill $PROXY_PID 2>/dev/null || true' INT TERM EXIT
  tail -f logs/proxy.log
}

cmd="${1:-dev}"
case "$cmd" in
  setup)   setup ;;
  start)   start ;;
  dev)     setup; start ;;
  reindex) setup --force ;;
  *)       usage; exit 1 ;;
esac