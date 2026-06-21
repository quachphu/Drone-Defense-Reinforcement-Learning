#!/bin/bash
# Start backend (8787) + frontend (Vite). Run each command in its own terminal if you prefer.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

if [ -f .env ] && grep -q '^PYBULLET_PYTHON=' .env; then
  export PYBULLET_PYTHON="$(grep '^PYBULLET_PYTHON=' .env | cut -d= -f2- | tr -d '\"')"
fi

echo "Starting backend on http://127.0.0.1:8787 (PyBullet: ${PYBULLET_PYTHON:-auto})"
uv run --project swarm uvicorn swarm.backend:app --host 127.0.0.1 --port 8787 &
BACKEND_PID=$!

cleanup() {
  kill "$BACKEND_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

sleep 1
echo "Starting frontend (check terminal for port, usually http://localhost:5173)"
echo "Open: http://localhost:5173/#/menu"
cd frontend && npm run dev
