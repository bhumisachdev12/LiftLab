#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BACKEND_DIR="$ROOT_DIR/backend"
FRONTEND_DIR="$ROOT_DIR/frontend"

if [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

PYTHON_BIN="$BACKEND_DIR/.venv/bin/python"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python3 || true)"
fi

if [[ -z "$PYTHON_BIN" ]]; then
  echo "Error: Python 3 not found. Create backend/.venv first." >&2
  exit 1
fi

API_HOST="${API_HOST:-127.0.0.1}"
API_PORT="${API_PORT:-8000}"
FRONTEND_HOST="${FRONTEND_HOST:-127.0.0.1}"
FRONTEND_PORT="${FRONTEND_PORT:-5173}"
export VITE_API_BASE_URL="http://${API_HOST}:${API_PORT}"

echo "Checking PostgreSQL connection via SQLAlchemy..."
(
  cd "$BACKEND_DIR"
  "$PYTHON_BIN" -c "from sqlalchemy import text; from app.db.session import engine; conn = engine.connect(); conn.execute(text('SELECT 1')); conn.close(); print('PostgreSQL connection OK')"
)

echo "Applying Alembic migrations..."
(
  cd "$BACKEND_DIR"
  "$PYTHON_BIN" -m alembic upgrade head
)

PIDS=()
cleanup() {
  echo ""
  echo "Stopping LiftLab native processes..."
  for pid in "${PIDS[@]:-}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

echo "Starting FastAPI (Uvicorn) on http://${API_HOST}:${API_PORT}..."
(
  cd "$BACKEND_DIR"
  exec "$PYTHON_BIN" -m uvicorn app.main:app --reload --host "$API_HOST" --port "$API_PORT"
) &
PIDS+=($!)

echo "Starting LiftLab Python background worker..."
(
  cd "$BACKEND_DIR"
  exec "$PYTHON_BIN" -m app.worker
) &
PIDS+=($!)

echo "Starting React frontend (Vite) on http://${FRONTEND_HOST}:${FRONTEND_PORT}..."
(
  cd "$FRONTEND_DIR"
  exec npm run dev -- --host "$FRONTEND_HOST" --port "$FRONTEND_PORT"
) &
PIDS+=($!)

echo "LiftLab native stack is running. Press Ctrl+C to stop all processes."
wait
