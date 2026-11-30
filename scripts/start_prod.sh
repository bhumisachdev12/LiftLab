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

export APP_ENV="${APP_ENV:-production}"
API_HOST="${API_HOST:-0.0.0.0}"
API_PORT="${API_PORT:-${PORT:-8000}}"
WEB_CONCURRENCY="${WEB_CONCURRENCY:-2}"

if [[ "$APP_ENV" == "production" && -z "${SESSION_SECRET_KEY:-}" ]]; then
  echo "Error: SESSION_SECRET_KEY must be set when APP_ENV=production." >&2
  exit 1
fi

if [[ "${SKIP_FRONTEND_BUILD:-0}" != "1" ]]; then
  echo "Building React frontend with Vite..."
  npm --prefix "$FRONTEND_DIR" run build
  echo "Frontend production bundle ready at $FRONTEND_DIR/dist"
fi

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
  echo "Stopping LiftLab production processes..."
  for pid in "${PIDS[@]:-}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

echo "Starting FastAPI (Uvicorn, ${WEB_CONCURRENCY} workers) on http://${API_HOST}:${API_PORT}..."
(
  cd "$BACKEND_DIR"
  exec "$PYTHON_BIN" -m uvicorn app.main:app --host "$API_HOST" --port "$API_PORT" --workers "$WEB_CONCURRENCY"
) &
PIDS+=($!)

echo "Starting LiftLab Python background worker..."
(
  cd "$BACKEND_DIR"
  exec "$PYTHON_BIN" -m app.worker
) &
PIDS+=($!)

echo "LiftLab native production backend + worker running."
wait
