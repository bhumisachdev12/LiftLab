release: cd backend && .venv/bin/alembic upgrade head
web: cd backend && .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}
worker: cd backend && .venv/bin/python -m app.worker
