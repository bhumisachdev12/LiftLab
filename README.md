# LiftLab — AI-Powered Experimentation & Decision Intelligence Platform

LiftLab unifies predictive machine learning, classical A/B testing (with CUPED, guardrails, and segmentation), statistically valid sequential hypothesis testing, multi-armed bandits, and a strictly JSON-grounded LLM Experiment Analyst into a single native web application.

> **Workspace Note**: The original PRD (`LiftLab_PRD.pdf.pdf`) and reference notebooks (`Untitled3.ipynb`, `liftlabab (2).ipynb`) are preserved untouched at the repository root.

---

## Architecture Overview

LiftLab runs 100% natively without Docker or containers:

- **Frontend (`frontend/`)**: React 18, Vite, Tailwind CSS, Axios (`X-LiftLab-Session` auth header, Business View & Advanced Technical View, SVG charts).
- **Backend API (`backend/app/`)**: FastAPI served directly by **Uvicorn**, Pydantic v2 validation, HMAC-signed workspace session tokens, and structured JSON error responses (`{error: {code, message, module, details}}`).
- **Background Worker (`backend/app/worker.py`)**: Standalone Python process polling PostgreSQL via `SELECT ... FOR UPDATE SKIP LOCKED` with progress tracking, exponential-backoff retries, failure persistence, and periodic expired-resource cleanup.
- **Database (`backend/app/db/`)**: Native **PostgreSQL 16** connected directly through SQLAlchemy 2 (`psycopg`) and managed via Alembic migrations (`0001`–`0007`).
- **LLM Experiment Analyst (`backend/app/analyst/`)**: Server-side Groq Chat Completions client (`openai/gpt-oss-120b` default) with SSE streaming, PostgreSQL-backed rate limiting, strict numeric/policy groundedness verification, and automatic `DeterministicFallbackProvider` when no key is set or upstream limits occur.

---

## Analytical Modules

1. **Predictive ML (`backend/app/engines/ml/`)**
   - Dataset-agnostic binary classification for arbitrary uploaded CSVs.
   - Automatic numeric/categorical detection, missing-value imputation, one-hot encoding, identifier flagging, class imbalance handling, and multi-signal data leakage detection.
   - Cross-validated training and comparison across Logistic Regression, Tuned XGBoost, HistGradientBoosting, Random Forest, LightGBM, CatBoost, and Soft Voting Ensemble.
   - Threshold optimization, full `Pipeline` persistence (`ml_models.artifact_bytes`), and JSON/CSV batch prediction.
2. **Classical A/B Testing (`backend/app/engines/ab_testing/`)**
   - Two-proportion Z-test, Wilson & Newcombe confidence intervals, Cohen's *h*, observed power, and vectorized bootstrap CIs.
   - Decoupled Sample Ratio Mismatch (SRM) chi-square check (`srm_alpha=0.001`), duplicate user ID checks, extreme conversion-rate anomaly detection, and deliberate pairwise subsetting for 3+ arm datasets.
   - **CUPED** variance reduction using validated pre-experiment covariates (balance t-test & SMD checks).
   - **Guardrails** (binary Z-test / continuous Welch's t-test with Bonferroni correction) and **Segments** (per-segment lifts with Benjamini-Hochberg FDR correction).
3. **Sequential Testing (`backend/app/engines/sequential/`)**
   - Anytime-valid **mSPRT** and **O'Brien-Fleming Alpha-Spending** with optional futility stopping (`CONTINUE`, `STOP_EFFICACY`, `STOP_FUTILITY`) and checkpoint validation.
4. **Multi-Armed Bandits (`backend/app/engines/bandits/`)**
   - **Thompson Sampling** and **UCB1** supporting both controlled simulations (with oracle cumulative regret) and observed dataset replay (explicitly framed as traffic optimization).
5. **AI Experiment Analyst (`backend/app/analyst/`)**
   - Consumes only compacted structured JSON results from completed runs (never raw CSV rows or PII), enforces field citation and numeric groundedness, and supports synchronous and SSE streaming queries.

---

## Database Schema & Migrations

Managed via Alembic (`backend/alembic/versions/`):
- `0001_initial_schema`: `datasets`, `experiment_runs`, `jobs`, `ml_models`, `analyst_messages`
- `0002_ml_model_metadata`: `ml_models` schema/metrics/config metadata
- `0003_bandit_events`: `bandit_events` per-pull trajectory storage
- `0004_dataset_csv_bytes`: gzipped CSV persistence (`raw_csv_gzip`)
- `0005_rate_limit_events`: PostgreSQL-backed sliding-window `rate_limit_events`
- `0006_workspace_sessions`: server-issued `workspace_sessions` with hashed HMAC tokens

---

## API Endpoints

All workspace endpoints (except `GET /health`, `GET /datasets/samples`, and `POST /sessions`) require a server-issued `X-LiftLab-Session` token.

- **Health & Sessions**: `GET /health`, `POST /sessions`, `GET /sessions/current`, `POST /sessions/refresh`
- **Datasets**: `GET /datasets/samples`, `POST /datasets/samples/{sample_key}/load`, `POST /datasets/upload`, `GET /datasets`, `GET /datasets/{dataset_id}`
- **Predictive ML**: `POST /ml/validate`, `POST /ml/train`, `GET /ml/runs/{run_id}`, `GET /ml/models`, `GET /ml/models/{model_id}`, `POST /ml/predict`, `POST /ml/predict/csv`
- **Jobs**: `POST /jobs`, `GET /jobs`, `GET /jobs/{job_id}`
- **Experiments & History**: `POST /experiments/ab-test`, `POST /experiments/sequential`, `POST /experiments/bandit`, `GET /experiments/bandit/{run_id}/events`, `GET /experiments/history`, `GET /experiments/runs/{run_id}`
- **AI Analyst**: `GET /analyst/runs`, `GET /analyst/suggestions/{run_id}`, `GET /analyst/history/{run_id}`, `POST /analyst/query`, `POST /analyst/stream`

---

## Native Local Setup

### 1. Prerequisites
- Python **3.11** or **3.12**
- Node.js **18+** & npm
- PostgreSQL **16** running natively

### 2. Configure Environment
```bash
cp .env.example .env
# Edit .env with your PostgreSQL DATABASE_URL and optional GROQ_API_KEY
```

### 3. Install Dependencies
```bash
cd backend
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cd ../frontend
npm install
```

### 4. Quick Start (All Native Processes)
```bash
./scripts/start_dev.sh
```
Verifies PostgreSQL connectivity, runs `alembic upgrade head`, and starts Uvicorn (`http://127.0.0.1:8000`), the Python background worker, and Vite (`http://127.0.0.1:5173`).

### 5. Manual Multi-Terminal Startup
- **Backend (Uvicorn):** `cd backend && source .venv/bin/activate && alembic upgrade head && uvicorn app.main:app --reload --host 127.0.0.1 --port 8000`
- **Worker (Python):** `cd backend && source .venv/bin/activate && python -m app.worker`
- **Frontend (Vite):** `cd frontend && npm run dev`

---

## Native Production Deployment

1. Configure `.env` with `APP_ENV=production`, a strong `SESSION_SECRET_KEY`, production `DATABASE_URL`, `CORS_ORIGINS`, `GROQ_API_KEY`, and `GROQ_MODEL=openai/gpt-oss-120b`.
2. Build the frontend bundle:
   ```bash
   VITE_API_BASE_URL="https://your-api-domain" npm --prefix frontend run build
   ```
   Serve `frontend/dist` via Nginx, Caddy, or a CDN and proxy API routes to Uvicorn.
3. Run migrations and start Uvicorn + the Python worker:
   ```bash
   ./scripts/start_prod.sh
   ```
   Or use the root `Procfile` (`release`, `web`, `worker`).

---

## Deploying to Render + Vercel

The default setup is one free Render web service (API with embedded worker), a Neon PostgreSQL database, and a Vercel frontend.

**1. Backend on Render**
1. Push the repository to GitHub, then in Render choose **New > Blueprint** and select it. Render reads `render.yaml`.
2. Enter the prompted values:
   - `DATABASE_URL`: your Neon connection string.
   - `GROQ_API_KEY`: your Groq key. Leave blank to use the built-in fallback analyst.
   - `CORS_ORIGINS`: your Vercel URL. Use `http://localhost:5173` until you have it.
3. Migrations run automatically on every start. Check `https://<your-service>.onrender.com/health` shows `"status":"ok"`.

**2. Frontend on Vercel**
1. Import the repository and set **Root Directory** to `frontend`.
2. Add the environment variable `VITE_API_BASE_URL` = `https://<your-service>.onrender.com`, then deploy.

**3. Connect them**
Set `CORS_ORIGINS` on Render to your exact Vercel URL (comma-separate several) and save to redeploy. Preview deployments have different URLs and are blocked unless you add them.

**Limits of the free setup**

`render.yaml` uses only free resources and sets these limits so the API and ML training fit in one 512 MB service. They apply on Render only; local runs are unlimited.

| Setting | Value | Effect |
|---|---|---|
| `EMBEDDED_WORKER` | `1` | Jobs run on a thread inside the API process, so the ML libraries load once |
| `ML_MAX_TRAINING_ROWS` | `8000` | Larger datasets train on a stratified sample; the result shows a warning |
| `ML_LEAN_MODELS` | `1` | "Auto" compares Logistic Regression, XGBoost, HistGradientBoosting, LightGBM and their ensemble. Other models can still be chosen explicitly |
| `ML_MAX_PREDICTION_ROWS` | `10000` | Larger prediction files must be split |
| `MAX_UPLOAD_MB` | `5` | Maximum CSV size |

Free services sleep when idle (the first request can take about a minute) and have little CPU, so training takes minutes. Prefer "fast" mode.

---

## Testing

```bash
# Backend unit, statistical, security, and integration tests
cd backend && .venv/bin/pytest -v

# Frontend unit tests and production build
npm --prefix frontend run test -- --run
npm --prefix frontend run build
```
