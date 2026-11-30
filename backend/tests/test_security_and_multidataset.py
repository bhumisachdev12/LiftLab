from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from app.db.models import Dataset, ExperimentRun
from app.worker import process_one_job


def test_session_id_path_traversal_rejected(
    client: TestClient, session_headers
) -> None:
    from app.core.errors import ValidationError
    from app.services.dataset_service import validate_session_id

    for bad_id in ("../../etc", "../bad/session", "a/b"):
        with pytest.raises(ValidationError) as exc_info:
            validate_session_id(bad_id)
        assert exc_info.value.code == "INVALID_SESSION_ID"

    # Attempting to pass a traversal session_id against an authenticated session is also rejected
    headers = session_headers("sess_valid")
    resp = client.post(
        "/datasets/upload",
        data={"session_id": "../../etc", "study_design": "observational"},
        files={"file": ("evil.csv", b"a,b\n1,0\n2,1\n", "text/csv")},
        headers=headers,
    )
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "INVALID_SESSION_ID"


def test_cross_session_isolation_enforced(
    client: TestClient, db_session_factory: sessionmaker, session_headers
) -> None:
    owner_headers = session_headers("sess_owner")
    intruder_headers = session_headers("sess_intruder")

    # Upload randomized dataset under sess_owner
    ds_resp = client.post(
        "/datasets/samples/synthetic_ab_marketing/load",
        params={"session_id": "sess_owner"},
        headers=owner_headers,
    )
    assert ds_resp.status_code == 201
    ds_id = ds_resp.json()["id"]

    # Another session cannot access GET /datasets/{dataset_id}
    assert client.get(f"/datasets/{ds_id}", headers=owner_headers).status_code == 200
    ds_denied = client.get(f"/datasets/{ds_id}", headers=intruder_headers)
    assert ds_denied.status_code == 403
    assert ds_denied.json()["error"]["code"] == "SESSION_ACCESS_DENIED"

    # Another session cannot launch ML validate/train, A/B, Sequential, or Bandit on sess_owner's dataset
    for endpoint, payload in [
        ("/ml/validate", {"dataset_id": ds_id, "target_column": "converted"}),
        ("/ml/train", {"session_id": "sess_intruder", "dataset_id": ds_id, "target_column": "converted"}),
        ("/experiments/ab-test", {"session_id": "sess_intruder", "dataset_id": ds_id}),
        ("/experiments/sequential", {"session_id": "sess_intruder", "dataset_id": ds_id}),
        ("/experiments/bandit", {"session_id": "sess_intruder", "dataset_id": ds_id}),
    ]:
        r = client.post(endpoint, json=payload, headers=intruder_headers)
        assert r.status_code == 403, f"{endpoint} returned {r.status_code}: {r.text}"
        assert r.json()["error"]["code"] == "SESSION_ACCESS_DENIED"

    # Owner creates an ML job, completed ML model, ExperimentRuns (ab_test & bandit)
    ml_train = client.post(
        "/ml/train",
        json={
            "session_id": "sess_owner",
            "dataset_id": ds_id,
            "target_column": "converted",
            "drop_columns": ["revenue", "refunded", "cancelled"],
            "training_mode": "fast",
        },
        headers=owner_headers,
    )
    assert ml_train.status_code == 202, ml_train.text
    job_id = ml_train.json()["job_id"]
    ml_run_id = ml_train.json()["run_id"]
    with db_session_factory() as wdb:
        assert process_one_job(db=wdb, worker_id="sec-w1") is True

    # Cross-session blocked on GET /jobs/{job_id}
    job_ok = client.get(f"/jobs/{job_id}", headers=owner_headers)
    assert job_ok.status_code == 200
    model_id = job_ok.json()["result_json"]["model_id"]
    job_denied = client.get(f"/jobs/{job_id}", headers=intruder_headers)
    assert job_denied.status_code == 403
    assert job_denied.json()["error"]["code"] == "SESSION_ACCESS_DENIED"

    # Cross-session blocked on GET /ml/models/{model_id}, POST /ml/predict, POST /ml/predict/csv
    assert client.get(f"/ml/models/{model_id}", headers=owner_headers).status_code == 200
    model_denied = client.get(f"/ml/models/{model_id}", headers=intruder_headers)
    assert model_denied.status_code == 403
    assert model_denied.json()["error"]["code"] == "SESSION_ACCESS_DENIED"

    pred_denied = client.post(
        "/ml/predict",
        json={"model_id": model_id, "rows": [{"pre_experiment_score": 10.0}]},
        headers=intruder_headers,
    )
    assert pred_denied.status_code == 403
    assert pred_denied.json()["error"]["code"] == "SESSION_ACCESS_DENIED"

    pred_csv_denied = client.post(
        "/ml/predict/csv",
        data={"model_id": model_id},
        files={"file": ("pred.csv", b"pre_experiment_score\n10.0\n", "text/csv")},
        headers=intruder_headers,
    )
    assert pred_csv_denied.status_code == 403
    assert pred_csv_denied.json()["error"]["code"] == "SESSION_ACCESS_DENIED"

    # Analyst & Bandit & Experiment runs ownership
    with db_session_factory() as db:
        ab_run = ExperimentRun(
            session_id="sess_owner",
            engine_type="ab_test",
            status="completed",
            config_json={"alpha": 0.05},
            result_json={"decision": {"verdict": "INCONCLUSIVE"}},
        )
        bandit_run = ExperimentRun(
            session_id="sess_owner",
            engine_type="bandit",
            status="completed",
            config_json={"algorithm": "thompson_sampling"},
            result_json={"framing": "traffic_optimization", "algorithms": {}},
        )
        db.add_all([ab_run, bandit_run])
        db.commit()
        db.refresh(ab_run)
        db.refresh(bandit_run)
        run_id = str(ab_run.id)
        bandit_run_id = str(bandit_run.id)

    for url in ("/analyst/query", "/analyst/stream"):
        r_an = client.post(
            url,
            json={"run_id": run_id, "session_id": "sess_intruder", "mode": "plain"},
            headers=intruder_headers,
        )
        assert r_an.status_code == 403
        assert r_an.json()["error"]["code"] == "SESSION_ACCESS_DENIED"

    # Cross-session blocked on GET /experiments/runs/{run_id}, GET /ml/runs/{ml_run_id}, and GET /experiments/bandit/{id}/events
    assert client.get(f"/experiments/runs/{run_id}", headers=owner_headers).status_code == 200
    exp_denied = client.get(f"/experiments/runs/{run_id}", headers=intruder_headers)
    assert exp_denied.status_code == 403
    assert exp_denied.json()["error"]["code"] == "SESSION_ACCESS_DENIED"

    assert client.get(f"/ml/runs/{ml_run_id}", headers=owner_headers).status_code == 200
    ml_denied = client.get(f"/ml/runs/{ml_run_id}", headers=intruder_headers)
    assert ml_denied.status_code == 403
    assert ml_denied.json()["error"]["code"] == "SESSION_ACCESS_DENIED"

    bandit_denied = client.get(f"/experiments/bandit/{bandit_run_id}/events", headers=intruder_headers)
    assert bandit_denied.status_code == 403
    assert bandit_denied.json()["error"]["code"] == "SESSION_ACCESS_DENIED"

    # Token-vs-payload mismatch also denied even if intruder attempts spoofing session_id param
    spoof_denied = client.get(
        f"/experiments/runs/{run_id}",
        params={"session_id": "sess_owner"},
        headers=intruder_headers,
    )
    assert spoof_denied.status_code == 403
    assert spoof_denied.json()["error"]["code"] == "SESSION_ACCESS_DENIED"


def test_server_session_auth_rejects_missing_forged_and_expired_tokens(
    client: TestClient,
    db_session_factory: sessionmaker,
) -> None:
    from datetime import datetime, timedelta, timezone
    from app.db.models import WorkspaceSession

    # Mint session via server API -> returns session_token + sets HttpOnly cookie
    created = client.post("/sessions")
    assert created.status_code == 201, created.text
    body = created.json()
    assert body["session_id"].startswith("ll_")
    token = body["session_token"]
    assert "." in token

    # Verify authenticated GET /sessions/current with header
    cur = client.get("/sessions/current", headers={"X-LiftLab-Session": token})
    assert cur.status_code == 200
    assert cur.json()["session_id"] == body["session_id"]

    # Unauthenticated client without token/cookie MUST receive 401 across protected endpoints
    raw_client = TestClient(client.app)
    for method, url in [
        ("GET", "/sessions/current"),
        ("GET", "/datasets"),
        ("GET", f"/datasets/{body['session_id']}"),
        ("GET", "/ml/models"),
        ("GET", "/experiments/history"),
        ("GET", "/analyst/runs"),
    ]:
        resp = raw_client.request(method, url)
        assert resp.status_code == 401, f"{method} {url} -> {resp.status_code}: {resp.text}"
        assert resp.json()["error"]["code"] == "SESSION_TOKEN_MISSING"

    # Forged / tampered token MUST fail with 401 INVALID_SESSION_TOKEN
    bad_token = token[:-4] + ("0000" if not token.endswith("0000") else "1111")
    forged = raw_client.get("/datasets", headers={"X-LiftLab-Session": bad_token})
    assert forged.status_code == 401
    assert forged.json()["error"]["code"] == "INVALID_SESSION_TOKEN"

    # Expired WorkspaceSession row in DB MUST reject even with a validly signed token
    with db_session_factory() as db:
        ws = db.get(WorkspaceSession, body["session_id"])
        assert ws is not None
        ws.expires_at = datetime.now(timezone.utc) - timedelta(minutes=5)
        db.commit()

    expired = raw_client.get("/sessions/current", headers={"X-LiftLab-Session": token})
    assert expired.status_code == 401
    assert expired.json()["error"]["code"] == "SESSION_EXPIRED"


def test_worker_loads_compressed_csv_fallback_when_local_file_missing(
    client: TestClient, db_session_factory: sessionmaker, session_headers
) -> None:
    headers = session_headers("sess_gz")
    ds_resp = client.post(
        "/datasets/samples/synthetic_ab_marketing/load",
        params={"session_id": "sess_gz"},
        headers=headers,
    )
    ds_id = ds_resp.json()["id"]

    # Delete local file on API disk to simulate separate worker container without shared volume
    with db_session_factory() as db:
        ds_row = db.get(Dataset, ds_id if isinstance(ds_id, type(db.get)) else __import__("uuid").UUID(ds_id))
        assert ds_row is not None and ds_row.storage_path
        Path(ds_row.storage_path).unlink(missing_ok=True)
        assert not Path(ds_row.storage_path).exists()

    enq = client.post(
        "/experiments/ab-test",
        json={"session_id": "sess_gz", "dataset_id": ds_id},
        headers=headers,
    )
    assert enq.status_code == 202
    job_id = enq.json()["job_id"]

    with db_session_factory() as worker_db:
        assert process_one_job(db=worker_db, worker_id="isolated-container-worker") is True

    job = client.get(f"/jobs/{job_id}", headers=headers).json()
    assert job["status"] == "completed"


def test_third_distinct_ml_dataset_boolean_target_negative_floats_and_missingness(
    client: TestClient, db_session_factory: sessionmaker, session_headers
) -> None:
    """Validate dataset-agnostic ML on a credit-risk dataset unrelated to UCI Bank Marketing."""
    headers = session_headers("ml_credit")
    rng = np.random.default_rng(314)
    n = 220
    debt_ratio = np.round(rng.normal(0.4, 0.25, size=n), 3)
    net_cashflow = np.round(rng.normal(200.0, 600.0, size=n), 2)  # includes negatives
    employment_type = rng.choice(["salaried", "contractor", "self_employed"], size=n)
    debt_ratio[rng.random(n) < 0.20] = np.nan

    logit = -1.6 + 2.2 * np.nan_to_num(debt_ratio, nan=0.4) - 0.002 * net_cashflow
    is_default = (rng.random(n) < (1.0 / (1.0 + np.exp(-logit)))).astype(bool)

    df = pd.DataFrame({
        "debt_ratio": debt_ratio,
        "net_cashflow": net_cashflow,
        "employment_type": employment_type,
        "defaulted": is_default,
    })

    up = client.post(
        "/datasets/upload",
        data={"session_id": "ml_credit", "study_design": "observational"},
        files={"file": ("credit_risk.csv", df.to_csv(index=False).encode("utf-8"), "text/csv")},
        headers=headers,
    )
    assert up.status_code == 201
    ds_id = up.json()["id"]

    tr = client.post(
        "/ml/train",
        json={
            "session_id": "ml_credit",
            "dataset_id": ds_id,
            "target_column": "defaulted",
            "training_mode": "fast",
        },
        headers=headers,
    )
    assert tr.status_code == 202, tr.text
    job_id = tr.json()["job_id"]

    with db_session_factory() as worker_db:
        assert process_one_job(db=worker_db, worker_id="ml-credit-w1") is True

    job = client.get(f"/jobs/{job_id}", headers=headers).json()
    assert job["status"] == "completed", job
    res = job["result_json"]
    assert res["target_mapping"]["1"] == "true"
    assert res["target_mapping"]["0"] == "false"
    model_id = res["model_id"]

    pred = client.post(
        "/ml/predict",
        json={
            "model_id": model_id,
            "rows": [
                {"debt_ratio": 0.95, "net_cashflow": -900.0, "employment_type": "contractor"},
                {"debt_ratio": None, "net_cashflow": 1400.0, "employment_type": "salaried"},
            ],
        },
        headers=headers,
    )
    assert pred.status_code == 200, pred.text
    preds = pred.json()["predictions"]
    assert len(preds) == 2
    assert preds[0]["probability"] > preds[1]["probability"]


def test_multiprocess_db_rate_limiter_upload_size_limits_and_env_secret_hygiene(
    client: TestClient,
    db_session_factory: sessionmaker,
    session_headers,
) -> None:
    headers = session_headers("sec_up")
    from app.analyst.rate_limiter import SlidingWindowRateLimiter
    from app.config import get_settings
    from app.core.errors import LLMRateLimitError

    # 1. Two independent rate limiter instances sharing the DB enforce shared quota
    limiter_proc_1 = SlidingWindowRateLimiter(max_requests=2, window_seconds=60)
    limiter_proc_2 = SlidingWindowRateLimiter(max_requests=2, window_seconds=60)
    with db_session_factory() as db1, db_session_factory() as db2:
        limiter_proc_1.check_and_consume("shared_sess", db=db1)
        limiter_proc_2.check_and_consume("shared_sess", db=db2)
        with pytest.raises(LLMRateLimitError) as exc_rl:
            limiter_proc_1.check_and_consume("shared_sess", db=db1)
        assert exc_rl.value.code == "LLM_RATE_LIMITED"

    # 2. Bounded upload size limit + null-byte filename check
    oversized = b"a,b\n" + (b"1,2\n" * (1024 * 1024))
    settings = get_settings()
    orig_max_mb = settings.max_upload_mb
    try:
        settings.max_upload_mb = 1
        too_big = client.post(
            "/datasets/upload",
            data={"session_id": "sec_up", "study_design": "observational"},
            files={"file": ("big.csv", oversized, "text/csv")},
            headers=headers,
        )
        assert too_big.status_code == 422
        assert too_big.json()["error"]["code"] == "FILE_TOO_LARGE"
    finally:
        settings.max_upload_mb = orig_max_mb

    # Unit-verify null-byte filename rejection directly (multipart clients strip raw NUL in headers)
    import asyncio
    from unittest.mock import AsyncMock, MagicMock
    from app.core.errors import ValidationError
    from app.services.dataset_service import read_bounded_upload

    bad_upload = MagicMock()
    bad_upload.filename = "evil\x00.csv"
    bad_upload.read = AsyncMock(return_value=b"a,b\n1,2\n")
    with pytest.raises(ValidationError) as exc_nul:
        asyncio.run(read_bounded_upload(bad_upload, max_bytes=1024 * 1024, max_mb=1))
    assert exc_nul.value.code == "INVALID_FILE_TYPE"

    bad_ext = client.post(
        "/datasets/upload",
        data={"session_id": "sec_up", "study_design": "observational"},
        files={"file": ("evil.exe", b"a,b\n1,2\n3,4\n", "application/octet-stream")},
        headers=headers,
    )
    assert bad_ext.status_code == 422
    assert bad_ext.json()["error"]["code"] == "INVALID_FILE_TYPE"

    # 3. .env.example must not ship hardcoded live Groq credentials
    env_example = Path(__file__).resolve().parents[2] / ".env.example"
    if env_example.exists():
        content = env_example.read_text(encoding="utf-8")
        assert "GROQ_API_KEY=gsk_" not in content


def test_public_demo_ip_rate_limiting_and_trusted_proxy_headers(
    client: TestClient, session_headers, test_settings, db_session_factory, monkeypatch
) -> None:
    from types import SimpleNamespace
    from app.analyst.rate_limiter import extract_client_ip

    # 1. Untrusted peer cannot spoof X-Forwarded-For
    monkeypatch.setattr(test_settings, "trusted_proxy_ips", ["10.0.0.1"])
    untrusted_req = SimpleNamespace(
        client=SimpleNamespace(host="198.51.100.7"),
        headers={"x-forwarded-for": "1.2.3.4"},
    )
    assert extract_client_ip(untrusted_req, test_settings) == "198.51.100.7"

    # Trusted proxy resolves right-most non-proxy IP from X-Forwarded-For
    trusted_req = SimpleNamespace(
        client=SimpleNamespace(host="10.0.0.1"),
        headers={"x-forwarded-for": "203.0.113.5, 10.0.0.1"},
    )
    assert extract_client_ip(trusted_req, test_settings) == "203.0.113.5"

    # Configured client IP header is honored from trusted proxies only
    monkeypatch.setattr(test_settings, "client_ip_header", "cf-connecting-ip")
    trusted_req.headers["cf-connecting-ip"] = "203.0.113.99"
    untrusted_req.headers["cf-connecting-ip"] = "203.0.113.99"
    assert extract_client_ip(trusted_req, test_settings) == "203.0.113.99"
    assert extract_client_ip(untrusted_req, test_settings) == "198.51.100.7"
    monkeypatch.setattr(test_settings, "client_ip_header", "")

    # 2. IP rate limiting on POST /sessions
    monkeypatch.setattr(test_settings, "session_create_rate_limit_requests", 2)
    monkeypatch.setattr(test_settings, "session_create_rate_limit_window_seconds", 60)
    assert client.post("/sessions").status_code == 201
    assert client.post("/sessions").status_code == 201
    rl_sess = client.post("/sessions")
    assert rl_sess.status_code == 429
    assert rl_sess.json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"

    # 3. IP rate limiting on POST /datasets/upload
    monkeypatch.setattr(test_settings, "upload_rate_limit_requests", 1)
    monkeypatch.setattr(test_settings, "upload_rate_limit_window_seconds", 60)
    hdrs = session_headers("ip_rl_up")
    csv_ok = b"x,y\n1,0\n2,1\n"
    up1 = client.post(
        "/datasets/upload",
        data={"session_id": "ip_rl_up", "study_design": "observational"},
        files={"file": ("a.csv", csv_ok, "text/csv")},
        headers=hdrs,
    )
    assert up1.status_code == 201
    ds_id = up1.json()["id"]
    up2 = client.post(
        "/datasets/upload",
        data={"session_id": "ip_rl_up", "study_design": "observational"},
        files={"file": ("b.csv", csv_ok, "text/csv")},
        headers=hdrs,
    )
    assert up2.status_code == 429
    assert up2.json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"

    # 4. IP rate limiting on POST /ml/train
    monkeypatch.setattr(test_settings, "ml_train_rate_limit_requests", 1)
    monkeypatch.setattr(test_settings, "ml_train_rate_limit_window_seconds", 60)
    # Use a minimal valid ML dataset (>= 20 rows, >= 4 minority)
    ml_rows = "x,y\n" + "\n".join(f"{i},{1 if i % 4 == 0 else 0}" for i in range(24)) + "\n"
    monkeypatch.setattr(test_settings, "upload_rate_limit_requests", 10)
    up_ml = client.post(
        "/datasets/upload",
        data={"session_id": "ip_rl_up", "study_design": "observational"},
        files={"file": ("ml.csv", ml_rows.encode("utf-8"), "text/csv")},
        headers=hdrs,
    )
    assert up_ml.status_code == 201
    ml_ds_id = up_ml.json()["id"]
    tr1 = client.post(
        "/ml/train",
        json={"session_id": "ip_rl_up", "dataset_id": ml_ds_id, "target_column": "y", "training_mode": "fast"},
        headers=hdrs,
    )
    assert tr1.status_code == 202
    tr2 = client.post(
        "/ml/train",
        json={"session_id": "ip_rl_up", "dataset_id": ml_ds_id, "target_column": "y", "training_mode": "fast"},
        headers=hdrs,
    )
    assert tr2.status_code == 429
    assert tr2.json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"
    assert ds_id != ml_ds_id

    # 5. Analyst IP rate limiting blocks session-minting bypass across different sessions
    from app.db.models import ExperimentRun
    from app.worker import process_one_job

    with db_session_factory() as wdb:
        assert process_one_job(db=wdb, worker_id="w-rl") is True
    hist = client.get("/experiments/history", headers=hdrs)
    assert hist.status_code == 200
    assert len(hist.json()) >= 1
    assert hist.json()[0]["headline"]
    assert hist.json()[0]["summary"] is not None
    run_id = hist.json()[0]["id"]

    monkeypatch.setattr(test_settings, "analyst_ip_rate_limit_requests", 1)
    monkeypatch.setattr(test_settings, "analyst_ip_rate_limit_window_seconds", 60)
    q1 = client.post(
        "/analyst/query",
        json={"session_id": "ip_rl_up", "run_id": run_id, "mode": "business", "question": "Summarize"},
        headers=hdrs,
    )
    assert q1.status_code == 200
    # Mint a second session from the same IP; analyst IP limit still blocks it
    hdrs2 = session_headers("ip_rl_up_2")
    with db_session_factory() as sdb:
        sdb.add(
            ExperimentRun(
                session_id="ip_rl_up_2",
                engine_type="ab_test",
                status="completed",
                config_json={},
                result_json={
                    "dataset": "demo",
                    "decision": {"verdict": "SHIP"},
                    "primary_metrics": {"lift": {"absolute_lift_pp": 2.0}, "hypothesis_test": {"p_value": 0.01}},
                },
            )
        )
        sdb.commit()
        run2 = sdb.query(ExperimentRun).filter_by(session_id="ip_rl_up_2").first()
        run2_id = str(run2.id)
    q2 = client.post(
        "/analyst/query",
        json={"session_id": "ip_rl_up_2", "run_id": run2_id, "mode": "business", "question": "Summarize"},
        headers=hdrs2,
    )
    assert q2.status_code == 429
    assert q2.json()["error"]["code"] == "LLM_RATE_LIMITED"

