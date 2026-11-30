from datetime import datetime, timedelta, timezone
import threading
import time
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings
from app.core.errors import ArtifactTooLargeError
from app.db.models import ExperimentRun, Job
from app.services.artifact_service import load_ml_model_bundle, save_ml_model
from app.services.job_queue import claim_next_job, enqueue_job
from app.worker import process_one_job


def test_worker_executes_job_with_progress_and_persistence(
    client: TestClient, db_session_factory: sessionmaker, session_headers
) -> None:
    headers = session_headers("sess_worker")
    create_resp = client.post(
        "/jobs",
        json={
            "session_id": "sess_worker",
            "job_type": "foundation_check",
            "training_mode": "fast",
            "payload": {"echo": "hello-liftlab"},
            "max_attempts": 3,
        },
        headers=headers,
    )
    assert create_resp.status_code == 201
    job_id = uuid.UUID(create_resp.json()["id"])
    assert create_resp.json()["status"] == "queued"

    with db_session_factory() as worker_db:
        processed = process_one_job(
            db=worker_db,
            worker_id="test-worker-1",
            retry_base_seconds=0,
        )
        assert processed is True

    get_resp = client.get(f"/jobs/{job_id}", headers=headers)
    assert get_resp.status_code == 200
    body = get_resp.json()
    assert body["status"] == "completed"
    assert body["progress_pct"] == 100
    assert body["attempts"] == 1
    assert body["result_json"]["echo"] == "hello-liftlab"


def test_worker_retries_transient_failure_then_succeeds(
    db_session_factory: sessionmaker,
) -> None:
    with db_session_factory() as db:
        job = enqueue_job(
            db=db,
            session_id="sess_retry",
            job_type="foundation_check",
            payload={"simulate_fail_until_attempt": 1, "echo": "recovered"},
            max_attempts=3,
        )
        job_id = job.id

    # Attempt 1 fails -> retry_scheduled
    with db_session_factory() as db:
        assert process_one_job(db=db, worker_id="w1", retry_base_seconds=0) is True
        j1 = db.get(Job, job_id)
        assert j1 is not None
        assert j1.status == "retry_scheduled"
        assert j1.attempts == 1
        assert "transient failure" in (j1.last_error or "")

    # Attempt 2 succeeds -> completed
    with db_session_factory() as db:
        assert process_one_job(db=db, worker_id="w1", retry_base_seconds=0) is True
        j2 = db.get(Job, job_id)
        assert j2 is not None
        assert j2.status == "completed"
        assert j2.attempts == 2
        assert j2.result_json == {
            "acknowledged": True,
            "attempt": 2,
            "echo": "recovered",
        }


def test_worker_exhausts_retries_and_marks_experiment_failed(
    db_session_factory: sessionmaker,
) -> None:
    with db_session_factory() as db:
        run = ExperimentRun(
            session_id="sess_fail",
            engine_type="ml",
            status="queued",
            config_json={"training_mode": "full"},
        )
        db.add(run)
        db.commit()
        db.refresh(run)
        run_id = run.id

        job = enqueue_job(
            db=db,
            session_id="sess_fail",
            job_type="foundation_check",
            payload={"simulate_fail_always": True},
            training_mode="full",
            max_attempts=2,
            experiment_run_id=run_id,
        )
        job_id = job.id

    # Attempt 1 -> retry_scheduled
    with db_session_factory() as db:
        process_one_job(db=db, worker_id="w1", retry_base_seconds=0)
    # Attempt 2 -> permanent failure
    with db_session_factory() as db:
        process_one_job(db=db, worker_id="w1", retry_base_seconds=0)
        j = db.get(Job, job_id)
        r = db.get(ExperimentRun, run_id)
        assert j is not None and j.status == "failed"
        assert j.attempts == 2
        assert r is not None and r.status == "failed"
        assert r.error_json is not None
        assert r.error_json["code"] == "WORKER_JOB_FAILED"


def test_ml_model_bytea_persistence_and_size_validation(
    db_session: Session, test_settings: Settings
) -> None:
    run = ExperimentRun(
        session_id="sess_artifact",
        engine_type="ml",
        status="completed",
        config_json={"target": "y"},
    )
    db_session.add(run)
    db_session.commit()
    db_session.refresh(run)

    saved = save_ml_model(
        db=db_session,
        settings=test_settings,
        run_id=run.id,
        model_name="Logistic Regression",
        threshold=0.71,
        feature_schema={"numeric": ["age"], "categorical": ["job"]},
        target_mapping={"0": "no", "1": "yes"},
        bundle={"threshold": 0.71, "feature_columns": ["age", "job"]},
    )
    loaded_row, loaded_bundle = load_ml_model_bundle(db_session, saved.id)
    assert loaded_row.threshold == 0.71
    assert loaded_bundle["feature_columns"] == ["age", "job"]

    # Size limit validation
    tiny_settings = Settings(
        database_url=test_settings.database_url,
        upload_dir=test_settings.upload_dir,
        max_model_artifact_mb=0,
    )
    with pytest.raises(ArtifactTooLargeError):
        save_ml_model(
            db=db_session,
            settings=tiny_settings,
            run_id=run.id,
            model_name="TooBig",
            threshold=0.5,
            feature_schema={},
            target_mapping={},
            bundle={"weights": [1, 2, 3]},
        )


def test_stale_job_out_of_attempts_fails_instead_of_being_reclaimed_forever(
    db_session: Session,
) -> None:
    stuck = enqueue_job(
        db=db_session, session_id="sess_oom", job_type="foundation_check", payload={}, max_attempts=1
    )
    stuck.status = "running"
    stuck.attempts = 1
    stuck.locked_at = datetime.now(timezone.utc) - timedelta(hours=1)
    db_session.commit()
    healthy = enqueue_job(
        db=db_session, session_id="sess_oom", job_type="foundation_check", payload={}
    )

    claimed = claim_next_job(db_session, worker_id="w1")

    assert claimed is not None and claimed.id == healthy.id
    db_session.refresh(stuck)
    assert stuck.status == "failed"
    assert "unexpectedly" in (stuck.last_error or "")


def test_cors_origins_trailing_slash_is_normalized() -> None:
    settings = Settings(cors_origins="https://liftlab.vercel.app/, http://localhost:5173")
    assert settings.cors_origins == ["https://liftlab.vercel.app", "http://localhost:5173"]


def test_embedded_worker_processes_jobs_and_stops(
    db_session_factory: sessionmaker, monkeypatch
) -> None:
    from app import worker

    monkeypatch.setattr(worker, "SessionLocal", db_session_factory)
    with db_session_factory() as db:
        job_id = enqueue_job(
            db=db, session_id="sess_embed", job_type="foundation_check", payload={"echo": "hi"}
        ).id

    with worker.embedded_worker():
        deadline = time.monotonic() + 10
        status = "queued"
        while status != "completed" and time.monotonic() < deadline:
            time.sleep(0.05)
            with db_session_factory() as db:
                status = db.get(Job, job_id).status

    assert status == "completed"
    assert not any(t.name == "liftlab-worker" for t in threading.enumerate())
