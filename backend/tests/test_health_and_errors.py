from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.core.errors import StudyDesignMismatchError
from app.services.dataset_service import assert_study_design_allowed, ingest_uploaded_csv
from app.schemas.dataset import StudyDesign


def test_health_endpoint_does_not_leak_api_key(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["llm_provider"] == "groq"
    assert body["llm_configured"] is True
    assert "gsk_super_secret" not in resp.text
    for key in ("foundation", "ml", "ab_testing", "sequential", "bandits"):
        assert body["engines_ready"][key] == "ready"
    assert body["engines_ready"]["analyst"] in ("ready", "fallback")
    assert all("planned_phase" not in str(v) for v in body["engines_ready"].values())


def test_structured_404_error_format(client: TestClient, session_headers) -> None:
    resp = client.get(f"/datasets/{uuid4()}", headers=session_headers("s1"))
    assert resp.status_code == 404
    body = resp.json()
    assert "error" in body
    assert body["error"]["code"] == "DATASET_NOT_FOUND"
    assert body["error"]["module"] == "datasets"
    assert "message" in body["error"]


def test_structured_validation_error_format(client: TestClient, session_headers) -> None:
    resp = client.post(
        "/jobs",
        json={"session_id": "s1", "job_type": "invalid_type"},
        headers=session_headers("s1"),
    )
    assert resp.status_code == 422
    body = resp.json()
    assert body["error"]["code"] == "UNSUPPORTED_JOB_TYPE"
    assert body["error"]["module"] == "worker"


def test_observational_dataset_blocked_from_ab_and_bandit(
    db_session: Session, test_settings
) -> None:
    csv_bytes = b"age,balance,y\n35,1000,no\n42,2500,yes\n"
    ds = ingest_uploaded_csv(
        db=db_session,
        settings=test_settings,
        raw_bytes=csv_bytes,
        filename="obs.csv",
        session_id="sess_guardrail",
        study_design=StudyDesign.OBSERVATIONAL,
    )
    # Allowed for ML
    assert_study_design_allowed(ds, "ml")

    # Blocked for A/B, Sequential, and Bandit
    for forbidden_engine in ("ab_test", "sequential", "bandit"):
        with pytest.raises(StudyDesignMismatchError) as exc_info:
            assert_study_design_allowed(ds, forbidden_engine)
        assert exc_info.value.code == "STUDY_DESIGN_MISMATCH"


def test_database_url_normalization_for_render_postgres() -> None:
    from app.config import Settings
    from app.db.session import normalize_sqlalchemy_database_url

    assert (
        normalize_sqlalchemy_database_url("postgres://u:p@host:5432/db")
        == "postgresql+psycopg://u:p@host:5432/db"
    )
    assert (
        normalize_sqlalchemy_database_url("postgresql://u:p@host:5432/db")
        == "postgresql+psycopg://u:p@host:5432/db"
    )
    assert (
        Settings(database_url="postgres://u:p@host:5432/db").database_url
        == "postgresql+psycopg://u:p@host:5432/db"
    )
    assert normalize_sqlalchemy_database_url("sqlite:///:memory:") == "sqlite:///:memory:"
