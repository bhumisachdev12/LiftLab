from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from uuid import uuid4

from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.db.models import Dataset, ExperimentRun, Job, MLModel, RateLimitEvent, WorkspaceSession
from app.schemas.dataset import StudyDesign
from app.services.dataset_service import ingest_uploaded_csv
from app.services.lifecycle_service import cleanup_expired_resources
from app.services.session_service import create_workspace_session


def test_cleanup_expired_resources_preserves_active_jobs_samples_and_history_and_is_idempotent(
    db_session_factory: sessionmaker,
    test_settings: Settings,
) -> None:
    now = datetime.now(timezone.utc)
    expired_ts = now - timedelta(hours=test_settings.session_ttl_hours + 2)
    future_ts = now + timedelta(hours=12)

    samples_dir = test_settings.upload_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    sample_fixture = samples_dir / "synthetic_ab_marketing.csv"
    sample_fixture.write_text("user_id,group,converted\n1,control,0\n2,treatment,1\n", encoding="utf-8")

    # Orphan temporary file older than TTL + fresh orphan newer than TTL
    orphan_old_dir = test_settings.upload_dir / "orphan_sess"
    orphan_old_dir.mkdir(parents=True, exist_ok=True)
    orphan_old = orphan_old_dir / "stale.csv"
    orphan_old.write_text("x\n1\n", encoding="utf-8")
    old_mtime = expired_ts.timestamp()
    os.utime(orphan_old, (old_mtime, old_mtime))

    orphan_fresh_dir = test_settings.upload_dir / "fresh_orphan_sess"
    orphan_fresh_dir.mkdir(parents=True, exist_ok=True)
    orphan_fresh = orphan_fresh_dir / "fresh.csv"
    orphan_fresh.write_text("x\n1\n", encoding="utf-8")

    with db_session_factory() as db:
        _, _, ws_expired = create_workspace_session(db, test_settings, session_id="sess_expired")
        ws_expired.expires_at = expired_ts

        _, _, ws_active_job = create_workspace_session(db, test_settings, session_id="sess_active_job")
        ws_active_job.expires_at = expired_ts

        _, _, ws_fresh = create_workspace_session(db, test_settings, session_id="sess_fresh")
        ws_fresh.expires_at = future_ts
        db.commit()

        ds_expired = ingest_uploaded_csv(
            db=db,
            settings=test_settings,
            raw_bytes=b"a,b\n1,0\n2,1\n",
            filename="expired.csv",
            session_id="sess_expired",
            study_design=StudyDesign.OBSERVATIONAL,
        )
        ds_expired.expires_at = expired_ts

        ds_active = ingest_uploaded_csv(
            db=db,
            settings=test_settings,
            raw_bytes=b"a,b\n1,0\n2,1\n",
            filename="active.csv",
            session_id="sess_active_job",
            study_design=StudyDesign.OBSERVATIONAL,
        )
        ds_active.expires_at = expired_ts

        ds_fresh = ingest_uploaded_csv(
            db=db,
            settings=test_settings,
            raw_bytes=b"a,b\n1,0\n2,1\n",
            filename="fresh.csv",
            session_id="sess_fresh",
            study_design=StudyDesign.OBSERVATIONAL,
        )
        ds_fresh.expires_at = future_ts

        # Historical completed ExperimentRun & MLModel referencing ds_expired
        completed_run = ExperimentRun(
            session_id="sess_expired",
            dataset_id=ds_expired.id,
            engine_type="ml",
            status="completed",
            config_json={"target_column": "b"},
            result_json={"selected_model_details": {"metrics": {"accuracy": 0.9}}},
        )
        db.add(completed_run)
        db.flush()

        saved_model = MLModel(
            id=uuid4(),
            session_id="sess_expired",
            dataset_id=ds_expired.id,
            run_id=completed_run.id,
            model_name="LogisticRegression",
            threshold=0.5,
            feature_schema={"feature_columns": ["a"], "target_column": "b"},
            target_mapping={"0": "0", "1": "1"},
            training_config={"training_mode": "fast"},
            evaluation_metrics={"accuracy": 0.9},
            artifact_bytes=b"dummy",
            artifact_size_bytes=5,
        )
        db.add(saved_model)

        # Active queued job pointing at ds_active must prevent cleanup of ds_active & sess_active_job
        active_job = Job(
            session_id="sess_active_job",
            job_type="ml_train",
            status="running",
            payload_json={"dataset_id": str(ds_active.id)},
        )
        db.add(active_job)

        # Stale vs fresh rate-limit events
        stale_rl = RateLimitEvent(
            rate_key="sess_expired",
            created_at=now - timedelta(hours=2),
        )
        fresh_rl = RateLimitEvent(rate_key="sess_fresh", created_at=now)
        db.add_all([stale_rl, fresh_rl])
        db.commit()

        expired_path = Path(ds_expired.storage_path)
        active_path = Path(ds_active.storage_path)
        fresh_path = Path(ds_fresh.storage_path)
        expired_ds_id = ds_expired.id
        active_ds_id = ds_active.id
        fresh_ds_id = ds_fresh.id
        run_id = completed_run.id
        model_id = saved_model.id

    with db_session_factory() as db:
        summary1 = cleanup_expired_resources(db=db, settings=test_settings, now=now)

    assert summary1["datasets_deleted"] == 1
    assert summary1["files_deleted"] >= 1
    assert summary1["orphans_deleted"] == 1
    assert summary1["sessions_deleted"] == 1
    assert summary1["rate_limits_deleted"] == 1

    # Verify filesystem state
    assert not expired_path.exists()
    assert not orphan_old.exists()
    assert orphan_fresh.exists()
    assert sample_fixture.exists()
    assert active_path.exists()
    assert fresh_path.exists()

    # Verify DB state: expired dataset gone, active & fresh kept, historical run/model preserved cleanly
    with db_session_factory() as db:
        assert db.get(Dataset, expired_ds_id) is None
        assert db.get(Dataset, active_ds_id) is not None
        assert db.get(Dataset, fresh_ds_id) is not None
        assert db.get(WorkspaceSession, "sess_expired") is None
        assert db.get(WorkspaceSession, "sess_active_job") is not None
        assert db.get(WorkspaceSession, "sess_fresh") is not None

        preserved_run = db.get(ExperimentRun, run_id)
        assert preserved_run is not None
        assert preserved_run.dataset_id is None

        preserved_model = db.get(MLModel, model_id)
        assert preserved_model is not None
        assert preserved_model.dataset_id is None

    # Repeatability / idempotency check
    with db_session_factory() as db:
        summary2 = cleanup_expired_resources(db=db, settings=test_settings, now=now)
    assert summary2["datasets_deleted"] == 0
    assert summary2["files_deleted"] == 0
    assert summary2["orphans_deleted"] == 0
    assert summary2["sessions_deleted"] == 0
    assert summary2["rate_limits_deleted"] == 0
