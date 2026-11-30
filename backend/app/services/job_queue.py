from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from uuid import UUID

from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session

from app.core.errors import NotFoundError
from app.db.models import ExperimentRun, Job


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def enqueue_job(
    db: Session,
    session_id: str,
    job_type: str,
    payload: dict[str, Any],
    training_mode: Optional[str] = None,
    max_attempts: int = 3,
    experiment_run_id: Optional[UUID] = None,
) -> Job:
    job = Job(
        session_id=session_id,
        experiment_run_id=experiment_run_id,
        job_type=job_type,
        training_mode=training_mode,
        status="queued",
        progress_pct=0,
        progress_stage="queued",
        payload_json=payload,
        attempts=0,
        max_attempts=max_attempts,
        run_at=_utcnow(),
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


def get_job_or_404(db: Session, job_id: UUID) -> Job:
    job = db.get(Job, job_id)
    if job is None:
        raise NotFoundError(
            message=f"Job '{job_id}' not found.",
            module="worker",
            code="JOB_NOT_FOUND",
        )
    return job


def claim_next_job(
    db: Session,
    worker_id: str,
    lock_timeout_seconds: int = 600,
) -> Optional[Job]:
    """Claim the next eligible queued/retry_scheduled job (or reclaim expired locks)."""
    now = _utcnow()
    stale_cutoff = now - timedelta(seconds=lock_timeout_seconds)

    eligible_filter = or_(
        and_(Job.status.in_(["queued", "retry_scheduled"]), Job.run_at <= now),
        and_(Job.status == "running", Job.locked_at < stale_cutoff),
    )

    stmt = (
        select(Job)
        .where(eligible_filter)
        .order_by(Job.run_at.asc(), Job.created_at.asc())
        .limit(1)
    )

    dialect_name = db.bind.dialect.name if db.bind is not None else ""
    if dialect_name == "postgresql":
        stmt = stmt.with_for_update(skip_locked=True)

    while True:
        job = db.execute(stmt).scalar_one_or_none()
        if job is None:
            return None
        if job.status != "running" or job.attempts < job.max_attempts:
            break
        # The worker died (e.g. out of memory) on the final attempt: stop reclaiming it
        mark_job_failed(
            db,
            job.id,
            "Worker stopped unexpectedly while running this job (it may have run out of memory).",
        )

    job.status = "running"
    job.attempts = job.attempts + 1
    job.locked_at = now
    job.locked_by = worker_id
    job.progress_stage = "claimed"
    job.updated_at = now

    if job.experiment_run_id is not None:
        run = db.get(ExperimentRun, job.experiment_run_id)
        if run is not None:
            run.status = "running"

    db.commit()
    db.refresh(job)
    return job


def update_job_progress(
    db: Session,
    job_id: UUID,
    progress_pct: int,
    progress_stage: str,
) -> None:
    job = db.get(Job, job_id)
    if job is None:
        return
    job.progress_pct = max(0, min(100, int(progress_pct)))
    job.progress_stage = progress_stage[:128]
    job.updated_at = _utcnow()
    db.commit()


def mark_job_completed(
    db: Session,
    job_id: UUID,
    result_json: dict[str, Any],
    duration_ms: Optional[int] = None,
) -> Job:
    now = _utcnow()
    job = get_job_or_404(db, job_id)
    job.status = "completed"
    job.progress_pct = 100
    job.progress_stage = "completed"
    job.result_json = result_json
    job.locked_at = None
    job.locked_by = None
    job.last_error = None
    job.updated_at = now
    job.completed_at = now

    if job.experiment_run_id is not None:
        run = db.get(ExperimentRun, job.experiment_run_id)
        if run is not None:
            run.status = "completed"
            run.result_json = result_json
            run.duration_ms = duration_ms
            run.completed_at = now

    db.commit()
    db.refresh(job)
    return job


def mark_job_failed(
    db: Session,
    job_id: UUID,
    error_message: str,
    retry_base_seconds: int = 2,
) -> Job:
    now = _utcnow()
    job = get_job_or_404(db, job_id)
    job.last_error = error_message
    job.locked_at = None
    job.locked_by = None
    job.updated_at = now

    if job.attempts < job.max_attempts:
        backoff_seconds = retry_base_seconds * (2 ** max(0, job.attempts - 1))
        job.status = "retry_scheduled"
        job.progress_stage = f"retry_scheduled_attempt_{job.attempts + 1}"
        job.run_at = now + timedelta(seconds=backoff_seconds)
    else:
        job.status = "failed"
        job.progress_stage = "failed"
        job.completed_at = now
        if job.experiment_run_id is not None:
            run = db.get(ExperimentRun, job.experiment_run_id)
            if run is not None:
                run.status = "failed"
                run.error_json = {
                    "code": "WORKER_JOB_FAILED",
                    "message": error_message,
                    "attempts": job.attempts,
                }
                run.completed_at = now

    db.commit()
    db.refresh(job)
    return job
