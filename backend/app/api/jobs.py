from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.errors import SessionAccessDeniedError, ValidationError
from app.db.models import Job
from app.db.session import get_db
from app.schemas.job import JobCreateRequest, JobResponse, JobStatus
from app.services.job_queue import enqueue_job, get_job_or_404
from app.services.session_service import assert_session_matches, require_verified_session

router = APIRouter(prefix="/jobs", tags=["jobs"])

ALLOWED_ENQUEUE_TYPES = {"foundation_check"}


def _to_job_response(job: Job) -> JobResponse:
    return JobResponse(
        id=job.id,
        session_id=job.session_id,
        experiment_run_id=job.experiment_run_id,
        job_type=job.job_type,
        training_mode=job.training_mode,
        status=JobStatus(job.status),
        progress_pct=job.progress_pct,
        progress_stage=job.progress_stage,
        attempts=job.attempts,
        max_attempts=job.max_attempts,
        run_at=job.run_at,
        locked_by=job.locked_by,
        last_error=job.last_error,
        result_json=job.result_json,
        created_at=job.created_at,
        updated_at=job.updated_at,
        completed_at=job.completed_at,
    )


@router.post("", response_model=JobResponse, status_code=201)
def create_job(
    request: JobCreateRequest,
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
) -> JobResponse:
    assert_session_matches(verified_session_id, request.session_id, module="worker")
    if request.job_type not in ALLOWED_ENQUEUE_TYPES:
        raise ValidationError(
            message=f"Unsupported foundation job_type='{request.job_type}'.",
            module="worker",
            code="UNSUPPORTED_JOB_TYPE",
            details={"allowed_types": sorted(ALLOWED_ENQUEUE_TYPES)},
        )
    job = enqueue_job(
        db=db,
        session_id=verified_session_id,
        job_type=request.job_type,
        payload=request.payload,
        training_mode=request.training_mode.value if request.training_mode else None,
        max_attempts=request.max_attempts,
    )
    return _to_job_response(job)


@router.get("", response_model=list[JobResponse])
def list_jobs(
    session_id: Optional[str] = Query(default=None, min_length=1, max_length=64),
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
) -> list[JobResponse]:
    assert_session_matches(verified_session_id, session_id, module="worker")
    rows = (
        db.execute(
            select(Job)
            .where(Job.session_id == verified_session_id)
            .order_by(Job.created_at.desc())
            .limit(25)
        )
        .scalars()
        .all()
    )
    return [_to_job_response(row) for row in rows]


@router.get("/{job_id}", response_model=JobResponse)
def get_job(
    job_id: UUID,
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
) -> JobResponse:
    job = get_job_or_404(db, job_id)
    if job.session_id != verified_session_id:
        raise SessionAccessDeniedError(
            message="Job does not belong to the active session.",
            module="worker",
        )
    return _to_job_response(job)
