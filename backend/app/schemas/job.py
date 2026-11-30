from datetime import datetime
from enum import Enum
from typing import Any, Optional
from uuid import UUID

from pydantic import BaseModel, Field


class TrainingMode(str, Enum):
    FAST = "fast"
    FULL = "full"


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    RETRY_SCHEDULED = "retry_scheduled"
    COMPLETED = "completed"
    FAILED = "failed"


class JobCreateRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=64)
    job_type: str = Field(default="foundation_check", min_length=1, max_length=64)
    training_mode: Optional[TrainingMode] = None
    payload: dict[str, Any] = Field(default_factory=dict)
    max_attempts: int = Field(default=3, ge=1, le=10)


class JobResponse(BaseModel):
    id: UUID
    session_id: str
    experiment_run_id: Optional[UUID] = None
    job_type: str
    training_mode: Optional[str] = None
    status: JobStatus
    progress_pct: int
    progress_stage: str
    attempts: int
    max_attempts: int
    run_at: datetime
    locked_by: Optional[str] = None
    last_error: Optional[str] = None
    result_json: Optional[dict[str, Any]] = None
    created_at: datetime
    updated_at: datetime
    completed_at: Optional[datetime] = None
