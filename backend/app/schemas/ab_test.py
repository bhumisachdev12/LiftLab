from enum import Enum
from typing import Any, Optional
from uuid import UUID

from pydantic import BaseModel, Field

from app.schemas.job import JobStatus


class ABTestRequest(BaseModel):
    session_id: Optional[str] = Field(default=None, min_length=1, max_length=64)
    dataset_id: UUID
    group_column: str = Field(default="group", min_length=1)
    control_label: str = Field(default="control", min_length=1)
    treatment_label: str = Field(default="treatment", min_length=1)
    conversion_column: str = Field(default="converted", min_length=1)
    user_id_column: Optional[str] = Field(default=None)
    cuped_covariate_column: Optional[str] = Field(default=None)
    guardrail_columns: list[str] = Field(default_factory=list)
    segment_columns: list[str] = Field(default_factory=list)
    alpha: float = Field(default=0.05, gt=0.001, lt=0.5)
    srm_alpha: float = Field(default=0.001, gt=1e-9, lt=0.5)
    expected_control_ratio: float = Field(default=0.5, gt=0.05, lt=0.95)
    allow_multi_arm_subset: bool = False
    n_bootstraps: int = Field(default=10000, ge=500, le=50000)
    random_state: int = Field(default=42, ge=0, le=100000)


class ABTestEnqueueResponse(BaseModel):
    run_id: UUID
    job_id: UUID
    status: JobStatus
    dataset_id: UUID
    dataset_name: str


class ExperimentHistoryItem(BaseModel):
    id: UUID
    session_id: str
    dataset_id: Optional[UUID] = None
    engine_type: str
    status: str
    headline: Optional[str] = None
    config_json: dict[str, Any]
    summary: Optional[dict[str, Any]] = None
    duration_ms: Optional[int] = None
    created_at: Any
    completed_at: Optional[Any] = None
