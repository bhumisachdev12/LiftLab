from enum import Enum
from typing import Optional
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

from app.schemas.job import JobStatus


class SequentialMethod(str, Enum):
    MSPRT = "msprt"
    ALPHA_SPENDING = "alpha_spending"


class CheckpointInput(BaseModel):
    label: str = Field(..., min_length=1, max_length=64)
    control_n: int = Field(..., ge=0)
    control_conversions: int = Field(..., ge=0)
    treatment_n: int = Field(..., ge=0)
    treatment_conversions: int = Field(..., ge=0)

    @model_validator(mode="after")
    def validate_counts(self):
        if self.control_conversions > self.control_n:
            raise ValueError("control_conversions cannot exceed control_n.")
        if self.treatment_conversions > self.treatment_n:
            raise ValueError("treatment_conversions cannot exceed treatment_n.")
        return self


class SequentialTestRequest(BaseModel):
    session_id: Optional[str] = Field(default=None, min_length=1, max_length=64)
    dataset_id: Optional[UUID] = None
    checkpoints: Optional[list[CheckpointInput]] = None
    checkpoints_are_cumulative: bool = False

    # Dataset column configuration (when dataset_id is used)
    checkpoint_column: Optional[str] = Field(default="checkpoint")
    num_checkpoints: int = Field(default=10, ge=2, le=50)
    group_column: str = Field(default="group", min_length=1)
    control_label: str = Field(default="control", min_length=1)
    treatment_label: str = Field(default="treatment", min_length=1)
    conversion_column: str = Field(default="converted", min_length=1)
    user_id_column: Optional[str] = Field(default=None)

    # Sequential test parameters
    method: SequentialMethod = SequentialMethod.MSPRT
    alpha: float = Field(default=0.05, gt=0.001, lt=0.5)
    min_sample_per_group: int = Field(default=50, ge=5, le=100000)

    # mSPRT specific
    msprt_tau: float = Field(default=0.05, gt=0.001, le=0.5)

    # Alpha-spending specific
    planned_max_n: Optional[int] = Field(default=None, ge=20)
    enable_futility: bool = True
    futility_mde: float = Field(default=0.03, gt=0.001, le=0.5)
    futility_cp_threshold: float = Field(default=0.10, gt=0.01, lt=0.5)
    futility_min_info_fraction: float = Field(default=0.35, ge=0.1, le=0.95)

    @model_validator(mode="after")
    def validate_source(self):
        if self.dataset_id is None and not self.checkpoints:
            raise ValueError("Either dataset_id or checkpoints must be provided.")
        if self.dataset_id is not None and self.checkpoints is not None:
            raise ValueError("Provide either dataset_id or checkpoints, not both.")
        if self.checkpoints is not None and len(self.checkpoints) < 2:
            raise ValueError("At least 2 checkpoints are required for sequential monitoring.")
        return self


class SequentialTestEnqueueResponse(BaseModel):
    run_id: UUID
    job_id: UUID
    status: JobStatus
    method: SequentialMethod
    source_label: str
