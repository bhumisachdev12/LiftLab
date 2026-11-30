from datetime import datetime
from enum import Enum
from typing import Any, Optional
from uuid import UUID

from pydantic import BaseModel, Field


class StudyDesign(str, Enum):
    OBSERVATIONAL = "observational"
    RANDOMIZED = "randomized"
    SEQUENTIAL = "sequential"
    BANDIT = "bandit"


class SourceType(str, Enum):
    UPLOADED_CSV = "uploaded_csv"
    BUNDLED_SAMPLE = "bundled_sample"
    SYNTHETIC_DEMO = "synthetic_demo"


class DatasetOrigin(str, Enum):
    REAL = "real"
    SYNTHETIC = "synthetic"
    SIMULATED = "simulated"


class ExperimentDesign(str, Enum):
    RANDOMIZED = "randomized"
    OBSERVATIONAL = "observational"
    NOT_APPLICABLE = "not_applicable"


class ColumnProfile(BaseModel):
    name: str
    inferred_type: str
    pandas_dtype: str
    missing_count: int
    missing_pct: float
    unique_count: int
    unique_ratio: float
    is_constant: bool
    is_potential_identifier: bool
    is_binary_candidate: bool
    binary_values: Optional[list[str]] = None
    positive_class_pct: Optional[float] = None
    suspected_leakage: bool = False
    leakage_reason: Optional[str] = None
    leakage_severity: Optional[str] = None
    leakage_category: Optional[str] = None
    leakage_target_candidate: Optional[str] = None
    numeric_summary: Optional[dict[str, Optional[float]]] = None
    top_values: Optional[list[dict[str, Any]]] = None


class DatasetProfile(BaseModel):
    row_count: int
    column_count: int
    duplicate_rows: int
    memory_estimate_bytes: int
    study_design: StudyDesign
    dataset_origin: DatasetOrigin = DatasetOrigin.REAL
    experiment_design: ExperimentDesign = ExperimentDesign.NOT_APPLICABLE
    dataset_classification: Optional[str] = None
    allowed_engines: list[str]
    methodology_notice: str
    binary_target_candidates: list[str]
    constant_columns: list[str]
    identifier_columns: list[str]
    high_missing_columns: list[str]
    leakage_warnings: list[str]
    leakage_diagnostics: list[dict[str, Any]] = Field(default_factory=list)
    experiment_quality: Optional[dict[str, Any]] = None
    warnings: list[str]
    columns: list[ColumnProfile]
    preview_rows: list[dict[str, Any]]


class DatasetResponse(BaseModel):
    id: UUID
    session_id: str
    name: str
    source_type: SourceType
    study_design: StudyDesign
    dataset_origin: DatasetOrigin = DatasetOrigin.REAL
    experiment_design: ExperimentDesign = ExperimentDesign.NOT_APPLICABLE
    row_count: int
    column_count: int
    file_size_bytes: int
    profile: DatasetProfile
    expires_at: datetime
    created_at: datetime


class DatasetListItem(BaseModel):
    id: UUID
    name: str
    source_type: SourceType
    study_design: StudyDesign
    dataset_origin: DatasetOrigin = DatasetOrigin.REAL
    experiment_design: ExperimentDesign = ExperimentDesign.NOT_APPLICABLE
    row_count: int
    column_count: int
    created_at: datetime


class SampleDatasetInfo(BaseModel):
    key: str
    name: str
    description: str
    source_type: SourceType
    study_design: StudyDesign
    allowed_engines: list[str]
    methodology_label: str
    available_offline: bool = Field(default=True)
