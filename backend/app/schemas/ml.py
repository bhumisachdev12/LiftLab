from datetime import datetime
from enum import Enum
from typing import Any, Optional
from uuid import UUID

from pydantic import BaseModel, Field

from app.schemas.job import JobStatus, TrainingMode


class ModelPreference(str, Enum):
    AUTO = "auto"
    XGBOOST = "xgboost"
    LOGISTIC_REGRESSION = "logistic_regression"
    RANDOM_FOREST = "random_forest"
    EXTRA_TREES = "extra_trees"
    HIST_GRADIENT_BOOSTING = "hist_gradient_boosting"
    LIGHTGBM = "lightgbm"
    CATBOOST = "catboost"
    ENSEMBLE = "ensemble"


class MLValidateRequest(BaseModel):
    dataset_id: UUID
    target_column: str = Field(..., min_length=1)
    positive_label: Optional[str] = None
    drop_columns: list[str] = Field(default_factory=list)
    exclude_detected_identifiers: bool = True
    exclude_constant_columns: bool = True
    training_mode: TrainingMode = TrainingMode.FAST
    custom_threshold: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    allow_confirmed_leakage: bool = False


class MLValidationSummary(BaseModel):
    valid: bool
    dataset_id: UUID
    dataset_name: str
    study_design: str
    target_column: str
    target_mapping: dict[str, Any]
    total_rows: int
    dropped_missing_target_rows: int
    retained_features: list[str]
    numeric_features: list[str]
    categorical_features: list[str]
    dropped_columns: list[dict[str, str]]
    class_distribution: dict[str, Any]
    cv_folds: int
    warnings: list[str]
    leakage_diagnostics: list[dict[str, Any]] = Field(default_factory=list)
    confirmed_leakage_columns: list[str] = Field(default_factory=list)
    suspicious_leakage_columns: list[str] = Field(default_factory=list)


class MLTrainRequest(MLValidateRequest):
    session_id: Optional[str] = Field(default=None, min_length=1, max_length=64)
    model_preference: ModelPreference = ModelPreference.AUTO
    random_state: int = Field(default=42, ge=0, le=100000)


class MLTrainEnqueueResponse(BaseModel):
    run_id: UUID
    job_id: UUID
    status: JobStatus
    training_mode: TrainingMode
    validation_summary: MLValidationSummary


class MLModelSummary(BaseModel):
    id: UUID
    run_id: UUID
    dataset_id: Optional[UUID] = None
    dataset_name: Optional[str] = None
    target_column: Optional[str] = None
    training_mode: Optional[str] = None
    is_selected_in_run: bool = True
    session_id: str
    model_name: str
    model_version: str
    threshold: float
    target_mapping: dict[str, Any]
    evaluation_metrics: dict[str, Any]
    artifact_size_bytes: int
    affected_by_leakage: bool = False
    leakage_audit_note: Optional[str] = None
    created_at: datetime


class MLModelDetail(MLModelSummary):
    feature_schema: dict[str, Any]
    training_config: dict[str, Any]


class MLPredictJsonRequest(BaseModel):
    model_id: UUID
    rows: list[dict[str, Any]] = Field(..., min_length=1)
    threshold_override: Optional[float] = Field(default=None, ge=0.01, le=0.99)
    allow_extra_columns: bool = True


class PredictionRowResult(BaseModel):
    row_index: int
    record_id: Optional[str] = None
    probability: float
    predicted_class: int
    predicted_label: str
    risk_level: Optional[str] = None
    what_to_do: Optional[str] = None
    attributes: dict[str, Any] = Field(default_factory=dict)


class MLPredictResponse(BaseModel):
    model_id: UUID
    model_name: str
    model_version: str
    threshold_used: float
    total_rows: int
    positive_predictions: int
    positive_rate: float
    risk_tier_counts: dict[str, int] = Field(default_factory=dict)
    ignored_extra_columns: list[str]
    warnings: list[str]
    predictions: list[PredictionRowResult]
