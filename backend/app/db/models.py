from datetime import datetime, timezone
import uuid
from typing import Any, Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    LargeBinary,
    String,
    Text,
    Uuid,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base

JSONType = JSON().with_variant(JSONB, "postgresql")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Dataset(Base):
    __tablename__ = "datasets"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    session_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False)
    study_design: Mapped[str] = mapped_column(String(32), nullable=False)
    dataset_origin: Mapped[str] = mapped_column(String(32), nullable=False, default="real")
    experiment_design: Mapped[str] = mapped_column(String(32), nullable=False, default="not_applicable")
    row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    column_count: Mapped[int] = mapped_column(Integer, nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    profile_json: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False)
    storage_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    # Deferred: list queries must not pull every stored file into memory
    raw_csv_gzip: Mapped[Optional[bytes]] = mapped_column(LargeBinary, nullable=True, deferred=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    experiment_runs: Mapped[list["ExperimentRun"]] = relationship(
        back_populates="dataset"
    )


class ExperimentRun(Base):
    __tablename__ = "experiment_runs"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    session_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    dataset_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("datasets.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    engine_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="queued")
    config_json: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False)
    result_json: Mapped[Optional[dict[str, Any]]] = mapped_column(
        JSONType, nullable=True
    )
    error_json: Mapped[Optional[dict[str, Any]]] = mapped_column(
        JSONType, nullable=True
    )
    duration_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    dataset: Mapped[Optional["Dataset"]] = relationship(back_populates="experiment_runs")
    jobs: Mapped[list["Job"]] = relationship(back_populates="experiment_run")
    ml_models: Mapped[list["MLModel"]] = relationship(
        back_populates="experiment_run", cascade="all, delete-orphan"
    )
    analyst_messages: Mapped[list["AnalystMessage"]] = relationship(
        back_populates="experiment_run", cascade="all, delete-orphan"
    )
    bandit_events: Mapped[list["BanditEvent"]] = relationship(
        back_populates="experiment_run", cascade="all, delete-orphan"
    )


class Job(Base):
    __tablename__ = "jobs"
    __table_args__ = (
        Index("ix_jobs_status_run_at", "status", "run_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    session_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    experiment_run_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("experiment_runs.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    job_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    training_mode: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="queued")
    progress_pct: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    progress_stage: Mapped[str] = mapped_column(
        String(128), nullable=False, default="queued"
    )
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False)
    result_json: Mapped[Optional[dict[str, Any]]] = mapped_column(
        JSONType, nullable=True
    )
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=3)
    run_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    locked_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    locked_by: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    last_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )
    completed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    experiment_run: Mapped[Optional["ExperimentRun"]] = relationship(
        back_populates="jobs"
    )


class MLModel(Base):
    __tablename__ = "ml_models"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    session_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True, default="default")
    dataset_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("datasets.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("experiment_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(32), nullable=False, default="1.0.0")
    threshold: Mapped[float] = mapped_column(Float, nullable=False)
    feature_schema: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False)
    target_mapping: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False)
    training_config: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    evaluation_metrics: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False, default=dict)
    artifact_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    artifact_bytes: Mapped[bytes] = mapped_column(LargeBinary, nullable=False, deferred=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    experiment_run: Mapped["ExperimentRun"] = relationship(back_populates="ml_models")


class AnalystMessage(Base):
    __tablename__ = "analyst_messages"

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("experiment_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    mode: Mapped[str] = mapped_column(String(32), nullable=False)
    user_query: Mapped[str] = mapped_column(Text, nullable=False)
    response_text: Mapped[str] = mapped_column(Text, nullable=False)
    cited_fields: Mapped[list[str]] = mapped_column(JSONType, nullable=False)
    is_grounded: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    ungrounded_vals: Mapped[Optional[list[str]]] = mapped_column(
        JSONType, nullable=True
    )
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    experiment_run: Mapped["ExperimentRun"] = relationship(
        back_populates="analyst_messages"
    )


class BanditEvent(Base):
    __tablename__ = "bandit_events"
    __table_args__ = (
        Index("ix_bandit_events_run_algo_pull", "run_id", "algorithm", "pull_number"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("experiment_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    algorithm: Mapped[str] = mapped_column(String(32), nullable=False)
    pull_number: Mapped[int] = mapped_column(Integer, nullable=False)
    selected_arm: Mapped[str] = mapped_column(String(128), nullable=False)
    reward: Mapped[int] = mapped_column(Integer, nullable=False)
    propensity: Mapped[float] = mapped_column(Float, nullable=False)
    cumulative_reward: Mapped[int] = mapped_column(Integer, nullable=False)
    cumulative_regret: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    arm_allocations_json: Mapped[dict[str, float]] = mapped_column(
        JSONType, nullable=False
    )
    event_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    experiment_run: Mapped["ExperimentRun"] = relationship(
        back_populates="bandit_events"
    )


class RateLimitEvent(Base):
    __tablename__ = "rate_limit_events"
    __table_args__ = (
        Index("ix_rate_limit_events_key_created", "rate_key", "created_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    rate_key: Mapped[str] = mapped_column(String(128), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )


class WorkspaceSession(Base):
    __tablename__ = "workspace_sessions"

    session_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    token_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )
