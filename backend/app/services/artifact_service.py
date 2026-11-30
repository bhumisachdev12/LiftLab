from io import BytesIO
from typing import Any, Optional
from uuid import UUID

import joblib
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import ArtifactTooLargeError, NotFoundError
from app.db.models import MLModel


def serialize_and_validate_artifact(bundle: dict[str, Any], settings: Settings) -> bytes:
    """Serialize a trained preprocessing+model bundle and enforce max BYTEA size."""
    buffer = BytesIO()
    joblib.dump(bundle, buffer, compress=3)
    raw_bytes = buffer.getvalue()
    if len(raw_bytes) > settings.max_model_artifact_bytes:
        raise ArtifactTooLargeError(
            size_bytes=len(raw_bytes),
            max_bytes=settings.max_model_artifact_bytes,
        )
    return raw_bytes


def save_ml_model(
    db: Session,
    settings: Settings,
    run_id: UUID,
    model_name: str,
    threshold: float,
    feature_schema: dict[str, Any],
    target_mapping: dict[str, Any],
    bundle: dict[str, Any],
    session_id: str = "default",
    dataset_id: Optional[UUID] = None,
    model_version: str = "1.0.0",
    training_config: Optional[dict[str, Any]] = None,
    evaluation_metrics: Optional[dict[str, Any]] = None,
) -> MLModel:
    raw_bytes = serialize_and_validate_artifact(bundle=bundle, settings=settings)
    model_row = MLModel(
        session_id=session_id,
        dataset_id=dataset_id,
        run_id=run_id,
        model_name=model_name,
        model_version=model_version,
        threshold=float(threshold),
        feature_schema=feature_schema,
        target_mapping=target_mapping,
        training_config=training_config or {},
        evaluation_metrics=evaluation_metrics or {},
        artifact_size_bytes=len(raw_bytes),
        artifact_bytes=raw_bytes,
    )
    db.add(model_row)
    db.commit()
    db.refresh(model_row)
    return model_row


def load_ml_model_bundle(db: Session, model_id: UUID) -> tuple[MLModel, dict[str, Any]]:
    model_row = db.get(MLModel, model_id)
    if model_row is None:
        raise NotFoundError(
            message=f"Trained model '{model_id}' not found.",
            module="ml",
            code="MODEL_NOT_FOUND",
        )
    bundle = joblib.load(BytesIO(model_row.artifact_bytes))
    return model_row, bundle
