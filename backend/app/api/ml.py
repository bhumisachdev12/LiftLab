import csv
from io import StringIO
from typing import Optional
from uuid import UUID

import pandas as pd
from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.analyst.rate_limiter import SlidingWindowRateLimiter, extract_client_ip

from app.config import Settings, get_settings
from app.core.errors import NotFoundError, SessionAccessDeniedError, ValidationError
from app.db.models import Dataset, ExperimentRun, MLModel
from app.db.session import get_db
from app.engines.ml.leakage import audit_ml_artifact_leakage
from app.engines.ml.preparation import load_dataset_dataframe, validate_and_prepare_ml_data
from app.engines.ml.predictor import predict_with_saved_model
from app.schemas.job import JobStatus
from app.schemas.ml import (
    MLModelDetail,
    MLModelSummary,
    MLPredictJsonRequest,
    MLPredictResponse,
    MLTrainEnqueueResponse,
    MLTrainRequest,
    MLValidateRequest,
    MLValidationSummary,
)
from app.services.artifact_service import load_ml_model_bundle
from app.services.dataset_service import (
    assert_study_design_allowed,
    get_dataset_or_404,
    read_bounded_upload,
)
from app.services.job_queue import enqueue_job
from app.services.session_service import assert_session_matches, require_verified_session

router = APIRouter(prefix="/ml", tags=["ml"])


def _to_model_summary(
    row: MLModel,
    dataset_names: Optional[dict[UUID, str]] = None,
    dataset_profiles: Optional[dict[UUID, dict]] = None,
) -> MLModelSummary:
    cfg = row.training_config or {}
    schema = row.feature_schema or {}
    eval_metrics = row.evaluation_metrics or {}
    dataset_name = (
        dataset_names.get(row.dataset_id)
        if dataset_names and row.dataset_id is not None
        else None
    )
    ds_profile = (
        dataset_profiles.get(row.dataset_id)
        if dataset_profiles and row.dataset_id is not None
        else None
    )
    affected, audit_note, _ = audit_ml_artifact_leakage(
        feature_columns=schema.get("feature_columns", []),
        test_metrics=eval_metrics.get("test_metrics"),
        confirmed_leakage_columns=eval_metrics.get("confirmed_leakage_columns"),
        dataset_profile=ds_profile,
    )
    return MLModelSummary(
        id=row.id,
        run_id=row.run_id,
        dataset_id=row.dataset_id,
        dataset_name=dataset_name,
        target_column=cfg.get("target_column"),
        training_mode=cfg.get("training_mode"),
        is_selected_in_run=True,
        session_id=row.session_id,
        model_name=row.model_name,
        model_version=row.model_version,
        threshold=row.threshold,
        target_mapping=row.target_mapping,
        evaluation_metrics=row.evaluation_metrics,
        artifact_size_bytes=row.artifact_size_bytes,
        affected_by_leakage=affected,
        leakage_audit_note=audit_note,
        created_at=row.created_at,
    )


@router.post("/validate", response_model=MLValidationSummary)
def validate_ml_setup(
    request: MLValidateRequest,
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
) -> MLValidationSummary:
    dataset = get_dataset_or_404(db, request.dataset_id, session_id=verified_session_id)
    assert_study_design_allowed(dataset, "ml")
    df = load_dataset_dataframe(dataset)
    _, summary = validate_and_prepare_ml_data(
        dataset=dataset,
        df=df,
        target_column=request.target_column,
        positive_label=request.positive_label,
        drop_columns=request.drop_columns,
        exclude_detected_identifiers=request.exclude_detected_identifiers,
        exclude_constant_columns=request.exclude_constant_columns,
        training_mode=request.training_mode,
    )
    return summary


@router.post("/train", response_model=MLTrainEnqueueResponse, status_code=202)
def enqueue_ml_training(
    http_request: Request,
    request: MLTrainRequest,
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> MLTrainEnqueueResponse:
    assert_session_matches(verified_session_id, request.session_id, module="ml")
    client_ip = extract_client_ip(http_request, settings)
    SlidingWindowRateLimiter(
        max_requests=settings.ml_train_rate_limit_requests,
        window_seconds=settings.ml_train_rate_limit_window_seconds,
        module="ml",
        limit_label="ML training",
    ).check_and_consume(f"ip:ml_train:{client_ip}", db=db)
    dataset = get_dataset_or_404(db, request.dataset_id, session_id=verified_session_id)
    assert_study_design_allowed(dataset, "ml")
    df = load_dataset_dataframe(dataset)
    _, summary = validate_and_prepare_ml_data(
        dataset=dataset,
        df=df,
        target_column=request.target_column,
        positive_label=request.positive_label,
        drop_columns=request.drop_columns,
        exclude_detected_identifiers=request.exclude_detected_identifiers,
        exclude_constant_columns=request.exclude_constant_columns,
        training_mode=request.training_mode,
        random_state=request.random_state,
    )
    if summary.confirmed_leakage_columns and not request.allow_confirmed_leakage:
        cols_str = ", ".join(summary.confirmed_leakage_columns)
        raise ValidationError(
            message=(
                f"Training blocked to prevent silent leakage: {cols_str} deterministically "
                f"encodes '{request.target_column}'. Exclude {cols_str} in drop_columns "
                "or explicitly acknowledge allow_confirmed_leakage=true."
            ),
            module="ml",
            code="CONFIRMED_TARGET_LEAKAGE",
            details={
                "confirmed_leakage_columns": summary.confirmed_leakage_columns,
                "leakage_diagnostics": summary.leakage_diagnostics,
            },
        )

    config_payload = {
        "dataset_id": str(dataset.id),
        "target_column": request.target_column,
        "positive_label": request.positive_label,
        "drop_columns": request.drop_columns,
        "exclude_detected_identifiers": request.exclude_detected_identifiers,
        "exclude_constant_columns": request.exclude_constant_columns,
        "training_mode": request.training_mode.value,
        "model_preference": request.model_preference.value,
        "custom_threshold": request.custom_threshold,
        "random_state": request.random_state,
        "allow_confirmed_leakage": request.allow_confirmed_leakage,
    }

    run = ExperimentRun(
        session_id=verified_session_id,
        dataset_id=dataset.id,
        engine_type="ml",
        status="queued",
        config_json=config_payload,
    )
    db.add(run)
    db.commit()
    db.refresh(run)

    job = enqueue_job(
        db=db,
        session_id=verified_session_id,
        job_type="ml_train",
        payload=config_payload,
        training_mode=request.training_mode.value,
        max_attempts=settings.worker_max_attempts,
        experiment_run_id=run.id,
    )

    return MLTrainEnqueueResponse(
        run_id=run.id,
        job_id=job.id,
        status=JobStatus(job.status),
        training_mode=request.training_mode,
        validation_summary=summary,
    )


@router.get("/runs/{run_id}")
def get_ml_run(
    run_id: UUID,
    session_id: Optional[str] = Query(default=None, min_length=1, max_length=64),
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
) -> dict:
    assert_session_matches(verified_session_id, session_id, module="ml")
    run = db.get(ExperimentRun, run_id)
    if run is None or run.engine_type != "ml":
        raise NotFoundError(
            message=f"ML run '{run_id}' not found.",
            module="ml",
            code="ML_RUN_NOT_FOUND",
        )
    if run.session_id != verified_session_id:
        raise SessionAccessDeniedError(
            message="ML run does not belong to the active session.",
            module="ml",
        )
    result_payload = dict(run.result_json) if isinstance(run.result_json, dict) else run.result_json
    if isinstance(result_payload, dict):
        ds = db.get(Dataset, run.dataset_id) if run.dataset_id else None
        feat_cols = (result_payload.get("data") or {}).get("numeric_features", []) + (
            (result_payload.get("data") or {}).get("categorical_features", [])
        )
        sel_metrics = ((result_payload.get("selected_model_details") or {}).get("metrics") or {})
        affected, audit_note, flagged = audit_ml_artifact_leakage(
            feature_columns=feat_cols,
            test_metrics=sel_metrics,
            confirmed_leakage_columns=result_payload.get("confirmed_leakage_columns"),
            dataset_profile=ds.profile_json if ds else None,
        )
        if affected:
            result_payload["historical_leakage_audit"] = {
                "affected_by_leakage": True,
                "flagged_columns": flagged,
                "note": audit_note,
            }

    return {
        "id": str(run.id),
        "session_id": run.session_id,
        "dataset_id": str(run.dataset_id) if run.dataset_id else None,
        "status": run.status,
        "config_json": run.config_json,
        "result_json": result_payload,
        "error_json": run.error_json,
        "duration_ms": run.duration_ms,
        "created_at": run.created_at,
        "completed_at": run.completed_at,
    }


@router.get("/models", response_model=list[MLModelSummary])
def list_ml_models(
    session_id: Optional[str] = Query(default=None, min_length=1, max_length=64),
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
) -> list[MLModelSummary]:
    assert_session_matches(verified_session_id, session_id, module="ml")
    stmt = (
        select(MLModel)
        .where(MLModel.session_id == verified_session_id)
        .order_by(MLModel.created_at.desc())
    )
    rows = db.execute(stmt.limit(50)).scalars().all()
    dataset_ids = {r.dataset_id for r in rows if r.dataset_id is not None}
    dataset_names: dict[UUID, str] = {}
    dataset_profiles: dict[UUID, dict] = {}
    if dataset_ids:
        ds_rows = db.execute(
            select(Dataset.id, Dataset.name, Dataset.profile_json).where(Dataset.id.in_(dataset_ids))
        ).all()
        dataset_names = {ds_id: ds_name for ds_id, ds_name, _ in ds_rows}
        dataset_profiles = {ds_id: prof for ds_id, _, prof in ds_rows if prof}
    return [_to_model_summary(r, dataset_names=dataset_names, dataset_profiles=dataset_profiles) for r in rows]


@router.get("/models/{model_id}", response_model=MLModelDetail)
def get_ml_model(
    model_id: UUID,
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
) -> MLModelDetail:
    row = db.get(MLModel, model_id)
    if row is None:
        raise NotFoundError(
            message=f"Trained model '{model_id}' not found.",
            module="ml",
            code="MODEL_NOT_FOUND",
        )
    if row.session_id != verified_session_id:
        raise SessionAccessDeniedError(
            message="Trained model does not belong to the active session.",
            module="ml",
        )
    dataset_names: dict[UUID, str] = {}
    dataset_profiles: dict[UUID, dict] = {}
    if row.dataset_id is not None:
        ds = db.get(Dataset, row.dataset_id)
        if ds is not None:
            dataset_names[ds.id] = ds.name
            if ds.profile_json:
                dataset_profiles[ds.id] = ds.profile_json
    return MLModelDetail(
        **_to_model_summary(row, dataset_names=dataset_names, dataset_profiles=dataset_profiles).model_dump(),
        feature_schema=row.feature_schema,
        training_config=row.training_config,
    )


@router.post("/predict", response_model=MLPredictResponse)
def predict_json(
    request: MLPredictJsonRequest,
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
) -> MLPredictResponse:
    model_row, bundle = load_ml_model_bundle(db, request.model_id)
    if model_row.session_id != verified_session_id:
        raise SessionAccessDeniedError(
            message="Trained model does not belong to the active session.",
            module="ml",
        )
    df_input = pd.DataFrame(request.rows)
    return predict_with_saved_model(
        model_row=model_row,
        bundle=bundle,
        df_input=df_input,
        threshold_override=request.threshold_override,
        allow_extra_columns=request.allow_extra_columns,
    )


@router.post("/predict/csv", response_model=MLPredictResponse)
async def predict_csv(
    model_id: UUID = Form(...),
    file: UploadFile = File(...),
    threshold_override: Optional[float] = Form(default=None),
    allow_extra_columns: bool = Form(default=True),
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> MLPredictResponse:
    model_row, bundle = load_ml_model_bundle(db, model_id)
    if model_row.session_id != verified_session_id:
        raise SessionAccessDeniedError(
            message="Trained model does not belong to the active session.",
            module="ml",
        )
    _, raw_bytes = await read_bounded_upload(
        file,
        max_bytes=settings.max_upload_bytes,
        max_mb=settings.max_upload_mb,
        module="ml",
        default_filename="predict.csv",
    )
    if len(raw_bytes) == 0:
        raise ValidationError(
            message="Uploaded prediction CSV file is empty.",
            module="ml",
            code="EMPTY_FILE",
        )

    decoded_text: Optional[str] = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded_text = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if decoded_text is None:
        raise ValidationError(
            message="Could not decode prediction CSV as UTF-8 or Latin-1.",
            module="ml",
            code="CSV_PARSE_ERROR",
        )

    try:
        header_row = next(csv.reader(StringIO(decoded_text)), None)
    except Exception as exc:
        raise ValidationError(
            message="Could not parse prediction CSV header row.",
            module="ml",
            code="CSV_PARSE_ERROR",
            details={"reason": str(exc)},
        )

    if not header_row:
        raise ValidationError(
            message="Uploaded prediction CSV has no header row.",
            module="ml",
            code="EMPTY_FILE",
        )

    cleaned_headers = [h.strip() for h in header_row]
    if any(h == "" for h in cleaned_headers):
        raise ValidationError(
            message="Prediction CSV contains one or more blank column headers.",
            module="ml",
            code="INVALID_COLUMN_HEADERS",
        )
    if len(set(cleaned_headers)) != len(cleaned_headers):
        seen: set[str] = set()
        dups: list[str] = []
        for h in cleaned_headers:
            if h in seen and h not in dups:
                dups.append(h)
            seen.add(h)
        raise ValidationError(
            message=f"Prediction CSV contains duplicate column header(s): {', '.join(dups)}",
            module="ml",
            code="DUPLICATE_COLUMN_HEADERS",
            details={"duplicate_headers": dups},
        )

    try:
        df_input = pd.read_csv(StringIO(decoded_text))
    except Exception as exc:
        raise ValidationError(
            message="Could not parse prediction CSV.",
            module="ml",
            code="CSV_PARSE_ERROR",
            details={"reason": str(exc)},
        )
    if df_input.empty:
        raise ValidationError(
            message="Prediction CSV contains headers but zero data rows.",
            module="ml",
            code="EMPTY_PREDICTION_INPUT",
        )

    return await run_in_threadpool(
        predict_with_saved_model,
        model_row=model_row,
        bundle=bundle,
        df_input=df_input,
        threshold_override=threshold_override,
        allow_extra_columns=allow_extra_columns,
    )
