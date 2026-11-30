from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.analyst.rate_limiter import SlidingWindowRateLimiter, extract_client_ip

from app.config import Settings, get_settings
from app.db.models import Dataset
from app.db.session import get_db
from app.schemas.dataset import (
    DatasetListItem,
    DatasetOrigin,
    DatasetProfile,
    DatasetResponse,
    ExperimentDesign,
    SampleDatasetInfo,
    SourceType,
    StudyDesign,
)
from app.services.dataset_service import (
    get_dataset_or_404,
    ingest_uploaded_csv,
    list_sample_datasets,
    load_sample_dataset,
    read_bounded_upload,
)
from app.services.session_service import assert_session_matches, require_verified_session

router = APIRouter(prefix="/datasets", tags=["datasets"])


def _to_dataset_response(dataset: Dataset) -> DatasetResponse:
    return DatasetResponse(
        id=dataset.id,
        session_id=dataset.session_id,
        name=dataset.name,
        source_type=SourceType(dataset.source_type),
        study_design=StudyDesign(dataset.study_design),
        dataset_origin=DatasetOrigin(getattr(dataset, "dataset_origin", "real")),
        experiment_design=ExperimentDesign(getattr(dataset, "experiment_design", "not_applicable")),
        row_count=dataset.row_count,
        column_count=dataset.column_count,
        file_size_bytes=dataset.file_size_bytes,
        profile=DatasetProfile(**dataset.profile_json),
        expires_at=dataset.expires_at,
        created_at=dataset.created_at,
    )


@router.get("/samples", response_model=list[SampleDatasetInfo])
def get_samples(
    settings: Settings = Depends(get_settings),
) -> list[SampleDatasetInfo]:
    return list_sample_datasets(settings)


@router.post("/samples/{sample_key}/load", response_model=DatasetResponse, status_code=201)
def load_sample(
    sample_key: str,
    session_id: Optional[str] = Query(default=None, min_length=1, max_length=64),
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> DatasetResponse:
    assert_session_matches(verified_session_id, session_id, module="datasets")
    dataset = load_sample_dataset(
        db=db,
        settings=settings,
        sample_key=sample_key,
        session_id=verified_session_id,
    )
    return _to_dataset_response(dataset)


@router.post("/upload", response_model=DatasetResponse, status_code=201)
async def upload_dataset(
    http_request: Request,
    file: UploadFile = File(...),
    session_id: Optional[str] = Form(default=None, min_length=1, max_length=64),
    study_design: Optional[StudyDesign] = Form(default=None),
    dataset_origin: Optional[DatasetOrigin] = Form(default=None),
    experiment_design: Optional[ExperimentDesign] = Form(default=None),
    dataset_classification: Optional[str] = Form(default=None),
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> DatasetResponse:
    assert_session_matches(verified_session_id, session_id, module="datasets")
    client_ip = extract_client_ip(http_request, settings)
    SlidingWindowRateLimiter(
        max_requests=settings.upload_rate_limit_requests,
        window_seconds=settings.upload_rate_limit_window_seconds,
        module="datasets",
        limit_label="Dataset upload",
    ).check_and_consume(f"ip:upload:{client_ip}", db=db)
    safe_filename, raw_bytes = await read_bounded_upload(
        file,
        max_bytes=settings.max_upload_bytes,
        max_mb=settings.max_upload_mb,
        module="datasets",
        default_filename="upload.csv",
    )
    dataset = await run_in_threadpool(
        ingest_uploaded_csv,
        db=db,
        settings=settings,
        raw_bytes=raw_bytes,
        filename=safe_filename,
        session_id=verified_session_id,
        study_design=study_design,
        dataset_classification=dataset_classification,
        dataset_origin=dataset_origin,
        experiment_design=experiment_design,
    )
    return _to_dataset_response(dataset)


@router.get("", response_model=list[DatasetListItem])
def list_datasets(
    session_id: Optional[str] = Query(default=None, min_length=1, max_length=64),
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
) -> list[DatasetListItem]:
    assert_session_matches(verified_session_id, session_id, module="datasets")
    rows = (
        db.execute(
            select(Dataset)
            .where(Dataset.session_id == verified_session_id)
            .order_by(Dataset.created_at.desc())
        )
        .scalars()
        .all()
    )
    return [
        DatasetListItem(
            id=row.id,
            name=row.name,
            source_type=SourceType(row.source_type),
            study_design=StudyDesign(row.study_design),
            dataset_origin=DatasetOrigin(getattr(row, "dataset_origin", "real")),
            experiment_design=ExperimentDesign(getattr(row, "experiment_design", "not_applicable")),
            row_count=row.row_count,
            column_count=row.column_count,
            created_at=row.created_at,
        )
        for row in rows
    ]


@router.get("/{dataset_id}", response_model=DatasetResponse)
def get_dataset(
    dataset_id: UUID,
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
) -> DatasetResponse:
    dataset = get_dataset_or_404(db, dataset_id, session_id=verified_session_id)
    return _to_dataset_response(dataset)
