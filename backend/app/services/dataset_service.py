import csv
from datetime import datetime, timedelta, timezone
from io import BytesIO, StringIO
from pathlib import Path
import re
from typing import Any, Optional
from uuid import UUID, uuid4
import zlib

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import (
    NotFoundError,
    SessionAccessDeniedError,
    StudyDesignMismatchError,
    ValidationError,
)
from app.core.memory import heavy_work
from app.db.models import Dataset
from app.schemas.dataset import (
    DatasetOrigin,
    ExperimentDesign,
    SampleDatasetInfo,
    SourceType,
    StudyDesign,
)
from app.services.profiler import STUDY_DESIGN_RULES, profile_dataframe

SAMPLE_CATALOG: dict[str, dict[str, Any]] = {
    "uci_bank_marketing": {
        "name": "UCI Bank Marketing (Reference ML Dataset)",
        "description": (
            "Observational direct-marketing campaign dataset (UCI ID 222) used strictly "
            "as a reference benchmark for binary classification."
        ),
        "source_type": SourceType.BUNDLED_SAMPLE,
        "study_design": StudyDesign.OBSERVATIONAL,
        "methodology_label": "Observational — Predictive ML Only (Not Randomized A/B)",
        "available_offline": False,
    },
    "synthetic_ab_marketing": {
        "name": "Synthetic Randomized Marketing A/B Dataset",
        "description": (
            "Simulated randomized 50/50 control vs. treatment dataset with conversions, "
            "pre-experiment covariate (for CUPED), guardrail metrics, and user segments."
        ),
        "source_type": SourceType.SYNTHETIC_DEMO,
        "study_design": StudyDesign.RANDOMIZED,
        "methodology_label": "Simulated Randomized Experiment — Classical A/B + CUPED",
        "available_offline": True,
    },
    "synthetic_sequential_ab": {
        "name": "Synthetic Sequential Experiment Stream",
        "description": (
            "Simulated incremental checkpoint dataset for anytime-valid sequential "
            "hypothesis testing (mSPRT / alpha-spending)."
        ),
        "source_type": SourceType.SYNTHETIC_DEMO,
        "study_design": StudyDesign.SEQUENTIAL,
        "methodology_label": "Simulated Randomized Stream — Sequential Testing Only",
        "available_offline": True,
    },
    "synthetic_bandit_arms": {
        "name": "Synthetic Multi-Arm Bandit Rewards",
        "description": (
            "Simulated 3-arm Bernoulli reward dataset for Thompson Sampling vs. UCB1 "
            "traffic optimization and regret tracking."
        ),
        "source_type": SourceType.SYNTHETIC_DEMO,
        "study_design": StudyDesign.BANDIT,
        "methodology_label": "Simulated Multi-Arm Data — Traffic Optimization (Bandit)",
        "available_offline": True,
    },
}


def list_sample_datasets(settings: Settings) -> list[SampleDatasetInfo]:
    uci_cache = settings.upload_dir / "samples" / "uci_bank_marketing.csv"
    items: list[SampleDatasetInfo] = []
    for key, meta in SAMPLE_CATALOG.items():
        design = meta["study_design"]
        available = meta["available_offline"] or (
            key == "uci_bank_marketing" and uci_cache.exists()
        )
        items.append(
            SampleDatasetInfo(
                key=key,
                name=meta["name"],
                description=meta["description"],
                source_type=meta["source_type"],
                study_design=design,
                allowed_engines=STUDY_DESIGN_RULES[design]["allowed_engines"],
                methodology_label=meta["methodology_label"],
                available_offline=available,
            )
        )
    return items


def _generate_synthetic_ab_df(n: int = 10000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    groups = rng.choice(["control", "treatment"], size=n, p=[0.5, 0.5])
    pre_experiment_score = rng.normal(loc=0.0, scale=1.0, size=n)
    base_logit = -2.2 + 0.65 * pre_experiment_score + np.where(groups == "treatment", 0.28, 0.0)
    probs = 1.0 / (1.0 + np.exp(-base_logit))
    converted = rng.binomial(1, probs)
    revenue = np.where(converted == 1, rng.gamma(shape=5.0, scale=200.0, size=n), 0.0)
    refunded = np.where(converted == 1, rng.binomial(1, 0.08, size=n), 0)
    cancelled = np.where(converted == 1, rng.binomial(1, 0.05, size=n), 0)
    device_type = rng.choice(["Mobile", "Desktop"], size=n, p=[0.7, 0.3])
    customer_type = rng.choice(["New", "Returning"], size=n, p=[0.6, 0.4])
    return pd.DataFrame(
        {
            "user_id": np.arange(1, n + 1),
            "group": groups,
            "converted": converted,
            "pre_experiment_score": np.round(pre_experiment_score, 4),
            "revenue": np.round(revenue, 2),
            "refunded": refunded,
            "cancelled": cancelled,
            "device_type": device_type,
            "customer_type": customer_type,
        }
    )


def _generate_synthetic_sequential_df(n_per_checkpoint: int = 500, checkpoints: int = 10, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    uid = 1
    for step in range(1, checkpoints + 1):
        groups = rng.choice(["control", "treatment"], size=n_per_checkpoint, p=[0.5, 0.5])
        probs = np.where(groups == "treatment", 0.125, 0.10)
        converted = rng.binomial(1, probs)
        frames.append(
            pd.DataFrame(
                {
                    "checkpoint": step,
                    "user_id": np.arange(uid, uid + n_per_checkpoint),
                    "group": groups,
                    "converted": converted,
                }
            )
        )
        uid += n_per_checkpoint
    return pd.concat(frames, ignore_index=True)


def _generate_synthetic_bandit_df(n_rounds: int = 1500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    arms = ["arm_a", "arm_b", "arm_c"]
    true_probs = {"arm_a": 0.08, "arm_b": 0.14, "arm_c": 0.10}
    chosen = rng.choice(arms, size=n_rounds)
    rewards = np.array([rng.binomial(1, true_probs[a]) for a in chosen])
    return pd.DataFrame(
        {
            "round": np.arange(1, n_rounds + 1),
            "arm": chosen,
            "reward": rewards,
            "true_arm_prob": [true_probs[a] for a in chosen],
        }
    )


async def read_bounded_upload(
    upload_file: Any,
    max_bytes: int,
    max_mb: int,
    module: str = "datasets",
    default_filename: str = "upload.csv",
) -> tuple[str, bytes]:
    """Stream an UploadFile in bounded chunks, rejecting oversized/malformed uploads early."""
    raw_name = getattr(upload_file, "filename", None) or default_filename
    if "\x00" in raw_name:
        raise ValidationError(
            message="Filename contains invalid null byte.",
            module=module,
            code="INVALID_FILE_TYPE",
        )
    safe_name = Path(raw_name).name
    if not safe_name.lower().endswith(".csv"):
        raise ValidationError(
            message="Only .csv files are accepted.",
            module=module,
            code="INVALID_FILE_TYPE",
            details={"filename": safe_name},
        )

    chunks: list[bytes] = []
    total = 0
    chunk_size = 1024 * 1024
    while True:
        chunk = await upload_file.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ValidationError(
                message=f"File exceeds maximum allowed size of {max_mb} MB.",
                module=module,
                code="FILE_TOO_LARGE",
                details={"max_bytes": max_bytes, "max_mb": max_mb},
            )
        chunks.append(chunk)

    raw_bytes = b"".join(chunks)
    if len(raw_bytes) == 0:
        raise ValidationError(
            message="Uploaded CSV file is empty.",
            module=module,
            code="EMPTY_FILE",
        )
    return safe_name, raw_bytes


def _parse_csv_bytes(raw_bytes: bytes, filename: str, settings: Settings) -> pd.DataFrame:
    if not filename.lower().endswith(".csv"):
        raise ValidationError(
            message="Only .csv files are accepted.",
            module="datasets",
            code="INVALID_FILE_TYPE",
            details={"filename": filename},
        )
    if len(raw_bytes) == 0:
        raise ValidationError(
            message="Uploaded CSV file is empty.",
            module="datasets",
            code="EMPTY_FILE",
        )
    if len(raw_bytes) > settings.max_upload_bytes:
        raise ValidationError(
            message=f"File exceeds maximum allowed size of {settings.max_upload_mb} MB.",
            module="datasets",
            code="FILE_TOO_LARGE",
            details={
                "size_bytes": len(raw_bytes),
                "max_bytes": settings.max_upload_bytes,
            },
        )

    decoded_text: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded_text = raw_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded_text is None:
        raise ValidationError(
            message="Could not decode CSV file as UTF-8 or Latin-1.",
            module="datasets",
            code="CSV_PARSE_ERROR",
        )

    try:
        header_row = next(csv.reader(StringIO(decoded_text)), None)
    except Exception as exc:
        raise ValidationError(
            message="Could not parse CSV header row.",
            module="datasets",
            code="CSV_PARSE_ERROR",
            details={"reason": str(exc)},
        )

    if not header_row:
        raise ValidationError(
            message="CSV file contains no header row.",
            module="datasets",
            code="CSV_PARSE_ERROR",
        )

    cleaned_headers = [col.strip() for col in header_row]
    if any(col == "" for col in cleaned_headers):
        raise ValidationError(
            message="CSV contains blank column header names.",
            module="datasets",
            code="INVALID_COLUMN_NAMES",
        )
    if len(set(cleaned_headers)) != len(cleaned_headers):
        raise ValidationError(
            message="CSV contains duplicate column names.",
            module="datasets",
            code="DUPLICATE_COLUMN_NAMES",
        )

    try:
        decoded_df = pd.read_csv(StringIO(decoded_text))
    except Exception as exc:
        raise ValidationError(
            message="Could not parse CSV file. Ensure valid delimited formatting.",
            module="datasets",
            code="CSV_PARSE_ERROR",
            details={"reason": str(exc)},
        )

    if decoded_df.empty or len(decoded_df) < 2:
        raise ValidationError(
            message="Dataset must contain at least 2 data rows.",
            module="datasets",
            code="INSUFFICIENT_ROWS",
            details={"row_count": int(len(decoded_df))},
        )

    if decoded_df.shape[1] < 2:
        raise ValidationError(
            message="Dataset must contain at least 2 columns.",
            module="datasets",
            code="INSUFFICIENT_COLUMNS",
            details={"column_count": int(decoded_df.shape[1])},
        )

    decoded_df.columns = cleaned_headers
    return decoded_df


SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def validate_session_id(session_id: str) -> str:
    cleaned = session_id.strip()
    if not SESSION_ID_PATTERN.match(cleaned):
        raise ValidationError(
            message="session_id may only contain alphanumeric characters, '_' and '-' (1-64 chars).",
            module="security",
            code="INVALID_SESSION_ID",
        )
    return cleaned


def resolve_origin_and_design(
    source_type: SourceType,
    study_design: Optional[StudyDesign] = None,
    dataset_origin: Optional[DatasetOrigin] = None,
    experiment_design: Optional[ExperimentDesign] = None,
    dataset_classification: Optional[str] = None,
) -> tuple[DatasetOrigin, ExperimentDesign, StudyDesign]:
    """Resolve independent dataset_origin and experiment_design without silently inferring randomization."""
    if dataset_origin is None:
        if dataset_classification == "simulated":
            resolved_origin = DatasetOrigin.SIMULATED
        elif source_type == SourceType.SYNTHETIC_DEMO:
            resolved_origin = DatasetOrigin.SYNTHETIC
        else:
            resolved_origin = DatasetOrigin.REAL
    else:
        resolved_origin = dataset_origin

    if experiment_design is None:
        if resolved_origin == DatasetOrigin.SIMULATED and study_design is None:
            raise ValidationError(
                message="Simulated datasets require an explicit experiment_design (randomized, observational, or not_applicable).",
                module="datasets",
                code="EXPERIMENT_DESIGN_REQUIRED",
            )
        if study_design == StudyDesign.RANDOMIZED or study_design == StudyDesign.SEQUENTIAL:
            resolved_exp_design = ExperimentDesign.RANDOMIZED
        elif study_design == StudyDesign.OBSERVATIONAL:
            resolved_exp_design = ExperimentDesign.OBSERVATIONAL
        else:
            resolved_exp_design = ExperimentDesign.NOT_APPLICABLE
    else:
        resolved_exp_design = experiment_design

    if resolved_exp_design == ExperimentDesign.OBSERVATIONAL:
        if study_design in (StudyDesign.RANDOMIZED, StudyDesign.SEQUENTIAL):
            raise StudyDesignMismatchError(
                message="Observational experiment design cannot be combined with randomized/sequential study_design.",
            )
        resolved_study = StudyDesign.BANDIT if study_design == StudyDesign.BANDIT else StudyDesign.OBSERVATIONAL
    elif resolved_exp_design == ExperimentDesign.RANDOMIZED:
        resolved_study = StudyDesign.SEQUENTIAL if study_design == StudyDesign.SEQUENTIAL else StudyDesign.RANDOMIZED
    else:
        # NOT_APPLICABLE: valid for ML (observational/ml) or Bandits; never randomized A/B
        if study_design in (StudyDesign.RANDOMIZED, StudyDesign.SEQUENTIAL):
            raise StudyDesignMismatchError(
                message="experiment_design='not_applicable' cannot be used for randomized A/B or sequential experiments.",
            )
        resolved_study = StudyDesign.BANDIT if study_design == StudyDesign.BANDIT else StudyDesign.OBSERVATIONAL

    return resolved_origin, resolved_exp_design, resolved_study


def _persist_dataset(
    db: Session,
    settings: Settings,
    df: pd.DataFrame,
    name: str,
    session_id: str,
    source_type: SourceType,
    study_design: StudyDesign,
    raw_bytes: bytes,
    dataset_classification: Optional[str] = None,
    dataset_origin: DatasetOrigin = DatasetOrigin.REAL,
    experiment_design: ExperimentDesign = ExperimentDesign.NOT_APPLICABLE,
) -> Dataset:
    safe_session_id = validate_session_id(session_id)
    dataset_id = uuid4()
    upload_root = settings.upload_dir.resolve()
    session_dir = (upload_root / safe_session_id).resolve()
    if not session_dir.is_relative_to(upload_root):
        raise ValidationError(
            message="Invalid upload session directory.",
            module="security",
            code="INVALID_SESSION_ID",
        )
    session_dir.mkdir(parents=True, exist_ok=True)
    csv_path = (session_dir / f"{dataset_id}.csv").resolve()
    csv_path.write_bytes(raw_bytes)

    profile = profile_dataframe(
        df,
        study_design=study_design,
        dataset_classification=dataset_classification,
        dataset_origin=dataset_origin,
        experiment_design=experiment_design,
    )
    expires_at = datetime.now(timezone.utc) + timedelta(hours=settings.session_ttl_hours)

    dataset = Dataset(
        id=dataset_id,
        session_id=safe_session_id,
        name=name,
        source_type=source_type.value,
        study_design=study_design.value,
        dataset_origin=dataset_origin.value,
        experiment_design=experiment_design.value,
        row_count=int(len(df)),
        column_count=int(df.shape[1]),
        file_size_bytes=len(raw_bytes),
        profile_json=profile,
        storage_path=str(csv_path),
        raw_csv_gzip=zlib.compress(raw_bytes, level=6),
        expires_at=expires_at,
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)
    return dataset


@heavy_work
def ingest_uploaded_csv(
    db: Session,
    settings: Settings,
    raw_bytes: bytes,
    filename: str,
    session_id: str,
    study_design: Optional[StudyDesign] = None,
    dataset_classification: Optional[str] = None,
    dataset_origin: Optional[DatasetOrigin] = None,
    experiment_design: Optional[ExperimentDesign] = None,
) -> Dataset:
    resolved_origin, resolved_exp_design, resolved_study = resolve_origin_and_design(
        source_type=SourceType.UPLOADED_CSV,
        study_design=study_design,
        dataset_origin=dataset_origin,
        experiment_design=experiment_design,
        dataset_classification=dataset_classification,
    )
    df = _parse_csv_bytes(raw_bytes=raw_bytes, filename=filename, settings=settings)
    return _persist_dataset(
        db=db,
        settings=settings,
        df=df,
        name=Path(filename).name,
        session_id=session_id,
        source_type=SourceType.UPLOADED_CSV,
        study_design=resolved_study,
        raw_bytes=raw_bytes,
        dataset_classification=dataset_classification,
        dataset_origin=resolved_origin,
        experiment_design=resolved_exp_design,
    )


@heavy_work
def load_sample_dataset(
    db: Session,
    settings: Settings,
    sample_key: str,
    session_id: str,
) -> Dataset:
    if sample_key not in SAMPLE_CATALOG:
        raise NotFoundError(
            message=f"Unknown sample dataset key: '{sample_key}'.",
            module="datasets",
            code="SAMPLE_NOT_FOUND",
        )
    meta = SAMPLE_CATALOG[sample_key]
    design: StudyDesign = meta["study_design"]
    source_type: SourceType = meta["source_type"]

    if sample_key == "uci_bank_marketing":
        cache_path = settings.upload_dir / "samples" / "uci_bank_marketing.csv"
        if cache_path.exists():
            raw_bytes = cache_path.read_bytes()
            df = pd.read_csv(BytesIO(raw_bytes))
        else:
            try:
                import io
                import urllib.request
                import zipfile

                url = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
                with urllib.request.urlopen(url, timeout=20) as resp:
                    outer_zip = zipfile.ZipFile(io.BytesIO(resp.read()))
                with outer_zip.open("bank.zip") as inner_file:
                    inner_zip = zipfile.ZipFile(io.BytesIO(inner_file.read()))
                with inner_zip.open("bank-full.csv") as csv_file:
                    df = pd.read_csv(csv_file, sep=";")
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                raw_bytes = df.to_csv(index=False).encode("utf-8")
                cache_path.write_bytes(raw_bytes)
            except Exception as exc:
                raise ValidationError(
                    message=(
                        "UCI Bank Marketing reference dataset is not cached locally and could not "
                        "be fetched in this environment. Upload any binary classification CSV instead."
                    ),
                    module="datasets",
                    code="SAMPLE_UNAVAILABLE_OFFLINE",
                    details={"reason": str(exc)},
                )
    elif sample_key == "synthetic_ab_marketing":
        df = _generate_synthetic_ab_df()
        raw_bytes = df.to_csv(index=False).encode("utf-8")
    elif sample_key == "synthetic_sequential_ab":
        df = _generate_synthetic_sequential_df()
        raw_bytes = df.to_csv(index=False).encode("utf-8")
    else:
        df = _generate_synthetic_bandit_df()
        raw_bytes = df.to_csv(index=False).encode("utf-8")

    resolved_origin, resolved_exp_design, resolved_study = resolve_origin_and_design(
        source_type=source_type,
        study_design=design,
    )
    return _persist_dataset(
        db=db,
        settings=settings,
        df=df,
        name=meta["name"],
        session_id=session_id,
        source_type=source_type,
        study_design=resolved_study,
        raw_bytes=raw_bytes,
        dataset_origin=resolved_origin,
        experiment_design=resolved_exp_design,
    )


def get_dataset_or_404(
    db: Session,
    dataset_id: UUID,
    session_id: Optional[str] = None,
) -> Dataset:
    dataset = db.get(Dataset, dataset_id)
    if dataset is None:
        raise NotFoundError(
            message=f"Dataset '{dataset_id}' was not found.",
            module="datasets",
            code="DATASET_NOT_FOUND",
        )
    if session_id is not None and dataset.session_id != session_id:
        raise SessionAccessDeniedError(
            message="Dataset does not belong to the active session.",
            module="datasets",
        )
    return dataset


@heavy_work
def load_dataset_csv(dataset: Dataset) -> pd.DataFrame:
    if dataset.storage_path:
        path = Path(dataset.storage_path)
        if path.exists():
            return pd.read_csv(path)
    if dataset.raw_csv_gzip is not None:
        raw_bytes = zlib.decompress(dataset.raw_csv_gzip)
        return pd.read_csv(BytesIO(raw_bytes))
    raise ValidationError(
        message=f"Stored CSV for dataset '{dataset.name}' is unavailable.",
        module="datasets",
        code="DATASET_FILE_MISSING",
    )


def assert_study_design_allowed(dataset: Dataset, target_engine: str) -> None:
    if target_engine == "ml":
        return
    exp_design = getattr(dataset, "experiment_design", None)
    if target_engine in ("ab_test", "sequential") and exp_design in ("observational", "not_applicable"):
        raise StudyDesignMismatchError(
            message=(
                f"Dataset '{dataset.name}' has experiment_design='{exp_design}', "
                f"which is not valid for randomized engine '{target_engine}'."
            ),
            details={
                "dataset_id": str(dataset.id),
                "experiment_design": exp_design,
                "study_design": dataset.study_design,
                "requested_engine": target_engine,
            },
        )
    design = StudyDesign(dataset.study_design)
    allowed = STUDY_DESIGN_RULES[design]["allowed_engines"]
    if target_engine not in allowed:
        raise StudyDesignMismatchError(
            message=(
                f"Dataset '{dataset.name}' has study_design='{dataset.study_design}', "
                f"which is not valid for engine '{target_engine}'."
            ),
            details={
                "dataset_id": str(dataset.id),
                "study_design": dataset.study_design,
                "allowed_engines": allowed,
                "requested_engine": target_engine,
            },
        )
