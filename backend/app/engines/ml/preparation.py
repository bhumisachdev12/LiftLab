from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from app.config import get_settings
from app.core.errors import ValidationError
from app.core.memory import heavy_work
from app.db.models import Dataset
from app.engines.ml.leakage import diagnose_feature_leakage
from app.schemas.job import TrainingMode
from app.schemas.ml import MLValidationSummary
from app.schemas.dataset import StudyDesign
from app.services.profiler import is_numeric_string_series, profile_dataframe

POSITIVE_TEXT_HINTS = {
    "1",
    "1.0",
    "true",
    "yes",
    "y",
    "positive",
    "pos",
    "churn",
    "churned",
    "converted",
    "fraud",
    "subscribed",
    "default",
}


@dataclass
class PreparedMLData:
    X: pd.DataFrame
    y: pd.Series
    numeric_features: list[str]
    categorical_features: list[str]
    feature_columns: list[str]
    target_mapping: dict[str, Any]
    dropped_columns: list[dict[str, str]]
    cv_folds: int
    warnings: list[str]
    record_ids: Optional[pd.Series] = None
    identifier_column: Optional[str] = None
    leakage_diagnostics: list[dict[str, Any]] = None  # type: ignore[assignment]
    confirmed_leakage_columns: list[str] = None  # type: ignore[assignment]
    suspicious_leakage_columns: list[str] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.leakage_diagnostics is None:
            self.leakage_diagnostics = []
        if self.confirmed_leakage_columns is None:
            self.confirmed_leakage_columns = []
        if self.suspicious_leakage_columns is None:
            self.suspicious_leakage_columns = []


def load_dataset_dataframe(dataset: Dataset) -> pd.DataFrame:
    from app.services.dataset_service import load_dataset_csv

    return load_dataset_csv(dataset)


def _canonical_token(val: Any) -> str:
    if isinstance(val, (bool, np.bool_)):
        return "true" if val else "false"
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    if isinstance(val, (float, np.floating)):
        if float(val).is_integer():
            return str(int(val))
        return str(float(val))
    return str(val).strip()


def normalize_binary_target(
    raw_target: pd.Series,
    positive_label: Optional[str] = None,
) -> tuple[pd.Series, dict[str, Any], pd.Index]:
    """Validate binary target and map arbitrary 2-class labels to {0, 1}."""
    non_null_mask = raw_target.notna()
    dropped_count = int((~non_null_mask).sum())
    clean = raw_target.loc[non_null_mask].copy()

    if len(clean) == 0:
        raise ValidationError(
            message="Target column contains only missing values.",
            module="ml",
            code="INVALID_TARGET_COLUMN",
        )

    tokens = clean.map(_canonical_token)
    vc = tokens.value_counts()
    unique_tokens = vc.index.tolist()

    if len(unique_tokens) != 2:
        raise ValidationError(
            message=(
                f"Target column must contain exactly 2 unique non-null classes for binary "
                f"classification; found {len(unique_tokens)}."
            ),
            module="ml",
            code="NON_BINARY_TARGET",
            details={"unique_count": len(unique_tokens), "sample_values": unique_tokens[:10]},
        )

    if positive_label is not None and positive_label.strip() != "":
        requested = positive_label.strip()
        match = next((t for t in unique_tokens if t.lower() == requested.lower()), None)
        if match is None:
            raise ValidationError(
                message=f"Specified positive_label '{positive_label}' not found in target values {unique_tokens}.",
                module="ml",
                code="INVALID_POSITIVE_LABEL",
                details={"available_labels": unique_tokens},
            )
        pos_token = match
    else:
        lowered_map = {t.lower(): t for t in unique_tokens}
        hinted = [t for low, t in lowered_map.items() if low in POSITIVE_TEXT_HINTS]
        if len(hinted) == 1:
            pos_token = hinted[0]
        elif {"0", "1"}.issubset(set(lowered_map.keys())):
            pos_token = lowered_map["1"]
        elif {"false", "true"}.issubset(set(lowered_map.keys())):
            pos_token = lowered_map["true"]
        else:
            # Default to minority class as positive class
            pos_token = str(vc.idxmin())

    neg_token = next(t for t in unique_tokens if t != pos_token)
    y = (tokens == pos_token).astype(int)
    target_mapping = {
        "0": neg_token,
        "1": pos_token,
        "positive_label": pos_token,
        "negative_label": neg_token,
        "dropped_missing_target_rows": dropped_count,
    }
    return y, target_mapping, clean.index


MISSING_STRING_TOKENS = {"", "nan", "NaN", "None", "none", "NA", "na", "null", "NULL"}


def normalize_feature_types(
    df: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> pd.DataFrame:
    """Coerce numeric and categorical columns consistently for training and inference."""
    out = df.copy()
    missing_map = {token: np.nan for token in MISSING_STRING_TOKENS}
    for col in numeric_features:
        cleaned = out[col].where(out[col].notna(), np.nan)
        if not pd.api.types.is_numeric_dtype(cleaned):
            cleaned = cleaned.astype(str).str.strip().replace(missing_map)
        out[col] = pd.to_numeric(cleaned, errors="coerce").astype(float)
    for col in categorical_features:
        series = out[col].astype(object)
        series = series.where(series.notna(), np.nan)
        non_null = series.notna()
        if non_null.any():
            stripped = series.loc[non_null].astype(str).str.strip()
            series.loc[non_null] = stripped.replace(missing_map)
        out[col] = series
    return out


MIN_ROWS_PER_CLASS = 100


def limit_training_rows(
    df: pd.DataFrame, target_column: str, max_rows: int, random_state: int = 42
) -> tuple[pd.DataFrame, Optional[str]]:
    """Stratified row sample that bounds training memory. Returns (df, warning)."""
    if max_rows <= 0 or len(df) <= max_rows:
        return df, None
    labels = df[target_column]
    counts = labels.value_counts()
    if len(counts) != 2:
        return df, None  # not a valid binary target; validation reports the error
    fraction = max_rows / int(counts.sum())
    minority = counts.index[-1]
    n_minority = max(int(round(counts.iloc[-1] * fraction)), min(int(counts.iloc[-1]), MIN_ROWS_PER_CLASS))
    parts = [
        df.index[labels == minority].to_series().sample(n=n_minority, random_state=random_state),
        df.index[labels == counts.index[0]]
        .to_series()
        .sample(n=min(int(counts.iloc[0]), max_rows - n_minority), random_state=random_state),
    ]
    sampled = df.loc[np.sort(np.concatenate([p.to_numpy() for p in parts]))].copy()
    warning = (
        f"Trained on a stratified sample of {len(sampled):,} of {len(df):,} rows "
        "to stay within this server's memory limit."
    )
    return sampled, warning


@heavy_work
def validate_and_prepare_ml_data(
    dataset: Dataset,
    df: pd.DataFrame,
    target_column: str,
    positive_label: Optional[str] = None,
    drop_columns: Optional[list[str]] = None,
    exclude_detected_identifiers: bool = True,
    exclude_constant_columns: bool = True,
    training_mode: TrainingMode = TrainingMode.FAST,
    random_state: int = 42,
) -> tuple[PreparedMLData, MLValidationSummary]:
    from sklearn.model_selection import train_test_split

    if target_column not in df.columns:
        raise ValidationError(
            message=f"Target column '{target_column}' does not exist in dataset.",
            module="ml",
            code="TARGET_COLUMN_NOT_FOUND",
            details={"available_columns": df.columns.tolist()},
        )

    df, sample_warning = limit_training_rows(
        df, target_column, get_settings().ml_max_training_rows, random_state
    )

    y, target_mapping, valid_idx = normalize_binary_target(
        df[target_column], positive_label=positive_label
    )
    df_valid = df.loc[valid_idx].copy()
    warnings: list[str] = [sample_warning] if sample_warning else []
    if target_mapping["dropped_missing_target_rows"] > 0:
        warnings.append(
            f"Dropped {target_mapping['dropped_missing_target_rows']} row(s) with missing target values."
        )

    total_rows = int(len(df_valid))
    if total_rows < 20:
        raise ValidationError(
            message=(
                f"At least 20 valid labeled rows are required for stratified train/val/test "
                f"splitting and cross-validation; found {total_rows}."
            ),
            module="ml",
            code="INSUFFICIENT_LABELED_ROWS",
            details={"valid_rows": total_rows},
        )

    class_counts = y.value_counts().to_dict()
    neg_count = int(class_counts.get(0, 0))
    pos_count = int(class_counts.get(1, 0))
    minority_count = min(neg_count, pos_count)

    if minority_count < 4:
        raise ValidationError(
            message=(
                f"Minority target class has only {minority_count} sample(s). At least 4 samples per "
                f"class are required to populate stratified train, validation, and test splits."
            ),
            module="ml",
            code="INSUFFICIENT_MINORITY_CLASS_SAMPLES",
            details={"negative_count": neg_count, "positive_count": pos_count},
        )

    # Profile feature columns
    feature_df = df_valid.drop(columns=[target_column])
    profile = profile_dataframe(feature_df, StudyDesign(dataset.study_design))
    cols_meta = {c["name"]: c for c in profile["columns"]}

    requested_drops = set(drop_columns or [])
    unknown_drops = requested_drops - set(feature_df.columns)
    if unknown_drops:
        raise ValidationError(
            message=f"drop_columns contains unknown column(s): {sorted(unknown_drops)}",
            module="ml",
            code="UNKNOWN_DROP_COLUMNS",
        )

    dropped_columns: list[dict[str, str]] = []
    retained_features: list[str] = []

    for col in feature_df.columns:
        meta = cols_meta[col]
        if col in requested_drops:
            dropped_columns.append({"column": col, "reason": "user_excluded"})
            continue
        if exclude_constant_columns and meta["is_constant"]:
            dropped_columns.append({"column": col, "reason": "constant_column"})
            continue
        if exclude_detected_identifiers and meta["is_potential_identifier"]:
            dropped_columns.append({"column": col, "reason": "detected_identifier"})
            continue
        if feature_df[col].isna().all():
            dropped_columns.append({"column": col, "reason": "all_missing"})
            continue
        retained_features.append(col)

    if not retained_features:
        raise ValidationError(
            message="No usable feature columns remain after exclusions.",
            module="ml",
            code="NO_FEATURES_REMAINING",
            details={"dropped_columns": dropped_columns},
        )

    X = feature_df[retained_features].copy()
    numeric_features = [
        c
        for c in retained_features
        if (pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c]))
        or is_numeric_string_series(X[c])
    ]
    categorical_features = [c for c in retained_features if c not in numeric_features]
    X = normalize_feature_types(X, numeric_features, categorical_features)

    # Evaluate data-driven leakage strictly on the 70% training slice so holdout test data never leaks
    X_diag, _, y_diag, _ = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=random_state,
        stratify=y,
    )
    leakage_diagnostics = diagnose_feature_leakage(
        X=X_diag,
        y=y_diag,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        study_design=dataset.study_design,
        target_name=target_column,
    )
    for d in leakage_diagnostics:
        d["status"] = (
            "blocked_until_excluded"
            if d["category"] == "confirmed_deterministic_proxy"
            else "warning"
            if d["suspected_leakage"]
            else "retained"
        )

    confirmed_leakage_columns = [
        d["column"]
        for d in leakage_diagnostics
        if d["category"] == "confirmed_deterministic_proxy"
    ]
    suspicious_leakage_columns = [
        d["column"]
        for d in leakage_diagnostics
        if d["category"] in ("suspicious", "temporal_contextual_review")
    ]

    for d in leakage_diagnostics:
        if d["suspected_leakage"] and d["reason"] not in warnings:
            warnings.append(d["reason"])

    imbalance_ratio = round(max(neg_count, pos_count) / max(minority_count, 1), 2)
    if imbalance_ratio >= 3.0:
        warnings.append(
            f"Class imbalance detected ({imbalance_ratio}:1); balanced class/sample weights and PR-AUC optimization will be applied."
        )

    # Train split is 70% of total rows -> expected minority samples in train
    est_train_minority = max(2, int(round(minority_count * 0.70)))
    desired_folds = 3 if training_mode == TrainingMode.FAST else 5
    cv_folds = min(desired_folds, est_train_minority)
    if cv_folds < desired_folds:
        warnings.append(
            f"Reduced cross-validation folds from {desired_folds} to {cv_folds} due to minority class size ({minority_count})."
        )

    class_distribution = {
        "negative_count": neg_count,
        "positive_count": pos_count,
        "positive_pct": round((pos_count / total_rows) * 100, 2),
        "imbalance_ratio": imbalance_ratio,
    }

    summary = MLValidationSummary(
        valid=True,
        dataset_id=dataset.id,
        dataset_name=dataset.name,
        study_design=dataset.study_design,
        target_column=target_column,
        target_mapping=target_mapping,
        total_rows=total_rows,
        dropped_missing_target_rows=target_mapping["dropped_missing_target_rows"],
        retained_features=retained_features,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        dropped_columns=dropped_columns,
        class_distribution=class_distribution,
        cv_folds=cv_folds,
        warnings=warnings,
        leakage_diagnostics=leakage_diagnostics,
        confirmed_leakage_columns=confirmed_leakage_columns,
        suspicious_leakage_columns=suspicious_leakage_columns,
    )

    id_drop = next((d["column"] for d in dropped_columns if d["reason"] == "detected_identifier"), None)
    if id_drop and id_drop in df_valid.columns:
        raw_ids = df_valid[id_drop].fillna("").astype(str).str.strip()
        record_ids = pd.Series(
            [v if v else f"Record #{i + 1}" for i, v in enumerate(raw_ids.tolist())],
            index=X.index,
        )
    else:
        # A sample keeps original row positions so labels still match the uploaded file
        positions = X.index if sample_warning else range(len(X))
        record_ids = pd.Series([f"Record #{i + 1}" for i in positions], index=X.index)

    prepared = PreparedMLData(
        X=X,
        y=y,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        feature_columns=retained_features,
        target_mapping=target_mapping,
        dropped_columns=dropped_columns,
        cv_folds=cv_folds,
        warnings=warnings,
        record_ids=record_ids,
        identifier_column=id_drop,
        leakage_diagnostics=leakage_diagnostics,
        confirmed_leakage_columns=confirmed_leakage_columns,
        suspicious_leakage_columns=suspicious_leakage_columns,
    )
    return prepared, summary
