from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from app.core.errors import ValidationError


@dataclass
class CumulativeCheckpoint:
    step: int
    label: str
    control_n: int
    control_conversions: int
    treatment_n: int
    treatment_conversions: int


TIMESTAMP_COL_HINTS = (
    "timestamp",
    "time",
    "date",
    "datetime",
    "created_at",
    "assigned_at",
    "event_time",
    "ts",
)


def _series_looks_datetime_like(col_name: str, str_series: pd.Series) -> bool:
    low_name = str(col_name).strip().lower()
    if low_name in TIMESTAMP_COL_HINTS or any(
        tok in low_name for tok in ("timestamp", "datetime", "_date", "_time", "_at")
    ):
        return True
    sample = str_series.head(50)
    return bool(sample.str.contains(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}:\d{2}", regex=True).any())


def _normalize_binary(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)
    num = pd.to_numeric(series, errors="coerce")
    if num.isna().any():
        raise ValidationError(
            message="Conversion column must contain only binary values (0 or 1).",
            module="sequential",
            code="INVALID_CONVERSION_VALUES",
        )
    if not set(num.unique().tolist()).issubset({0, 1, 0.0, 1.0}):
        raise ValidationError(
            message="Conversion column must contain only 0 and 1.",
            module="sequential",
            code="INVALID_CONVERSION_VALUES",
        )
    return num.astype(int)


def build_checkpoints_from_dataframe(
    df: pd.DataFrame,
    group_column: str,
    control_label: str,
    treatment_label: str,
    conversion_column: str,
    checkpoint_column: Optional[str] = None,
    num_checkpoints: int = 10,
    user_id_column: Optional[str] = None,
) -> list[CumulativeCheckpoint]:
    """Validate incremental dataset and aggregate into ordered cumulative checkpoints."""
    if df.empty or len(df) < 4:
        raise ValidationError(
            message="Sequential dataset must contain at least 4 observations.",
            module="sequential",
            code="INSUFFICIENT_OBSERVATIONS",
        )
    if control_label == treatment_label:
        raise ValidationError(
            message="Control label and treatment label must be distinct.",
            module="sequential",
            code="IDENTICAL_GROUP_LABELS",
        )

    required = [group_column, conversion_column]
    if user_id_column:
        required.append(user_id_column)
    if checkpoint_column and checkpoint_column in df.columns:
        required.append(checkpoint_column)
    elif checkpoint_column and checkpoint_column not in df.columns and checkpoint_column != "checkpoint":
        raise ValidationError(
            message=f"Checkpoint column '{checkpoint_column}' not found in dataset.",
            module="sequential",
            code="CHECKPOINT_COLUMN_NOT_FOUND",
            details={"available_columns": df.columns.tolist()},
        )

    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValidationError(
            message=f"Missing required column(s): {', '.join(missing_cols)}",
            module="sequential",
            code="MISSING_REQUIRED_COLUMNS",
        )

    null_cols = [c for c in required if df[c].isna().any()]
    if null_cols:
        raise ValidationError(
            message=f"Missing values detected in column(s): {', '.join(null_cols)}",
            module="sequential",
            code="MISSING_VALUES",
        )

    work = df.copy()
    work[group_column] = work[group_column].astype(str).str.strip()
    work[conversion_column] = _normalize_binary(work[conversion_column])

    if user_id_column and work[user_id_column].duplicated().any():
        raise ValidationError(
            message=f"Duplicate user IDs detected in '{user_id_column}'.",
            module="sequential",
            code="DUPLICATE_USER_IDS",
        )

    unexpected_groups = sorted(set(work[group_column].unique()) - {control_label, treatment_label})
    if unexpected_groups:
        raise ValidationError(
            message=f"Unexpected group assignment(s): {unexpected_groups}.",
            module="sequential",
            code="INVALID_GROUP_ASSIGNMENT",
        )
    if work[group_column].nunique() < 2:
        raise ValidationError(
            message="Both control and treatment groups must be present.",
            module="sequential",
            code="EMPTY_EXPERIMENT_GROUP",
        )

    has_ckpt_col = bool(checkpoint_column and checkpoint_column in work.columns)
    if has_ckpt_col:
        ck_series = work[checkpoint_column]
        if pd.api.types.is_numeric_dtype(ck_series):
            ordered_keys = sorted(ck_series.unique().tolist())
            if len(ordered_keys) < 2:
                raise ValidationError(
                    message="At least 2 distinct checkpoints are required in checkpoint column.",
                    module="sequential",
                    code="INSUFFICIENT_CHECKPOINTS",
                )
            batches = [(str(k), work[ck_series == k]) for k in ordered_keys]
        elif pd.api.types.is_datetime64_any_dtype(ck_series):
            if ck_series.isna().any():
                raise ValidationError(
                    message=f"Invalid or missing timestamps detected in '{checkpoint_column}'.",
                    module="sequential",
                    code="INVALID_TIMESTAMPS",
                )
            work = work.assign(_parsed_ts=ck_series).sort_values("_parsed_ts", kind="mergesort")
            n_unique_ts = int(work["_parsed_ts"].nunique())
            if n_unique_ts < 2:
                raise ValidationError(
                    message="At least 2 distinct timestamps are required in checkpoint column.",
                    module="sequential",
                    code="INSUFFICIENT_CHECKPOINTS",
                )
            if n_unique_ts <= 50:
                ordered_keys = work["_parsed_ts"].drop_duplicates().tolist()
                batches = [(str(k), work[work["_parsed_ts"] == k]) for k in ordered_keys]
            else:
                n_splits = min(num_checkpoints, len(work) // 2)
                if n_splits < 2:
                    raise ValidationError(
                        message="Dataset too small to partition into 2 chronological checkpoints.",
                        module="sequential",
                        code="INSUFFICIENT_CHECKPOINTS",
                    )
                splits = np.array_split(work, n_splits)
                batches = [(f"Window {idx + 1}", part) for idx, part in enumerate(splits)]
        else:
            str_vals = ck_series.astype(str).str.strip()
            num_parsed = pd.to_numeric(str_vals, errors="coerce")
            if num_parsed.notna().all():
                work = work.assign(_parsed_num=num_parsed)
                ordered_nums = sorted(work["_parsed_num"].unique().tolist())
                if len(ordered_nums) < 2:
                    raise ValidationError(
                        message="At least 2 distinct checkpoints are required in checkpoint column.",
                        module="sequential",
                        code="INSUFFICIENT_CHECKPOINTS",
                    )
                batches = [(str(k), work[work["_parsed_num"] == k]) for k in ordered_nums]
            else:
                dt_parsed = pd.to_datetime(str_vals, errors="coerce", format="mixed")
                is_dt_like = _series_looks_datetime_like(checkpoint_column, str_vals) or dt_parsed.notna().any()
                if is_dt_like:
                    invalid_mask = dt_parsed.isna()
                    if invalid_mask.any():
                        bad_samples = str_vals[invalid_mask].unique().tolist()[:5]
                        raise ValidationError(
                            message=(
                                f"Invalid timestamp(s) detected in checkpoint column '{checkpoint_column}': "
                                f"{bad_samples}."
                            ),
                            module="sequential",
                            code="INVALID_TIMESTAMPS",
                            details={"invalid_examples": bad_samples},
                        )
                    work = work.assign(_parsed_ts=dt_parsed, _raw_label=str_vals).sort_values(
                        "_parsed_ts", kind="mergesort"
                    )
                    n_unique_ts = int(work["_parsed_ts"].nunique())
                    if n_unique_ts < 2:
                        raise ValidationError(
                            message="At least 2 distinct timestamps are required in checkpoint column.",
                            module="sequential",
                            code="INSUFFICIENT_CHECKPOINTS",
                        )
                    if n_unique_ts <= 50:
                        ordered_ts = work["_parsed_ts"].drop_duplicates().tolist()
                        batches = []
                        for ts_val in ordered_ts:
                            sub = work[work["_parsed_ts"] == ts_val]
                            lbl = str(sub["_raw_label"].iloc[0])
                            batches.append((lbl, sub))
                    else:
                        n_splits = min(num_checkpoints, len(work) // 2)
                        if n_splits < 2:
                            raise ValidationError(
                                message="Dataset too small to partition into 2 chronological checkpoints.",
                                module="sequential",
                                code="INSUFFICIENT_CHECKPOINTS",
                            )
                        splits = np.array_split(work, n_splits)
                        batches = [(f"Window {idx + 1}", part) for idx, part in enumerate(splits)]
                else:
                    ordered_keys = list(dict.fromkeys(str_vals.tolist()))
                    if len(ordered_keys) < 2:
                        raise ValidationError(
                            message="At least 2 distinct checkpoints are required in checkpoint column.",
                            module="sequential",
                            code="INSUFFICIENT_CHECKPOINTS",
                        )
                    batches = [(str(k), work[str_vals == k]) for k in ordered_keys]
    else:
        n_splits = min(num_checkpoints, len(work) // 2)
        if n_splits < 2:
            raise ValidationError(
                message="Dataset too small to partition into 2 sequential checkpoints.",
                module="sequential",
                code="INSUFFICIENT_CHECKPOINTS",
            )
        splits = np.array_split(work, n_splits)
        batches = [(f"Batch {idx + 1}", part) for idx, part in enumerate(splits)]

    checkpoints: list[CumulativeCheckpoint] = []
    cum_c_n = 0
    cum_c_conv = 0
    cum_t_n = 0
    cum_t_conv = 0

    for idx, (label, batch) in enumerate(batches, start=1):
        ctrl = batch[batch[group_column] == control_label]
        trt = batch[batch[group_column] == treatment_label]
        cum_c_n += int(len(ctrl))
        cum_c_conv += int(ctrl[conversion_column].sum())
        cum_t_n += int(len(trt))
        cum_t_conv += int(trt[conversion_column].sum())
        checkpoints.append(
            CumulativeCheckpoint(
                step=idx,
                label=label,
                control_n=cum_c_n,
                control_conversions=cum_c_conv,
                treatment_n=cum_t_n,
                treatment_conversions=cum_t_conv,
            )
        )

    return checkpoints


def build_checkpoints_from_inputs(
    raw_checkpoints: list[dict],
    are_cumulative: bool = False,
) -> list[CumulativeCheckpoint]:
    """Validate incremental or cumulative checkpoint summaries into cumulative form."""
    if len(raw_checkpoints) < 2:
        raise ValidationError(
            message="At least 2 checkpoints are required for sequential monitoring.",
            module="sequential",
            code="INSUFFICIENT_CHECKPOINTS",
        )

    out: list[CumulativeCheckpoint] = []
    cum_c_n = cum_c_conv = cum_t_n = cum_t_conv = 0

    for idx, ck in enumerate(raw_checkpoints, start=1):
        c_n = int(ck["control_n"])
        c_conv = int(ck["control_conversions"])
        t_n = int(ck["treatment_n"])
        t_conv = int(ck["treatment_conversions"])
        if c_conv > c_n or t_conv > t_n:
            raise ValidationError(
                message=f"Checkpoint '{ck['label']}' has conversions exceeding sample size.",
                module="sequential",
                code="INVALID_CONVERSION_COUNTS",
            )

        if are_cumulative:
            if c_n < cum_c_n or c_conv < cum_c_conv or t_n < cum_t_n or t_conv < cum_t_conv:
                raise ValidationError(
                    message=f"Cumulative checkpoint '{ck['label']}' counts cannot decrease below previous checkpoint.",
                    module="sequential",
                    code="NON_MONOTONIC_CHECKPOINTS",
                )
            cum_c_n, cum_c_conv, cum_t_n, cum_t_conv = c_n, c_conv, t_n, t_conv
        else:
            cum_c_n += c_n
            cum_c_conv += c_conv
            cum_t_n += t_n
            cum_t_conv += t_conv

        out.append(
            CumulativeCheckpoint(
                step=idx,
                label=str(ck["label"]),
                control_n=cum_c_n,
                control_conversions=cum_c_conv,
                treatment_n=cum_t_n,
                treatment_conversions=cum_t_conv,
            )
        )

    if out[-1].control_n == 0 or out[-1].treatment_n == 0:
        raise ValidationError(
            message="Sequential checkpoints must accumulate observations in both control and treatment.",
            module="sequential",
            code="EMPTY_EXPERIMENT_GROUP",
        )

    return out
