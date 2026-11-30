import math
from typing import Any

import numpy as np
import pandas as pd

from app.schemas.dataset import DatasetOrigin, ExperimentDesign, StudyDesign

STUDY_DESIGN_RULES: dict[StudyDesign, dict[str, Any]] = {
    StudyDesign.OBSERVATIONAL: {
        "allowed_engines": ["ml"],
        "notice": (
            "Observational dataset: approved for Predictive ML only. "
            "Blocked from causal A/B, Sequential, and Bandit endpoints."
        ),
    },
    StudyDesign.RANDOMIZED: {
        "allowed_engines": ["ab_test", "sequential", "ml"],
        "notice": (
            "Randomized experimental dataset: approved for Classical A/B Testing "
            "and Sequential Hypothesis Testing."
        ),
    },
    StudyDesign.SEQUENTIAL: {
        "allowed_engines": ["sequential", "ab_test"],
        "notice": (
            "Incremental sequential dataset: approved for Sequential Hypothesis "
            "Testing and fixed-horizon A/B evaluation."
        ),
    },
    StudyDesign.BANDIT: {
        "allowed_engines": ["bandit"],
        "notice": (
            "Multi-arm reward dataset: approved for Multi-Armed Bandit traffic "
            "optimization simulation/evaluation."
        ),
    },
}


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        fval = float(value)
        if math.isnan(fval) or math.isinf(fval):
            return None
        return round(fval, 6)
    except (TypeError, ValueError):
        return None


def _to_json_primitive(value: Any) -> Any:
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        fval = float(value)
        return None if (math.isnan(fval) or math.isinf(fval)) else fval
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if pd.isna(value):
        return None
    return value if isinstance(value, (str, int, float, bool)) else str(value)


TARGET_NAME_PRIORITY = (
    "target",
    "label",
    "churn",
    "churned",
    "converted",
    "conversion",
    "default",
    "defaulted",
    "fraud",
    "outcome",
    "subscribed",
    "y",
)


def is_numeric_string_series(series: pd.Series) -> bool:
    """Detect numeric columns stored as object/string due to whitespace or formatting."""
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    non_null = series.dropna()
    if len(non_null) < 10 or non_null.nunique() <= 2:
        return False
    cleaned = non_null.astype(str).str.strip()
    cleaned = cleaned[~cleaned.str.lower().isin({"", "nan", "null", "na", "none"})]
    if len(cleaned) < 10:
        return False
    parsed = pd.to_numeric(cleaned, errors="coerce")
    return float(parsed.notna().mean()) >= 0.90


def _target_candidate_sort_key(col_name: str, col_index: int, total_cols: int) -> tuple[int, int]:
    low = col_name.strip().lower()
    for rank, kw in enumerate(TARGET_NAME_PRIORITY):
        if low == kw or low.endswith(f"_{kw}") or low.startswith(f"{kw}_"):
            return (0, rank)
    # Prefer columns closer to the end of the table if no target keyword matches
    return (1, total_cols - col_index)


def _infer_column_type(series: pd.Series, is_identifier: bool) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if is_identifier and not pd.api.types.is_float_dtype(series):
        return "identifier"
    if pd.api.types.is_numeric_dtype(series) or is_numeric_string_series(series):
        return "numeric"
    return "categorical"


def _detect_leakage_hint(col_name: str, study_design: StudyDesign) -> tuple[bool, str | None]:
    from app.engines.ml.leakage import detect_temporal_name_hint

    flagged, _, reason = detect_temporal_name_hint(col_name, study_design)
    return flagged, reason


def profile_dataframe(
    df: pd.DataFrame,
    study_design: StudyDesign,
    dataset_classification: str | None = None,
    dataset_origin: DatasetOrigin = DatasetOrigin.REAL,
    experiment_design: ExperimentDesign = ExperimentDesign.NOT_APPLICABLE,
) -> dict[str, Any]:
    """Generate a dataset-agnostic profile with dtypes, missingness, IDs, and target candidates."""
    row_count = int(len(df))
    column_count = int(df.shape[1])
    duplicate_rows = int(df.duplicated().sum())
    memory_estimate = int(df.memory_usage(deep=True).sum())

    binary_candidates: list[str] = []
    constant_columns: list[str] = []
    identifier_columns: list[str] = []
    high_missing_columns: list[str] = []
    leakage_warnings: list[str] = []
    warnings: list[str] = []
    columns_profile: list[dict[str, Any]] = []

    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        missing_pct = round((missing_count / row_count) * 100, 2) if row_count > 0 else 0.0
        non_null = series.dropna()
        unique_count = int(non_null.nunique())
        non_null_len = len(non_null)
        unique_ratio = round(unique_count / non_null_len, 4) if non_null_len > 0 else 0.0

        is_constant = unique_count <= 1
        lowered_name = str(col).strip().lower()
        name_looks_like_id = (
            lowered_name == "id"
            or lowered_name.endswith("_id")
            or lowered_name.startswith("id_")
            or lowered_name
            in {
                "uuid",
                "customerid",
                "userid",
                "accountid",
                "recordid",
                "customer_id",
                "user_id",
                "record_id",
                "account_id",
            }
        )
        is_numeric_str = is_numeric_string_series(series)
        is_numeric_feature_like = (
            (pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series))
            or is_numeric_str
        )

        is_potential_identifier = bool(
            (
                unique_ratio > 0.95
                and non_null_len >= 20
                and not is_numeric_feature_like
            )
            or (name_looks_like_id and unique_ratio > 0.80 and non_null_len >= 10)
        )

        inferred_type = _infer_column_type(series, is_potential_identifier)

        is_binary_candidate = unique_count == 2
        binary_values: list[str] | None = None
        positive_class_pct: float | None = None
        if is_binary_candidate:
            binary_candidates.append(str(col))
            vc = non_null.astype(str).value_counts()
            sorted_vals = sorted(vc.index.tolist())
            binary_values = sorted_vals
            minority_count = int(vc.min())
            positive_class_pct = round((minority_count / non_null_len) * 100, 2)

        suspected_leakage, leakage_reason = _detect_leakage_hint(str(col), study_design)
        if suspected_leakage and leakage_reason:
            leakage_warnings.append(leakage_reason)

        if is_constant:
            constant_columns.append(str(col))
        if is_potential_identifier:
            identifier_columns.append(str(col))
        if missing_pct >= 30.0:
            high_missing_columns.append(str(col))

        numeric_summary = None
        top_values = None
        if inferred_type == "numeric":
            num_vals = pd.to_numeric(
                non_null.astype(str).str.strip().replace({"": np.nan}),
                errors="coerce",
            ).dropna()
            if len(num_vals) > 0:
                numeric_summary = {
                    "min": _safe_float(num_vals.min()),
                    "max": _safe_float(num_vals.max()),
                    "mean": _safe_float(num_vals.mean()),
                    "median": _safe_float(num_vals.median()),
                    "std": _safe_float(num_vals.std()),
                }
        else:
            vc = non_null.astype(str).value_counts().head(5)
            top_values = [
                {"value": str(idx), "count": int(cnt)} for idx, cnt in vc.items()
            ]

        columns_profile.append(
            {
                "name": str(col),
                "inferred_type": inferred_type,
                "pandas_dtype": str(series.dtype),
                "missing_count": missing_count,
                "missing_pct": missing_pct,
                "unique_count": unique_count,
                "unique_ratio": unique_ratio,
                "is_constant": is_constant,
                "is_potential_identifier": is_potential_identifier,
                "is_binary_candidate": is_binary_candidate,
                "binary_values": binary_values,
                "positive_class_pct": positive_class_pct,
                "suspected_leakage": suspected_leakage,
                "leakage_reason": leakage_reason,
                "leakage_severity": "medium" if suspected_leakage else None,
                "leakage_category": "temporal_contextual_review" if suspected_leakage else None,
                "numeric_summary": numeric_summary,
                "top_values": top_values,
            }
        )

    if constant_columns:
        warnings.append(
            f"Constant columns detected (will be dropped in ML): {', '.join(constant_columns)}"
        )
    if identifier_columns:
        warnings.append(
            f"Potential identifier columns detected: {', '.join(identifier_columns)}"
        )
    if high_missing_columns:
        warnings.append(
            f"Columns with >=30% missing values: {', '.join(high_missing_columns)}"
        )
    if duplicate_rows > 0:
        warnings.append(f"{duplicate_rows} exact duplicate row(s) detected.")

    preview_df = df.head(5)
    preview_rows = [
        {str(k): _to_json_primitive(v) for k, v in row.items()}
        for row in preview_df.to_dict(orient="records")
    ]

    col_positions = {str(col): idx for idx, col in enumerate(df.columns)}
    total_cols = len(df.columns)
    ordered_binary_candidates = sorted(
        binary_candidates,
        key=lambda c: _target_candidate_sort_key(c, col_positions.get(c, 0), total_cols),
    )

    leakage_diagnostics: list[dict[str, Any]] = []
    if row_count >= 20 and ordered_binary_candidates:
        from app.engines.ml.leakage import diagnose_feature_leakage

        primary_target = ordered_binary_candidates[0]
        raw_t = df[primary_target]
        valid_mask = raw_t.notna()
        if int(valid_mask.sum()) >= 20:
            clean_t = raw_t.loc[valid_mask].astype(str).str.strip()
            t_vc = clean_t.value_counts()
            if len(t_vc) == 2:
                # Map minority or hinted positive class to 1
                pos_tok = next(
                    (v for v in t_vc.index if v.lower() in {"1", "1.0", "true", "yes", "y", "churn", "churned", "converted"}),
                    str(t_vc.idxmin()),
                )
                y_prof = (clean_t == pos_tok).astype(int)
                if int(min((y_prof == 0).sum(), (y_prof == 1).sum())) >= 4:
                    cand_cols = [
                        c["name"]
                        for c in columns_profile
                        if c["name"] != primary_target
                        and not c["is_constant"]
                        and not c["is_potential_identifier"]
                    ]
                    if cand_cols:
                        num_cols = [c["name"] for c in columns_profile if c["name"] in cand_cols and c["inferred_type"] == "numeric"]
                        cat_cols = [c["name"] for c in columns_profile if c["name"] in cand_cols and c["inferred_type"] != "numeric"]
                        X_prof = df.loc[valid_mask, cand_cols].copy()
                        for nc in num_cols:
                            X_prof[nc] = pd.to_numeric(X_prof[nc], errors="coerce")
                        leakage_diagnostics = diagnose_feature_leakage(
                            X=X_prof,
                            y=y_prof,
                            numeric_features=num_cols,
                            categorical_features=cat_cols,
                            study_design=study_design,
                            target_name=primary_target,
                        )
                        diag_by_col = {d["column"]: d for d in leakage_diagnostics}
                        for col_meta in columns_profile:
                            d = diag_by_col.get(col_meta["name"])
                            if d and d["suspected_leakage"]:
                                col_meta["suspected_leakage"] = True
                                col_meta["leakage_reason"] = d["reason"]
                                col_meta["leakage_severity"] = d["severity"]
                                col_meta["leakage_category"] = d["category"]
                                col_meta["leakage_target_candidate"] = primary_target
                                if d["reason"] not in leakage_warnings:
                                    leakage_warnings.append(d["reason"])
                        critical_cols = [d["column"] for d in leakage_diagnostics if d["category"] == "confirmed_deterministic_proxy"]
                        if critical_cols:
                            warnings.append(
                                f"Confirmed target leakage against '{primary_target}': {', '.join(critical_cols)}."
                            )

    experiment_quality: dict[str, Any] | None = None
    if study_design in (StudyDesign.RANDOMIZED, StudyDesign.SEQUENTIAL):
        from app.services.ab_cleaning import assess_randomized_experiment_quality

        experiment_quality = assess_randomized_experiment_quality(df)
        for err in experiment_quality["blocking_errors"]:
            warnings.append(f"[Blocking] {err['message']}")
        for warn in experiment_quality["warnings"]:
            warnings.append(f"[Warning] {warn['message']}")

    rules = STUDY_DESIGN_RULES[study_design]
    effective_classification = dataset_classification or f"{dataset_origin.value}:{experiment_design.value}"
    return {
        "row_count": row_count,
        "column_count": column_count,
        "duplicate_rows": duplicate_rows,
        "memory_estimate_bytes": memory_estimate,
        "study_design": study_design.value,
        "dataset_origin": dataset_origin.value,
        "experiment_design": experiment_design.value,
        "dataset_classification": effective_classification,
        "allowed_engines": rules["allowed_engines"],
        "methodology_notice": rules["notice"],
        "binary_target_candidates": ordered_binary_candidates,
        "constant_columns": constant_columns,
        "identifier_columns": identifier_columns,
        "high_missing_columns": high_missing_columns,
        "leakage_warnings": leakage_warnings,
        "leakage_diagnostics": leakage_diagnostics,
        "experiment_quality": experiment_quality,
        "warnings": warnings,
        "columns": columns_profile,
        "preview_rows": preview_rows,
    }
