from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd

from app.core.errors import ValidationError


@dataclass
class ValidatedABData:
    df: pd.DataFrame
    control_df: pd.DataFrame
    treatment_df: pd.DataFrame
    control_n: int
    treatment_n: int
    srm_result: dict[str, Any]
    validation_checks: list[dict[str, Any]]
    warnings: list[str]
    group_sample_sizes: dict[str, int]
    excluded_groups: dict[str, int]


def _normalize_binary_conversion(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any():
        raise ValidationError(
            message="Conversion column must contain only binary values (0 or 1).",
            module="ab_testing",
            code="INVALID_CONVERSION_VALUES",
        )
    unique_vals = set(numeric.unique().tolist())
    if not unique_vals.issubset({0, 1, 0.0, 1.0}):
        raise ValidationError(
            message=(
                f"Conversion column must contain only 0 and 1; found {sorted(unique_vals)[:10]}."
            ),
            module="ab_testing",
            code="INVALID_CONVERSION_VALUES",
            details={"unexpected_values": [float(v) for v in sorted(unique_vals)[:10]]},
        )
    return numeric.astype(int)


def validate_ab_dataframe(
    df: pd.DataFrame,
    group_column: str,
    control_label: str,
    treatment_label: str,
    conversion_column: str,
    user_id_column: Optional[str] = None,
    guardrail_columns: Optional[list[str]] = None,
    segment_columns: Optional[list[str]] = None,
    expected_control_ratio: float = 0.5,
    alpha: float = 0.05,
    srm_alpha: float = 0.001,
    allow_multi_arm_subset: bool = False,
) -> ValidatedABData:
    """Validate randomized A/B dataset structure, groups, uniqueness, and SRM."""
    from scipy.stats import chisquare

    if df.empty:
        raise ValidationError(
            message="Experiment dataset is empty.",
            module="ab_testing",
            code="EMPTY_DATASET",
        )

    if group_column == conversion_column:
        raise ValidationError(
            message=(
                f"Assignment column '{group_column}' and conversion outcome column "
                f"'{conversion_column}' must be different."
            ),
            module="ab_testing",
            code="IDENTICAL_GROUP_AND_CONVERSION_COLUMNS",
        )

    if user_id_column and (user_id_column == group_column or user_id_column == conversion_column):
        raise ValidationError(
            message="User ID column must be distinct from assignment and conversion columns.",
            module="ab_testing",
            code="INVALID_COLUMN_MAPPING",
        )

    if control_label == treatment_label:
        raise ValidationError(
            message="Control label and treatment label must be distinct.",
            module="ab_testing",
            code="IDENTICAL_GROUP_LABELS",
        )

    required_cols = [group_column, conversion_column]
    if user_id_column:
        required_cols.append(user_id_column)
    for col in (guardrail_columns or []) + (segment_columns or []):
        if col not in required_cols:
            required_cols.append(col)

    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValidationError(
            message=f"Missing required column(s): {', '.join(missing_cols)}",
            module="ab_testing",
            code="MISSING_REQUIRED_COLUMNS",
            details={"missing_columns": missing_cols, "available_columns": df.columns.tolist()},
        )

    core_cols = [group_column, conversion_column] + ([user_id_column] if user_id_column else [])
    null_counts = {c: int(df[c].isna().sum()) for c in core_cols if df[c].isna().any()}
    if null_counts:
        raise ValidationError(
            message=f"Missing values detected in required column(s): {null_counts}",
            module="ab_testing",
            code="MISSING_VALUES",
            details={"null_counts": null_counts},
        )

    work = df.copy()
    work[group_column] = work[group_column].astype(str).str.strip()
    work[conversion_column] = _normalize_binary_conversion(work[conversion_column])

    if user_id_column:
        duplicate_users = int(work[user_id_column].duplicated().sum())
        if duplicate_users > 0:
            raise ValidationError(
                message=f"Duplicate user IDs detected ({duplicate_users} duplicate row(s)) in '{user_id_column}'.",
                module="ab_testing",
                code="DUPLICATE_USER_IDS",
                details={"duplicate_count": duplicate_users},
            )

    observed_counts = work[group_column].value_counts().to_dict()
    group_sample_sizes = {str(k): int(v) for k, v in observed_counts.items()}
    observed_groups = set(group_sample_sizes.keys())
    expected_groups = {control_label, treatment_label}

    missing_selected = sorted(expected_groups - observed_groups)
    if missing_selected:
        raise ValidationError(
            message=(
                f"Selected assignment group(s) {missing_selected} not found in '{group_column}'. "
                f"Available groups: {sorted(observed_groups)}."
            ),
            module="ab_testing",
            code="INVALID_GROUP_ASSIGNMENT",
            details={
                "missing_groups": missing_selected,
                "available_groups": sorted(observed_groups),
                "group_sample_sizes": group_sample_sizes,
            },
        )

    unexpected_groups = sorted(observed_groups - expected_groups)
    excluded_groups: dict[str, int] = {}
    if unexpected_groups:
        if not allow_multi_arm_subset:
            raise ValidationError(
                message=(
                    f"Expected exactly 2 distinct assignment groups in '{group_column}', "
                    f"found {len(observed_groups)}: {sorted(observed_groups)}. "
                    f"Explicitly select two groups to compare or fix assignment labels."
                ),
                module="ab_testing",
                code="INVALID_GROUP_ASSIGNMENT",
                details={
                    "unexpected_groups": unexpected_groups,
                    "expected_groups": [control_label, treatment_label],
                    "group_sample_sizes": group_sample_sizes,
                },
            )
        excluded_groups = {g: group_sample_sizes[g] for g in unexpected_groups}
        work = work[work[group_column].isin([control_label, treatment_label])].copy()

    if work[group_column].nunique() < 2:
        raise ValidationError(
            message="Both control and treatment groups must contain observations.",
            module="ab_testing",
            code="EMPTY_EXPERIMENT_GROUP",
        )

    control_df = work[work[group_column] == control_label].copy()
    treatment_df = work[work[group_column] == treatment_label].copy()

    control_n = int(len(control_df))
    treatment_n = int(len(treatment_df))
    if control_n < 2 or treatment_n < 2:
        raise ValidationError(
            message="Each experiment group must contain at least 2 observations.",
            module="ab_testing",
            code="INSUFFICIENT_GROUP_SIZE",
            details={"control_n": control_n, "treatment_n": treatment_n},
        )

    # Sample Ratio Mismatch (Chi-square goodness-of-fit)
    total_n = control_n + treatment_n
    expected_c = total_n * expected_control_ratio
    expected_t = total_n * (1.0 - expected_control_ratio)
    srm_stat, srm_p = chisquare(
        f_obs=np.array([control_n, treatment_n], dtype=float),
        f_exp=np.array([expected_c, expected_t], dtype=float),
    )
    srm_passed = bool(float(srm_p) >= srm_alpha)
    srm_result = {
        "observed_control": control_n,
        "observed_treatment": treatment_n,
        "expected_control": round(float(expected_c), 2),
        "expected_treatment": round(float(expected_t), 2),
        "expected_control_ratio": expected_control_ratio,
        "srm_alpha": srm_alpha,
        "chi_square": round(float(srm_stat), 4),
        "p_value": round(float(srm_p), 6),
        "srm_detected": not srm_passed,
        "passed": srm_passed,
    }

    c_succ = int(control_df[conversion_column].sum())
    c_fail = control_n - c_succ
    t_succ = int(treatment_df[conversion_column].sum())
    t_fail = treatment_n - t_succ
    normal_approx_ok = min(c_succ, c_fail, t_succ, t_fail) >= 10

    warnings: list[str] = []
    if not srm_passed:
        warnings.append(
            f"Sample Ratio Mismatch detected (Chi-square={float(srm_stat):.4f}, p={float(srm_p):.6f}). "
            "Investigate randomization or logging integrity before acting on results."
        )
    if not normal_approx_ok:
        warnings.append(
            "Small outcome cell count (<10 successes or failures in at least one group); "
            "interpret asymptotic Z-test cautiously alongside Newcombe and bootstrap CIs."
        )

    # Non-destructive check for companion assignment/exposure inconsistencies (e.g., group vs landing_page)
    from app.services.ab_cleaning import EXPOSURE_COLUMN_CANDIDATES, detect_assignment_exposure_mismatch

    exclude_set = set(core_cols) | set(guardrail_columns or []) | set(segment_columns or [])
    exposure_mismatch: Optional[dict[str, Any]] = None
    for cand in EXPOSURE_COLUMN_CANDIDATES:
        matched_col = next(
            (c for c in work.columns if str(c).strip().lower() == cand and c not in exclude_set),
            None,
        )
        if matched_col is not None:
            exposure_mismatch = detect_assignment_exposure_mismatch(work, group_column, str(matched_col))
            if exposure_mismatch is not None:
                warnings.append(
                    f"Possible assignment/exposure inconsistency between '{group_column}' and '{matched_col}': "
                    f"{exposure_mismatch['mismatch_count']:,} row(s) ({exposure_mismatch['mismatch_pct']:.2f}%) "
                    f"deviate from dominant pairing ({exposure_mismatch['breakdown']}). "
                    "Records were preserved intact; clean mismatched rows upstream before causal sign-off."
                )
            break

    checks = [
        {"component": "Required columns", "status": "PASS", "details": ", ".join(core_cols)},
        {"component": "No missing values", "status": "PASS", "details": ""},
        {
            "component": "Unique user IDs",
            "status": "PASS" if user_id_column else "SKIPPED",
            "details": user_id_column or "No user_id column specified",
        },
        {"component": "Binary conversion values", "status": "PASS", "details": "{0, 1}"},
        {
            "component": "Valid experiment groups",
            "status": "PASS",
            "details": f"{control_label} vs {treatment_label}",
        },
        {
            "component": "Sample Ratio Mismatch",
            "status": "PASS" if srm_passed else "WARNING",
            "details": f"Chi-square={float(srm_stat):.4f}, p={float(srm_p):.6f}",
        },
        {
            "component": "Assignment vs exposure consistency",
            "status": "WARNING" if exposure_mismatch is not None else "PASS",
            "details": (
                f"{exposure_mismatch['mismatch_count']:,} mismatched row(s) across '{exposure_mismatch['exposure_column']}'"
                if exposure_mismatch is not None
                else "No conflicting companion exposure column detected"
            ),
        },
        {
            "component": "Normal approximation cell counts (>=10)",
            "status": "PASS" if normal_approx_ok else "WARNING",
            "details": f"min_cell={min(c_succ, c_fail, t_succ, t_fail)}",
        },
    ]

    if excluded_groups:
        excluded_desc = ", ".join(f"{k} (n={v:,})" for k, v in excluded_groups.items())
        warnings.append(
            f"Multi-arm pairwise comparison: comparing '{control_label}' vs '{treatment_label}'. "
            f"Excluded arm(s): {excluded_desc}."
        )
        checks.append(
            {
                "component": "Multi-arm pairwise subset",
                "status": "PASS",
                "details": f"Comparing {control_label} vs {treatment_label}; excluded {excluded_desc}",
            }
        )

    return ValidatedABData(
        df=work,
        control_df=control_df,
        treatment_df=treatment_df,
        control_n=control_n,
        treatment_n=treatment_n,
        srm_result=srm_result,
        validation_checks=checks,
        warnings=warnings,
        group_sample_sizes=group_sample_sizes,
        excluded_groups=excluded_groups,
    )
