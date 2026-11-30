from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

USER_ID_CANDIDATES = (
    "user_id",
    "userid",
    "visitor_id",
    "customer_id",
    "account_id",
    "client_id",
    "member_id",
    "id",
)

GROUP_COLUMN_CANDIDATES = (
    "group",
    "variant",
    "assigned_variant",
    "experiment_group",
    "test_group",
    "ab_group",
    "assignment",
    "arm",
    "treatment",
    "cohort",
)

CONVERSION_COLUMN_CANDIDATES = (
    "converted",
    "conversion",
    "outcome",
    "target",
    "success",
    "purchased",
)

EXPOSURE_COLUMN_CANDIDATES = (
    "landing_page",
    "page",
    "experience",
    "exposed_page",
    "exposed_variant",
    "actual_page",
    "shown_page",
    "exposure",
)

STANDARD_CONTROL_ALIASES = {"0", "control", "ctrl", "old", "old_page", "baseline", "a", "false"}
STANDARD_TREATMENT_ALIASES = {"1", "treatment", "trt", "variant", "new", "new_page", "b", "true"}


def _pick_first_matching_column(columns: list[str], candidates: tuple[str, ...]) -> Optional[str]:
    lower_map = {str(c).strip().lower(): str(c) for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _is_missing_series(series: pd.Series) -> pd.Series:
    mask = series.isna()
    if series.dtype == object or pd.api.types.is_string_dtype(series):
        stripped = series.astype(str).str.strip()
        mask = mask | stripped.eq("") | stripped.str.lower().isin({"nan", "none", "null", "na"})
    return mask


def detect_assignment_exposure_mismatch(
    df: pd.DataFrame,
    group_col: str,
    exposure_col: str,
) -> Optional[dict[str, Any]]:
    """Detect off-diagonal mismatches between assigned group and observed exposure column."""
    if group_col not in df.columns or exposure_col not in df.columns:
        return None
    if group_col == exposure_col:
        return None

    g_missing = _is_missing_series(df[group_col])
    e_missing = _is_missing_series(df[exposure_col])
    valid_mask = ~(g_missing | e_missing)
    if int(valid_mask.sum()) < 4:
        return None

    g_vals = df.loc[valid_mask, group_col].astype(str).str.strip()
    e_vals = df.loc[valid_mask, exposure_col].astype(str).str.strip()
    if g_vals.nunique() != 2 or e_vals.nunique() < 2 or e_vals.nunique() > 5:
        return None

    ct = pd.crosstab(g_vals, e_vals)
    modal_exposure: dict[str, str] = {}
    for g_label in ct.index:
        modal_exposure[str(g_label)] = str(ct.loc[g_label].idxmax())

    # Companion inconsistency is clearest when the two groups dominantly map to distinct exposures
    if len(set(modal_exposure.values())) < 2:
        return None

    expected_exp = g_vals.map(modal_exposure)
    mismatch_mask = e_vals != expected_exp
    mismatch_count = int(mismatch_mask.sum())
    if mismatch_count <= 0:
        return None

    total_checked = int(len(g_vals))
    breakdown: dict[str, int] = {}
    mismatched_pairs = (
        pd.DataFrame({"group": g_vals[mismatch_mask], "exposure": e_vals[mismatch_mask]})
        .value_counts()
    )
    for (g_lab, e_lab), cnt in mismatched_pairs.items():
        breakdown[f"{g_lab} -> {e_lab}"] = int(cnt)

    return {
        "assignment_column": group_col,
        "exposure_column": exposure_col,
        "dominant_mapping": modal_exposure,
        "mismatch_count": mismatch_count,
        "checked_rows": total_checked,
        "mismatch_pct": round((mismatch_count / total_checked) * 100.0, 4),
        "breakdown": breakdown,
    }


def assess_randomized_experiment_quality(df: pd.DataFrame) -> dict[str, Any]:
    """Inspect a dataset declared as randomized without modifying or deleting any user rows."""
    from scipy.stats import chisquare

    columns = [str(c) for c in df.columns]
    row_count = int(len(df))

    user_id_col = _pick_first_matching_column(columns, USER_ID_CANDIDATES)
    group_col = _pick_first_matching_column(columns, GROUP_COLUMN_CANDIDATES)
    conversion_col = _pick_first_matching_column(columns, CONVERSION_COLUMN_CANDIDATES)
    exposure_col = _pick_first_matching_column(columns, EXPOSURE_COLUMN_CANDIDATES)

    blocking_errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    checks: list[dict[str, Any]] = []

    def add_issue(issue: dict[str, Any]) -> None:
        if issue.get("blocking"):
            blocking_errors.append(issue)
        else:
            warnings.append(issue)

    # 1. Duplicate & missing user_id check
    if user_id_col:
        uid_series = df[user_id_col]
        uid_missing = int(_is_missing_series(uid_series).sum())
        if uid_missing > 0:
            add_issue(
                {
                    "code": "MISSING_USER_IDS",
                    "severity": "error",
                    "blocking": True,
                    "column": user_id_col,
                    "title": f"Missing user identifiers in '{user_id_col}'",
                    "message": (
                        f"{uid_missing:,} row(s) are missing a user ID in '{user_id_col}'. "
                        "A/B testing requires non-null user identifiers when a user ID column is present."
                    ),
                    "affected_rows": uid_missing,
                }
            )
            checks.append({"check": "User ID completeness", "status": "FAIL", "details": f"{uid_missing:,} missing"})
        else:
            checks.append({"check": "User ID completeness", "status": "PASS", "details": f"No missing values in '{user_id_col}'"})

        non_null_uids = uid_series[~_is_missing_series(uid_series)]
        dup_rows = int(non_null_uids.duplicated().sum())
        if dup_rows > 0:
            dup_unique_users = int((non_null_uids.value_counts() > 1).sum())
            add_issue(
                {
                    "code": "DUPLICATE_USER_IDS",
                    "severity": "error",
                    "blocking": True,
                    "column": user_id_col,
                    "title": f"Duplicate user IDs detected in '{user_id_col}'",
                    "message": (
                        f"{dup_rows:,} duplicate row(s) across {dup_unique_users:,} repeated user ID(s) detected in '{user_id_col}'. "
                        "Clean and deduplicate upstream before running A/B testing; LiftLab does not silently delete records."
                    ),
                    "affected_rows": dup_rows,
                    "duplicate_users": dup_unique_users,
                }
            )
            checks.append(
                {
                    "check": "Unique user IDs",
                    "status": "FAIL",
                    "details": f"{dup_rows:,} duplicate row(s) across {dup_unique_users:,} user(s)",
                }
            )
        else:
            checks.append({"check": "Unique user IDs", "status": "PASS", "details": f"{len(non_null_uids):,} unique users"})
    else:
        add_issue(
            {
                "code": "USER_ID_COLUMN_NOT_DETECTED",
                "severity": "warning",
                "blocking": False,
                "column": None,
                "title": "No user identifier column auto-detected",
                "message": (
                    "Could not auto-detect a user ID column (e.g. user_id). Duplicate-user checks require selecting "
                    "a user ID column when configuring an A/B test."
                ),
                "affected_rows": 0,
            }
        )

    # 2. Assignment column checks (missing values, invalid labels, SRM)
    srm_result: Optional[dict[str, Any]] = None
    exposure_consistency: Optional[dict[str, Any]] = None

    if group_col:
        grp_raw = df[group_col]
        grp_missing_mask = _is_missing_series(grp_raw)
        grp_missing = int(grp_missing_mask.sum())
        if grp_missing > 0:
            add_issue(
                {
                    "code": "MISSING_ASSIGNMENT_VALUES",
                    "severity": "error",
                    "blocking": True,
                    "column": group_col,
                    "title": f"Missing group assignments in '{group_col}'",
                    "message": (
                        f"{grp_missing:,} row(s) have missing assignment values in '{group_col}'. "
                        "Missing group assignments block randomized A/B execution."
                    ),
                    "affected_rows": grp_missing,
                }
            )
            checks.append({"check": "Assignment completeness", "status": "FAIL", "details": f"{grp_missing:,} missing"})
        else:
            checks.append({"check": "Assignment completeness", "status": "PASS", "details": f"No missing values in '{group_col}'"})

        non_null_grp = grp_raw[~grp_missing_mask].astype(str).str.strip()
        raw_labels = sorted(non_null_grp.unique().tolist())
        norm_labels = sorted(non_null_grp.str.lower().unique().tolist())

        if len(raw_labels) < 2 or len(norm_labels) < 2:
            add_issue(
                {
                    "code": "INVALID_GROUP_LABELS",
                    "severity": "error",
                    "blocking": True,
                    "column": group_col,
                    "title": f"Invalid treatment/control labels in '{group_col}'",
                    "message": (
                        f"Expected at least 2 distinct assignment groups in '{group_col}', found {len(raw_labels)}: "
                        f"{raw_labels[:8]}{'...' if len(raw_labels) > 8 else ''}."
                    ),
                    "affected_rows": row_count,
                    "observed_labels": raw_labels[:12],
                }
            )
            checks.append({"check": "Treatment/control labels", "status": "FAIL", "details": f"Found {len(raw_labels)} unique values"})
        elif len(raw_labels) > 2 or len(norm_labels) > 2:
            add_issue(
                {
                    "code": "MULTI_ARM_GROUP_LABELS",
                    "severity": "warning",
                    "blocking": False,
                    "column": group_col,
                    "title": f"Multi-arm assignment column '{group_col}' ({len(raw_labels)} arms)",
                    "message": (
                        f"Found {len(raw_labels)} distinct groups in '{group_col}': "
                        f"{raw_labels[:8]}{'...' if len(raw_labels) > 8 else ''}. "
                        "Select one Control and one Treatment arm to run a pairwise A/B comparison; unselected arms will be excluded."
                    ),
                    "affected_rows": row_count,
                    "observed_labels": raw_labels[:12],
                }
            )
            checks.append({"check": "Treatment/control labels", "status": "WARN", "details": f"{len(raw_labels)} arms (pairwise selection required)"})
        else:
            checks.append({"check": "Treatment/control labels", "status": "PASS", "details": f"{raw_labels[0]} vs {raw_labels[1]}"})
            known_alias_pair = (
                set(norm_labels).issubset(STANDARD_CONTROL_ALIASES | STANDARD_TREATMENT_ALIASES)
            )
            if not known_alias_pair:
                add_issue(
                    {
                        "code": "NONSTANDARD_GROUP_LABELS",
                        "severity": "warning",
                        "blocking": False,
                        "column": group_col,
                        "title": f"Verify group labels in '{group_col}'",
                        "message": (
                            f"Found 2 group labels ({raw_labels[0]}, {raw_labels[1]}) that do not use standard control/treatment naming. "
                            "Confirm which label is the baseline control in A/B Testing."
                        ),
                        "affected_rows": 0,
                        "observed_labels": raw_labels,
                    }
                )

            # Sample Ratio Mismatch check against 50/50 split
            vc = non_null_grp.value_counts()
            n_total = int(vc.sum())
            if n_total >= 10:
                ctrl_key = next((k for k in vc.index if k.lower() in STANDARD_CONTROL_ALIASES), str(vc.index[0]))
                trt_key = next((k for k in vc.index if k != ctrl_key), str(vc.index[1]))
                n_c = int(vc[ctrl_key])
                n_t = int(vc[trt_key])
                chi2, p_val = chisquare(np.array([n_c, n_t], dtype=float), np.array([n_total / 2.0, n_total / 2.0], dtype=float))
                srm_detected = bool(float(p_val) < 0.05)
                srm_result = {
                    "column": group_col,
                    "labels": {ctrl_key: n_c, trt_key: n_t},
                    "total_rows_checked": n_total,
                    "chi_square": round(float(chi2), 4),
                    "p_value": round(float(p_val), 6),
                    "srm_detected": srm_detected,
                    "expected_ratio": 0.5,
                }
                if srm_detected:
                    add_issue(
                        {
                            "code": "SAMPLE_RATIO_MISMATCH",
                            "severity": "warning",
                            "blocking": False,
                            "column": group_col,
                            "title": "Sample Ratio Mismatch (SRM) warning (50/50 check)",
                            "message": (
                                f"Observed split {ctrl_key}={n_c:,} ({n_c/n_total:.2%}) vs {trt_key}={n_t:,} ({n_t/n_total:.2%}) "
                                f"deviates from 50/50 (chi2={float(chi2):.4f}, p={float(p_val):.6f}). "
                                "If the intended traffic split was unequal (e.g. 70/30), adjust expected split or check randomization logging."
                            ),
                            "affected_rows": n_total,
                            "srm": srm_result,
                        }
                    )
                    checks.append({"check": "Sample Ratio Mismatch (50/50)", "status": "WARNING", "details": f"chi2={float(chi2):.4f}, p={float(p_val):.6f}"})
                else:
                    checks.append({"check": "Sample Ratio Mismatch (50/50)", "status": "PASS", "details": f"chi2={float(chi2):.4f}, p={float(p_val):.6f}"})

            # Assignment vs exposure consistency
            if exposure_col and exposure_col != group_col:
                mismatch = detect_assignment_exposure_mismatch(df, group_col, exposure_col)
                if mismatch is not None:
                    exposure_consistency = mismatch
                    add_issue(
                        {
                            "code": "ASSIGNMENT_EXPOSURE_MISMATCH",
                            "severity": "warning",
                            "blocking": False,
                            "column": exposure_col,
                            "title": f"Assignment vs. exposure inconsistency ('{group_col}' vs '{exposure_col}')",
                            "message": (
                                f"{mismatch['mismatch_count']:,} row(s) ({mismatch['mismatch_pct']:.2f}%) show a mismatch between "
                                f"assigned '{group_col}' and exposed '{exposure_col}' (breakdown: {mismatch['breakdown']}). "
                                "Clean mismatched exposures upstream before trusting causal treatment effects."
                            ),
                            "affected_rows": mismatch["mismatch_count"],
                            "details": mismatch,
                        }
                    )
                    checks.append(
                        {
                            "check": f"Assignment vs exposure ({group_col} vs {exposure_col})",
                            "status": "WARNING",
                            "details": f"{mismatch['mismatch_count']:,} mismatched row(s) ({mismatch['mismatch_pct']:.2f}%)",
                        }
                    )
                else:
                    checks.append(
                        {
                            "check": f"Assignment vs exposure ({group_col} vs {exposure_col})",
                            "status": "PASS",
                            "details": "100% aligned",
                        }
                    )
    else:
        add_issue(
            {
                "code": "ASSIGNMENT_COLUMN_UNIDENTIFIED",
                "severity": "warning",
                "blocking": False,
                "column": None,
                "title": "Group assignment column not auto-detected",
                "message": (
                    "Could not auto-detect an assignment column (e.g. group, variant, arm). "
                    "You will need to select the group column manually in A/B Testing."
                ),
                "affected_rows": 0,
            }
        )

    # 3. Conversion / outcome column checks
    if conversion_col:
        conv_raw = df[conversion_col]
        conv_missing_mask = _is_missing_series(conv_raw)
        conv_missing = int(conv_missing_mask.sum())
        if conv_missing > 0:
            add_issue(
                {
                    "code": "MISSING_CONVERSION_VALUES",
                    "severity": "error",
                    "blocking": True,
                    "column": conversion_col,
                    "title": f"Missing conversion outcomes in '{conversion_col}'",
                    "message": (
                        f"{conv_missing:,} row(s) have missing conversion outcomes in '{conversion_col}'. "
                        "Missing outcomes block A/B hypothesis testing."
                    ),
                    "affected_rows": conv_missing,
                }
            )
            checks.append({"check": "Conversion outcome completeness", "status": "FAIL", "details": f"{conv_missing:,} missing"})
        else:
            checks.append({"check": "Conversion outcome completeness", "status": "PASS", "details": f"No missing values in '{conversion_col}'"})

        non_null_conv = conv_raw[~conv_missing_mask]
        if len(non_null_conv) > 0:
            if pd.api.types.is_bool_dtype(non_null_conv):
                invalid_conv_count = 0
            else:
                num_conv = pd.to_numeric(non_null_conv, errors="coerce")
                valid_binary = num_conv.notna() & num_conv.isin([0, 1, 0.0, 1.0])
                invalid_conv_count = int((~valid_binary).sum())
            if invalid_conv_count > 0:
                add_issue(
                    {
                        "code": "INVALID_CONVERSION_VALUES",
                        "severity": "error",
                        "blocking": True,
                        "column": conversion_col,
                        "title": f"Non-binary conversion values in '{conversion_col}'",
                        "message": (
                            f"{invalid_conv_count:,} row(s) in '{conversion_col}' are not binary 0/1 conversion values."
                        ),
                        "affected_rows": invalid_conv_count,
                    }
                )
                checks.append({"check": "Binary conversion values", "status": "FAIL", "details": f"{invalid_conv_count:,} non-binary row(s)"})
            else:
                checks.append({"check": "Binary conversion values", "status": "PASS", "details": "{0, 1}"})
    else:
        add_issue(
            {
                "code": "CONVERSION_COLUMN_UNIDENTIFIED",
                "severity": "warning",
                "blocking": False,
                "column": None,
                "title": "Conversion outcome column not auto-detected",
                "message": (
                    "Could not auto-detect a binary conversion column (e.g. converted, outcome). "
                    "Select the outcome column manually in A/B Testing."
                ),
                "affected_rows": 0,
            }
        )

    return {
        "evaluated": True,
        "has_blocking_errors": len(blocking_errors) > 0,
        "has_warnings": len(warnings) > 0,
        "detected_columns": {
            "user_id": user_id_col,
            "group": group_col,
            "conversion": conversion_col,
            "exposure": exposure_col,
        },
        "blocking_errors": blocking_errors,
        "warnings": warnings,
        "checks": checks,
        "srm": srm_result,
        "exposure_consistency": exposure_consistency,
    }


def clean_ab_data_reference(
    input_csv: Path,
    output_csv: Path,
    report_json_path: Optional[Path] = None,
    user_id_column: str = "user_id",
    group_column: str = "group",
    landing_page_column: str = "landing_page",
    control_label: str = "control",
    control_page: str = "old_page",
    treatment_label: str = "treatment",
    treatment_page: str = "new_page",
) -> dict[str, Any]:
    """Reproducibly clean a Kaggle-style ab_data.csv without modifying the source file."""
    from scipy.stats import chisquare

    src = Path(input_csv).resolve()
    dst = Path(output_csv).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Source CSV not found: {src}")
    if src == dst:
        raise ValueError("Refusing to overwrite the original CSV; output_csv must be a separate path.")

    df = pd.read_csv(src)
    required = {user_id_column, group_column, landing_page_column}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required column(s) for cleaning: {missing}")

    initial_rows = int(len(df))
    initial_unique_users = int(df[user_id_column].nunique())
    initial_duplicate_rows = initial_rows - initial_unique_users

    ctrl_aligned = (df[group_column] == control_label) & (df[landing_page_column] == control_page)
    trt_aligned = (df[group_column] == treatment_label) & (df[landing_page_column] == treatment_page)
    aligned_mask = ctrl_aligned | trt_aligned

    ctrl_mismatch_count = int(((df[group_column] == control_label) & (df[landing_page_column] != control_page)).sum())
    trt_mismatch_count = int(((df[group_column] == treatment_label) & (df[landing_page_column] != treatment_page)).sum())
    other_group_count = int((~df[group_column].isin([control_label, treatment_label])).sum())
    total_mismatched_removed = initial_rows - int(aligned_mask.sum())

    aligned_df = df.loc[aligned_mask].copy()
    aligned_rows = int(len(aligned_df))

    # Deduplicate remaining aligned rows using user_id (keep first chronological/row entry)
    dup_aligned_mask = aligned_df.duplicated(subset=[user_id_column], keep="first")
    duplicate_user_ids_after_alignment = [
        int(x) if isinstance(x, (int, np.integer)) else str(x)
        for x in aligned_df.loc[dup_aligned_mask, user_id_column].tolist()
    ]
    duplicate_rows_removed_after_alignment = int(dup_aligned_mask.sum())

    cleaned_df = aligned_df.loc[~dup_aligned_mask].reset_index(drop=True)
    final_rows = int(len(cleaned_df))

    # Verification assertions on cleaned dataset
    final_unique_users = int(cleaned_df[user_id_column].nunique())
    unique_user_ids_verified = bool(final_unique_users == final_rows and not cleaned_df[user_id_column].duplicated().any())

    vc = cleaned_df[group_column].value_counts()
    control_count = int(vc.get(control_label, 0))
    treatment_count = int(vc.get(treatment_label, 0))
    group_counts_verified = bool(
        (control_count + treatment_count == final_rows)
        and int(((cleaned_df[group_column] == control_label) & (cleaned_df[landing_page_column] != control_page)).sum()) == 0
        and int(((cleaned_df[group_column] == treatment_label) & (cleaned_df[landing_page_column] != treatment_page)).sum()) == 0
    )

    chi2_stat, p_val = chisquare(
        np.array([control_count, treatment_count], dtype=float),
        np.array([final_rows / 2.0, final_rows / 2.0], dtype=float),
    )

    conversion_summary: dict[str, Any] = {}
    if "converted" in cleaned_df.columns:
        for grp in (control_label, treatment_label):
            sub = cleaned_df.loc[cleaned_df[group_column] == grp, "converted"]
            conversion_summary[grp] = {
                "users": int(len(sub)),
                "conversions": int(sub.sum()),
                "conversion_rate": round(float(sub.mean()), 6) if len(sub) > 0 else 0.0,
            }

    dst.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(dst, index=False)

    report: dict[str, Any] = {
        "source_csv": str(src),
        "cleaned_csv": str(dst),
        "cleaning_rules": [
            f"Retain {control_label} rows where {landing_page_column} == '{control_page}'",
            f"Retain {treatment_label} rows where {landing_page_column} == '{treatment_page}'",
            f"Deduplicate using '{user_id_column}' (keep='first')",
        ],
        "input_summary": {
            "total_rows": initial_rows,
            "unique_user_ids": initial_unique_users,
            "raw_duplicate_user_rows": initial_duplicate_rows,
        },
        "removed_records": {
            "mismatched_exposure_rows": total_mismatched_removed,
            "control_with_wrong_page": ctrl_mismatch_count,
            "treatment_with_wrong_page": trt_mismatch_count,
            "unexpected_group_rows": other_group_count,
            "duplicate_user_rows_after_alignment": duplicate_rows_removed_after_alignment,
            "deduplicated_user_ids_after_alignment": duplicate_user_ids_after_alignment,
            "total_rows_removed": initial_rows - final_rows,
        },
        "cleaned_summary": {
            "aligned_rows_before_dedup": aligned_rows,
            "final_rows": final_rows,
            "unique_user_ids": final_unique_users,
            "unique_user_ids_verified": unique_user_ids_verified,
            "group_counts": {
                control_label: control_count,
                treatment_label: treatment_count,
            },
            "group_counts_verified": group_counts_verified,
            "srm_50_50": {
                "chi_square": round(float(chi2_stat), 4),
                "p_value": round(float(p_val), 6),
                "srm_detected": bool(float(p_val) < 0.05),
                "passed": bool(float(p_val) >= 0.05),
            },
            "conversion_summary": conversion_summary,
        },
    }

    if report_json_path is not None:
        rpath = Path(report_json_path).resolve()
        rpath.parent.mkdir(parents=True, exist_ok=True)
        rpath.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["report_json"] = str(rpath)

    return report
