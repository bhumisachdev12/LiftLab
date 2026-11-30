from __future__ import annotations

import re
from typing import Any, Optional

import numpy as np
import pandas as pd

from app.schemas.dataset import StudyDesign

# Explicit temporal/post-outcome naming clues requiring contextual review
EXPLICIT_TEMPORAL_EXACT = {
    "leakage",
    "future_outcome",
    "conversion_time",
    "converted_at",
    "churn_date",
    "cancel_date",
    "cancellation_date",
    "closed_at",
    "settled_at",
    "outcome_date",
}

EXPLICIT_TEMPORAL_PREFIXES = ("post_", "after_", "future_", "outcome_")

# Post-outcome monetary/event terms — flagged as contextual review when paired with signal
CONTEXTUAL_POST_OUTCOME_TERMS = {
    "revenue",
    "total_revenue",
    "order_value",
    "gmv",
    "payout",
    "refund",
    "refund_amount",
    "chargeback",
    "profit",
    "net_revenue",
    "conversion_value",
    "purchase_amount",
}


def detect_temporal_name_hint(
    col_name: str,
    study_design: StudyDesign | str,
) -> tuple[bool, str | None, str | None]:
    """Check column name for explicit post-outcome or temporal terminology."""
    raw = str(col_name).strip()
    low = raw.lower()
    design_val = study_design.value if isinstance(study_design, StudyDesign) else str(study_design)

    if design_val == StudyDesign.OBSERVATIONAL.value and low == "duration":
        return (
            True,
            "explicit_temporal",
            "Column 'duration' is typically known only after contact/outcome; review before pre-outcome prediction.",
        )

    if low in EXPLICIT_TEMPORAL_EXACT or low.startswith(EXPLICIT_TEMPORAL_PREFIXES):
        return (
            True,
            "explicit_temporal",
            f"Column '{raw}' name suggests post-outcome or future-timestamp information; verify temporal order.",
        )

    tokens = set(re.split(r"[^a-z0-9]+", low))
    if low in CONTEXTUAL_POST_OUTCOME_TERMS or (tokens & CONTEXTUAL_POST_OUTCOME_TERMS):
        return (
            True,
            "contextual_post_outcome",
            f"Column '{raw}' often represents a post-conversion monetary/outcome metric; confirm it is recorded before the target event.",
        )

    return False, None, None


def _compute_numeric_univariate_signals(
    series: pd.Series, y: pd.Series
) -> dict[str, Any]:
    from sklearn.metrics import roc_auc_score

    from sklearn.feature_selection import mutual_info_classif

    num = pd.to_numeric(series, errors="coerce")
    mask = num.notna() & y.notna()
    vals = num.loc[mask].to_numpy(dtype=float)
    y_sub = y.loc[mask].to_numpy(dtype=int)

    if len(vals) < 15 or len(np.unique(y_sub)) < 2 or np.std(vals) == 0:
        return {
            "roc_auc": None,
            "mutual_info": 0.0,
            "pearson_r": 0.0,
            "zero_nonzero_exact": False,
            "deterministic_separation": False,
            "exact_binary_copy": False,
        }

    raw_auc = float(roc_auc_score(y_sub, vals))
    auc = round(max(raw_auc, 1.0 - raw_auc), 4)
    pearson_r = round(abs(float(np.corrcoef(vals, y_sub)[0, 1])), 4)
    mi = round(float(mutual_info_classif(vals.reshape(-1, 1), y_sub, random_state=42)[0]), 4)

    v0 = vals[y_sub == 0]
    v1 = vals[y_sub == 1]
    zero_nonzero_exact = False
    if len(v0) >= 5 and len(v1) >= 5:
        v0_all_zero = bool(np.all(v0 == 0.0))
        v1_all_zero = bool(np.all(v1 == 0.0))
        v0_all_nonzero = bool(np.all(v0 > 0.0) or np.all(v0 < 0.0))
        v1_all_nonzero = bool(np.all(v1 > 0.0) or np.all(v1 < 0.0))
        if (v0_all_zero and v1_all_nonzero) or (v1_all_zero and v0_all_nonzero):
            zero_nonzero_exact = True

    exact_binary_copy = bool(
        np.all(np.isin(vals, [0.0, 1.0]))
        and (np.array_equal(vals.astype(int), y_sub) or np.array_equal(1 - vals.astype(int), y_sub))
    )

    deterministic_separation = False
    if len(v0) >= 4 and len(v1) >= 4:
        if float(np.max(v0)) < float(np.min(v1)) or float(np.max(v1)) < float(np.min(v0)):
            deterministic_separation = True

    return {
        "roc_auc": auc,
        "mutual_info": mi,
        "pearson_r": pearson_r,
        "zero_nonzero_exact": zero_nonzero_exact,
        "deterministic_separation": deterministic_separation,
        "exact_binary_copy": exact_binary_copy,
    }


def _compute_categorical_univariate_signals(
    series: pd.Series, y: pd.Series
) -> dict[str, Any]:
    from sklearn.model_selection import StratifiedKFold

    from sklearn.metrics import roc_auc_score

    from sklearn.feature_selection import mutual_info_classif

    mask = series.notna() & y.notna()
    cats = series.loc[mask].astype(str)
    y_sub = y.loc[mask].to_numpy(dtype=int)
    n = len(cats)

    if n < 15 or len(np.unique(y_sub)) < 2:
        return {
            "roc_auc": None,
            "mutual_info": 0.0,
            "pearson_r": None,
            "zero_nonzero_exact": False,
            "deterministic_separation": False,
            "exact_binary_copy": False,
        }

    nunique = int(cats.nunique())
    # High-cardinality quasi-IDs are excluded upstream, guard here as well
    if nunique <= 1 or nunique > max(30, int(0.40 * n)):
        return {
            "roc_auc": None,
            "mutual_info": 0.0,
            "pearson_r": None,
            "zero_nonzero_exact": False,
            "deterministic_separation": False,
            "exact_binary_copy": False,
        }

    # Out-of-fold smoothed target encoding so rare categories never inflate AUC artificially
    oof_probs = np.full(n, float(np.mean(y_sub)), dtype=float)
    min_cls = int(min((y_sub == 0).sum(), (y_sub == 1).sum()))
    n_splits = min(3, min_cls)
    if n_splits >= 2:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        global_mean = float(np.mean(y_sub))
        for tr_idx, va_idx in skf.split(np.zeros(n), y_sub):
            tr_df = pd.DataFrame({"c": cats.iloc[tr_idx].values, "y": y_sub[tr_idx]})
            stats = tr_df.groupby("c")["y"].agg(["count", "mean"])
            smooth = (stats["count"] * stats["mean"] + 5.0 * global_mean) / (stats["count"] + 5.0)
            oof_probs[va_idx] = cats.iloc[va_idx].map(smooth).fillna(global_mean).to_numpy()
        raw_auc = float(roc_auc_score(y_sub, oof_probs))
        auc = round(max(raw_auc, 1.0 - raw_auc), 4)
    else:
        auc = None

    codes, _ = pd.factorize(cats)
    mi = round(
        float(mutual_info_classif(codes.reshape(-1, 1), y_sub, discrete_features=True, random_state=42)[0]),
        4,
    )

    # Check if every category value belongs exclusively to one class (low/moderate cardinality)
    ct = pd.crosstab(cats, y_sub)
    pure_categories = bool(
        nunique <= max(12, int(0.15 * n))
        and (ct.min(axis=1) == 0).all()
        and (auc is not None and auc >= 0.995)
    )

    return {
        "roc_auc": auc,
        "mutual_info": mi,
        "pearson_r": None,
        "zero_nonzero_exact": False,
        "deterministic_separation": pure_categories,
        "exact_binary_copy": bool(pure_categories and nunique == 2),
    }


def diagnose_feature_leakage(
    X: pd.DataFrame,
    y: pd.Series,
    numeric_features: list[str],
    categorical_features: list[str],
    study_design: StudyDesign | str,
    target_name: str = "target",
) -> list[dict[str, Any]]:
    """
    Evaluate every feature on training observations only and classify into:
      - confirmed_deterministic_proxy (severity: critical)
      - suspicious (severity: high)
      - temporal_contextual_review (severity: medium)
      - potentially_predictive (severity: info)
    Returns diagnostics for all features with actionable signals or warnings.
    """
    diagnostics: list[dict[str, Any]] = []
    num_set = set(numeric_features)

    for col in list(X.columns):
        if col in num_set:
            sig = _compute_numeric_univariate_signals(X[col], y)
        else:
            sig = _compute_categorical_univariate_signals(X[col], y)

        has_name_hint, hint_kind, hint_msg = detect_temporal_name_hint(col, study_design)
        auc = sig["roc_auc"]
        mi = sig["mutual_info"]
        pearson_r = sig["pearson_r"]
        zero_nz = sig["zero_nonzero_exact"]
        det_sep = sig["deterministic_separation"]
        exact_copy = sig["exact_binary_copy"]

        # 1. Confirmed deterministic target proxies (structural proof, not AUC alone)
        is_confirmed = bool(
            exact_copy
            or (zero_nz and (auc is not None and auc >= 0.999))
            or (pearson_r is not None and pearson_r >= 0.995)
            or (det_sep and (auc is not None and auc >= 0.995) and (has_name_hint or mi >= 0.30))
        )

        # 2. Suspicious features (very strong statistical anomaly / near-perfect correlation)
        is_suspicious = bool(
            not is_confirmed
            and (
                (pearson_r is not None and pearson_r >= 0.98)
                or (
                    auc is not None
                    and auc >= 0.985
                    and (mi >= 0.35 or has_name_hint)
                )
            )
        )

        # 3. Temporal / contextual review (name clue with at least minimal relationship, or explicit temporal prefix)
        is_temporal_review = bool(
            not is_confirmed
            and not is_suspicious
            and has_name_hint
            and (
                hint_kind == "explicit_temporal"
                or (auc is not None and auc >= 0.58)
                or mi >= 0.015
            )
        )

        # 4. Legitimate predictive feature (notice: high ROC-AUC alone lands here, NOT flagged as leakage!)
        is_predictive = bool(
            not is_confirmed
            and not is_suspicious
            and not is_temporal_review
            and ((auc is not None and auc >= 0.65) or mi >= 0.02)
        )

        if not (is_confirmed or is_suspicious or is_temporal_review or is_predictive):
            continue

        evidence_parts = []
        if auc is not None:
            evidence_parts.append(f"ROC-AUC={auc:.3f}")
        if mi > 0:
            evidence_parts.append(f"MI={mi:.3f}")
        if pearson_r is not None and pearson_r > 0:
            evidence_parts.append(f"|r|={pearson_r:.3f}")
        evidence_str = ", ".join(evidence_parts)

        if is_confirmed:
            if zero_nz:
                why = (
                    f"Deterministically separates '{target_name}' ({evidence_str}): "
                    f"one outcome class is strictly zero while the other is strictly non-zero."
                )
            elif exact_copy:
                why = f"Exact deterministic copy/mapping of target '{target_name}' ({evidence_str})."
            else:
                why = f"Deterministically separates '{target_name}' with zero class overlap ({evidence_str})."
            diagnostics.append({
                "column": col,
                "category": "confirmed_deterministic_proxy",
                "severity": "critical",
                "suspected_leakage": True,
                "blocks_silent_training": True,
                "reason": f"Potential target leakage (confirmed proxy) on '{col}': {why}",
                "investigation_hint": (
                    f"Exclude '{col}' before training; it encodes '{target_name}' after the outcome occurs."
                ),
                "metrics": sig,
            })
        elif is_suspicious:
            diagnostics.append({
                "column": col,
                "category": "suspicious",
                "severity": "high",
                "suspected_leakage": True,
                "blocks_silent_training": False,
                "reason": (
                    f"Potential target leakage: feature '{col}' has unusually tight separation "
                    f"with '{target_name}' ({evidence_str})."
                ),
                "investigation_hint": (
                    f"Verify '{col}' is available before '{target_name}' happens; exclude it if recorded post-outcome."
                ),
                "metrics": sig,
            })
        elif is_temporal_review:
            diagnostics.append({
                "column": col,
                "category": "temporal_contextual_review",
                "severity": "medium",
                "suspected_leakage": True,
                "blocks_silent_training": False,
                "reason": (
                    f"Temporal/contextual review for '{col}': {hint_msg}"
                    + (f" ({evidence_str})" if evidence_str else "")
                ),
                "investigation_hint": (
                    f"Confirm '{col}' reflects pre-outcome behavior rather than post-outcome data."
                ),
                "metrics": sig,
            })
        else:
            diagnostics.append({
                "column": col,
                "category": "potentially_predictive",
                "severity": "info",
                "suspected_leakage": False,
                "blocks_silent_training": False,
                "reason": f"'{col}' shows predictive association with '{target_name}' ({evidence_str}).",
                "investigation_hint": "Retained as a predictive feature.",
                "metrics": sig,
            })

    return diagnostics


def audit_ml_artifact_leakage(
    feature_columns: list[str],
    test_metrics: Optional[dict[str, Any]] = None,
    confirmed_leakage_columns: Optional[list[str]] = None,
    dataset_profile: Optional[dict[str, Any]] = None,
) -> tuple[bool, Optional[str], list[str]]:
    """
    Non-destructive read-time audit for persisted ML runs/models.
    Detects whether a saved model used confirmed or suspicious post-outcome target proxies
    so historical benchmark runs remain preserved in storage while clearly flagged in UI/API.
    """
    test_roc = (test_metrics or {}).get("roc_auc")
    test_acc = (test_metrics or {}).get("accuracy")
    feats = [str(f) for f in (feature_columns or [])]

    flagged: list[str] = []
    for c in confirmed_leakage_columns or []:
        if c in feats and c not in flagged:
            flagged.append(c)

    if dataset_profile:
        for col_meta in dataset_profile.get("columns") or []:
            cname = col_meta.get("name")
            if (
                cname in feats
                and col_meta.get("suspected_leakage")
                and col_meta.get("leakage_severity") in {"critical", "high"}
                and cname not in flagged
            ):
                flagged.append(cname)

    # Catch legacy profiles saved before data-driven profiler checks
    if test_roc is not None and float(test_roc) >= 0.995:
        for f in feats:
            has_hint, _, _ = detect_temporal_name_hint(f, StudyDesign.OBSERVATIONAL)
            if has_hint and f not in flagged:
                flagged.append(f)

    if flagged or (test_roc is not None and float(test_roc) >= 0.999 and test_acc is not None and float(test_acc) >= 0.999):
        cols_desc = ", ".join(f"'{c}'" for c in flagged) if flagged else "a near-deterministic proxy feature"
        note = (
            f"Affected by target leakage ({cols_desc}). "
            "Preserved for auditability only — do not use as a valid predictive benchmark."
        )
        return True, note, flagged

    return False, None, []

