from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from statsmodels.stats.proportion import proportions_ztest


def evaluate_guardrails(
    control_df: pd.DataFrame,
    treatment_df: pd.DataFrame,
    conversion_column: str,
    guardrail_columns: list[str],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Evaluate binary and continuous guardrail metrics on assigned users with Bonferroni correction."""
    if not guardrail_columns:
        return {"evaluated": False, "metrics": [], "any_significant": False}

    results: list[dict[str, Any]] = []
    n_c = len(control_df)
    n_t = len(treatment_df)

    c_conv = control_df[control_df[conversion_column] == 1]
    t_conv = treatment_df[treatment_df[conversion_column] == 1]

    for col in guardrail_columns:
        c_series = pd.to_numeric(control_df[col], errors="coerce").dropna()
        t_series = pd.to_numeric(treatment_df[col], errors="coerce").dropna()
        if c_series.empty or t_series.empty:
            continue

        unique_vals = set(c_series.unique()).union(set(t_series.unique()))
        is_binary = unique_vals.issubset({0, 1, 0.0, 1.0})

        c_mean = float(c_series.mean())
        t_mean = float(t_series.mean())

        if is_binary:
            stat_raw, p_raw = proportions_ztest(
                np.array([float(t_series.sum()), float(c_series.sum())]),
                np.array([float(len(t_series)), float(len(c_series))]),
            )
            test_name = "Two-proportion Z-test"
        else:
            stat_raw, p_raw = ttest_ind(t_series, c_series, equal_var=False)
            test_name = "Welch's t-test"

        stat_val = float(stat_raw) if np.isfinite(stat_raw) else 0.0
        p_val = float(p_raw) if np.isfinite(p_raw) else 1.0

        c_cond = (
            round(float(pd.to_numeric(c_conv[col], errors="coerce").mean()), 4)
            if len(c_conv) > 0
            else None
        )
        t_cond = (
            round(float(pd.to_numeric(t_conv[col], errors="coerce").mean()), 4)
            if len(t_conv) > 0
            else None
        )

        results.append(
            {
                "metric": col,
                "metric_type": "binary" if is_binary else "continuous",
                "test": test_name,
                "control_mean": round(c_mean, 4),
                "treatment_mean": round(t_mean, 4),
                "difference": round(t_mean - c_mean, 4),
                "conditional_converted_control": c_cond,
                "conditional_converted_treatment": t_cond,
                "test_statistic": round(stat_val, 4),
                "p_value": round(p_val, 6),
                "n_control": int(len(c_series)),
                "n_treatment": int(len(t_series)),
            }
        )

    m = len(results)
    for row in results:
        adj_p = min(row["p_value"] * m, 1.0)
        row["adjusted_p_value"] = round(float(adj_p), 6)
        row["significant"] = bool(adj_p < alpha)

    return {
        "evaluated": True,
        "correction_method": "Bonferroni",
        "metrics": results,
        "any_significant": any(r["significant"] for r in results),
    }
