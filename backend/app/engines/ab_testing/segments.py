from typing import Any, Optional

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportions_ztest


def evaluate_segments(
    df: pd.DataFrame,
    group_column: str,
    control_label: str,
    treatment_label: str,
    conversion_column: str,
    segment_columns: list[str],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute segment-level conversion lifts and Z-tests with Benjamini-Hochberg FDR correction."""
    if not segment_columns:
        return {"evaluated": False, "segments": []}

    rows: list[dict[str, Any]] = []
    for seg_col in segment_columns:
        for seg_val in df[seg_col].dropna().unique().tolist():
            sub = df[df[seg_col] == seg_val]
            ctrl = sub[sub[group_column] == control_label]
            trt = sub[sub[group_column] == treatment_label]
            c_n = len(ctrl)
            t_n = len(trt)
            if c_n == 0 or t_n == 0:
                continue
            c_conv = int(ctrl[conversion_column].sum())
            t_conv = int(trt[conversion_column].sum())
            c_rate = float(c_conv / c_n)
            t_rate = float(t_conv / t_n)
            abs_lift = t_rate - c_rate
            rel_lift: Optional[float] = (
                round((abs_lift / c_rate) * 100.0, 4) if c_rate > 0 else None
            )

            z_raw, p_raw = proportions_ztest(
                np.array([t_conv, c_conv], dtype=float),
                np.array([t_n, c_n], dtype=float),
            )
            z_val = float(z_raw) if np.isfinite(z_raw) else 0.0
            p_val = float(p_raw) if np.isfinite(p_raw) else 1.0

            rows.append(
                {
                    "segment_column": seg_col,
                    "segment": str(seg_val),
                    "control_users": int(c_n),
                    "treatment_users": int(t_n),
                    "control_rate": round(c_rate, 6),
                    "treatment_rate": round(t_rate, 6),
                    "absolute_lift": round(abs_lift, 6),
                    "relative_lift_pct": rel_lift,
                    "z_statistic": round(z_val, 4),
                    "p_value": round(p_val, 6),
                }
            )

    if rows:
        pvals = np.array([r["p_value"] for r in rows], dtype=float)
        rejected, adj_pvals, _, _ = multipletests(pvals, alpha=alpha, method="fdr_bh")
        for idx, r in enumerate(rows):
            r["fdr_adjusted_p_value"] = round(float(adj_pvals[idx]), 6)
            r["fdr_significant"] = bool(rejected[idx])

    return {
        "evaluated": bool(rows),
        "correction_method": "Benjamini-Hochberg FDR",
        "segments": rows,
    }
