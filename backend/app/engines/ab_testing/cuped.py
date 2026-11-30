from typing import Any, Optional

import numpy as np
import pandas as pd

from app.core.errors import ValidationError

POST_TREATMENT_NAME_HINTS = {
    "revenue",
    "refunded",
    "cancelled",
    "converted",
    "conversion",
    "outcome",
    "purchase_amount",
}


def compute_cuped_adjustment(
    df: pd.DataFrame,
    group_column: str,
    control_label: str,
    treatment_label: str,
    conversion_column: str,
    covariate_column: str,
    guardrail_columns: Optional[list[str]] = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Validate a pre-experiment covariate and compute CUPED variance reduction."""
    from scipy.stats import norm, ttest_ind

    if covariate_column not in df.columns:
        raise ValidationError(
            message=f"CUPED covariate column '{covariate_column}' not found in dataset.",
            module="ab_testing",
            code="COVARIATE_NOT_FOUND",
        )

    if covariate_column == conversion_column or covariate_column in (guardrail_columns or []):
        raise ValidationError(
            message=(
                f"Column '{covariate_column}' is an outcome/guardrail metric, not a pre-experiment "
                "covariate. Using post-treatment metrics in CUPED biases treatment effects."
            ),
            module="ab_testing",
            code="POST_TREATMENT_COVARIATE",
        )

    lowered = covariate_column.strip().lower()
    if (
        lowered.startswith(("post_", "after_"))
        or lowered in POST_TREATMENT_NAME_HINTS
    ):
        raise ValidationError(
            message=(
                f"Covariate '{covariate_column}' appears to be measured after treatment assignment. "
                "Select a pre-experiment covariate only."
            ),
            module="ab_testing",
            code="POST_TREATMENT_COVARIATE",
        )

    if df[covariate_column].isna().any():
        raise ValidationError(
            message=f"CUPED covariate '{covariate_column}' contains missing values.",
            module="ab_testing",
            code="COVARIATE_MISSING_VALUES",
            details={"missing_count": int(df[covariate_column].isna().sum())},
        )

    x_numeric = pd.to_numeric(df[covariate_column], errors="coerce")
    if x_numeric.isna().any():
        raise ValidationError(
            message=f"CUPED covariate '{covariate_column}' must be numeric.",
            module="ab_testing",
            code="INVALID_COVARIATE_TYPE",
        )

    x_all = x_numeric.to_numpy(dtype=float)
    y_all = df[conversion_column].to_numpy(dtype=float)
    is_treatment = (df[group_column] == treatment_label).to_numpy()
    is_control = (df[group_column] == control_label).to_numpy()

    x_c = x_all[is_control]
    x_t = x_all[is_treatment]
    y_c = y_all[is_control]
    y_t = y_all[is_treatment]

    var_x = float(np.var(x_all, ddof=1))
    if var_x <= 1e-12:
        raise ValidationError(
            message=f"CUPED covariate '{covariate_column}' has zero variance.",
            module="ab_testing",
            code="ZERO_VARIANCE_COVARIATE",
        )

    # Covariate balance check: genuine pre-experiment covariates are independent of treatment assignment
    pooled_std = float(np.sqrt((np.var(x_c, ddof=1) + np.var(x_t, ddof=1)) / 2.0))
    smd = float((np.mean(x_t) - np.mean(x_c)) / pooled_std) if pooled_std > 0 else 0.0
    bal_stat, bal_p = ttest_ind(x_t, x_c, equal_var=False)
    bal_p_val = float(bal_p) if np.isfinite(bal_p) else 1.0

    if bal_p_val < 0.001 or abs(smd) > 0.25:
        raise ValidationError(
            message=(
                f"Covariate '{covariate_column}' is strongly imbalanced between control and treatment "
                f"(balance p={bal_p_val:.6f}, SMD={smd:.3f}), indicating a likely post-treatment variable "
                "or broken randomization. CUPED aborted to prevent biased adjustment."
            ),
            module="ab_testing",
            code="POST_TREATMENT_COVARIATE",
            details={
                "covariate_column": covariate_column,
                "balance_t_statistic": round(float(bal_stat), 4) if np.isfinite(bal_stat) else 0.0,
                "balance_p_value": round(bal_p_val, 6),
                "standardized_mean_diff": round(smd, 4),
            },
        )

    # Pooled theta = Cov(Y, X) / Var(X)
    cov_yx = float(np.cov(y_all, x_all, ddof=1)[0, 1])
    theta = cov_yx / var_x

    var_y = float(np.var(y_all, ddof=1))
    corr_yx = float(cov_yx / np.sqrt(var_y * var_x)) if (var_y > 0 and var_x > 0) else 0.0

    x_mean = float(np.mean(x_all))
    y_cuped = y_all - theta * (x_all - x_mean)
    y_cuped_c = y_cuped[is_control]
    y_cuped_t = y_cuped[is_treatment]

    original_effect = float(np.mean(y_t) - np.mean(y_c))
    adjusted_effect = float(np.mean(y_cuped_t) - np.mean(y_cuped_c))

    n_c = len(y_c)
    n_t = len(y_t)

    original_var_diff = float(np.var(y_c, ddof=1) / n_c + np.var(y_t, ddof=1) / n_t)
    adjusted_var_diff = float(np.var(y_cuped_c, ddof=1) / n_c + np.var(y_cuped_t, ddof=1) / n_t)

    original_se = float(np.sqrt(max(original_var_diff, 0.0)))
    adjusted_se = float(np.sqrt(max(adjusted_var_diff, 0.0)))

    z_crit = float(norm.ppf(1.0 - alpha / 2.0))
    orig_ci = [original_effect - z_crit * original_se, original_effect + z_crit * original_se]
    adj_ci = [adjusted_effect - z_crit * adjusted_se, adjusted_effect + z_crit * adjusted_se]

    if adjusted_se > 0:
        adj_z = adjusted_effect / adjusted_se
        adj_p = float(2.0 * (1.0 - norm.cdf(abs(adj_z))))
    else:
        adj_z = 0.0
        adj_p = 1.0

    if original_var_diff > 0:
        measured_var_reduction_pct = (1.0 - (adjusted_var_diff / original_var_diff)) * 100.0
    else:
        measured_var_reduction_pct = 0.0

    effective_reduction = bool(measured_var_reduction_pct > 0.5)

    return {
        "covariate_column": covariate_column,
        "pre_experiment_validation": {
            "balance_p_value": round(bal_p_val, 6),
            "standardized_mean_diff": round(smd, 4),
            "passed": True,
        },
        "covariate_outcome_correlation": round(corr_yx, 4),
        "theta": round(theta, 6),
        "original_effect": round(original_effect, 6),
        "adjusted_effect": round(adjusted_effect, 6),
        "original_se": round(original_se, 6),
        "adjusted_se": round(adjusted_se, 6),
        "variance_reduction_pct": round(measured_var_reduction_pct, 4),
        "variance_reduced": effective_reduction,
        "original_ci": [round(float(orig_ci[0]), 6), round(float(orig_ci[1]), 6)],
        "adjusted_ci": [round(float(adj_ci[0]), 6), round(float(adj_ci[1]), 6)],
        "adjusted_z_statistic": round(float(adj_z), 4),
        "adjusted_p_value": round(float(adj_p), 6),
        "adjusted_significant": bool(adj_p < alpha),
        "note": (
            f"CUPED reduced treatment-effect variance by {measured_var_reduction_pct:.2f}%."
            if effective_reduction
            else "Covariate correlation is weak; CUPED achieved negligible variance reduction."
        ),
    }
