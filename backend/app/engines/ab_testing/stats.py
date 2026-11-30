from typing import Any, Optional

import numpy as np
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import (
    confint_proportions_2indep,
    proportion_confint,
    proportion_effectsize,
    proportions_ztest,
)


def _interpret_cohens_h(h_val: float) -> str:
    mag = abs(h_val)
    if mag < 0.2:
        return "Small effect"
    if mag < 0.5:
        return "Medium effect"
    if mag < 0.8:
        return "Large effect"
    return "Very large effect"


def compute_primary_ab_stats(
    control_conversions: int,
    control_n: int,
    treatment_conversions: int,
    treatment_n: int,
    alpha: float = 0.05,
    n_bootstraps: int = 10000,
    random_state: int = 42,
    control_label: str = "control",
    treatment_label: str = "treatment",
) -> dict[str, Any]:
    """Compute classical A/B proportions, Z-test, Wilson & Newcombe CIs, Cohen's h, power, and bootstrap CI."""
    control_rate = float(control_conversions / control_n)
    treatment_rate = float(treatment_conversions / treatment_n)
    absolute_lift = treatment_rate - control_rate
    relative_lift_pct: Optional[float] = (
        round((absolute_lift / control_rate) * 100.0, 4) if control_rate > 0.0 else None
    )

    # Order [treatment, control] so Z-statistic sign matches (treatment - control) lift
    counts = np.array([treatment_conversions, control_conversions], dtype=float)
    nobs = np.array([treatment_n, control_n], dtype=float)
    z_stat_raw, p_val_raw = proportions_ztest(
        count=counts,
        nobs=nobs,
        alternative="two-sided",
    )

    # Guard degenerate zero-variance edge cases (e.g., 0/n vs 0/n or n/n vs n/n)
    if not np.isfinite(z_stat_raw) or not np.isfinite(p_val_raw):
        z_stat = 0.0
        p_value = 1.0
    else:
        z_stat = float(z_stat_raw)
        p_value = float(p_val_raw)

    control_ci = proportion_confint(
        count=control_conversions,
        nobs=control_n,
        alpha=alpha,
        method="wilson",
    )
    treatment_ci = proportion_confint(
        count=treatment_conversions,
        nobs=treatment_n,
        alpha=alpha,
        method="wilson",
    )

    # Consistent Newcombe 2-proportion difference CI (treatment - control)
    diff_ci = confint_proportions_2indep(
        count1=treatment_conversions,
        nobs1=treatment_n,
        count2=control_conversions,
        nobs2=control_n,
        method="newcomb",
        compare="diff",
        alpha=alpha,
    )

    cohens_h = float(proportion_effectsize(treatment_rate, control_rate))
    if not np.isfinite(cohens_h):
        cohens_h = 0.0

    if abs(cohens_h) == 0.0:
        observed_power = float(alpha)
    else:
        power_raw = NormalIndPower().power(
            effect_size=abs(cohens_h),
            nobs1=control_n,
            alpha=alpha,
            ratio=treatment_n / control_n,
            alternative="two-sided",
        )
        observed_power = float(power_raw) if np.isfinite(power_raw) else float(alpha)

    # Vectorized exact non-parametric bootstrap for binary {0,1} outcomes
    rng = np.random.default_rng(random_state)
    c_boot = rng.binomial(control_n, control_rate, size=n_bootstraps) / float(control_n)
    t_boot = rng.binomial(treatment_n, treatment_rate, size=n_bootstraps) / float(treatment_n)
    boot_lifts = t_boot - c_boot

    q_low = (alpha / 2.0) * 100.0
    q_high = (1.0 - alpha / 2.0) * 100.0
    boot_low, boot_high = np.percentile(boot_lifts, [q_low, q_high])
    boot_hist_counts, boot_hist_edges = np.histogram(boot_lifts, bins=25, density=True)

    significant = bool(p_value < alpha)
    bootstrap_supports_effect = bool(
        (boot_low > 0 and absolute_lift > 0) or (boot_high < 0 and absolute_lift < 0)
    )
    perfect_separation = (
        (control_rate == 0.0 and treatment_rate == 1.0)
        or (control_rate == 1.0 and treatment_rate == 0.0)
    )
    extreme_conversion_anomaly = bool(
        perfect_separation
        or (abs(absolute_lift) >= 0.90 and min(control_n, treatment_n) >= 10)
    )
    anomaly_reason = None
    if extreme_conversion_anomaly:
        anomaly_reason = (
            f"Extreme conversion separation detected ({control_label}: {control_rate:.2%}, "
            f"{treatment_label}: {treatment_rate:.2%}). Verify that the assignment column is not "
            "a post-outcome or target-proxy metric."
        )

    return {
        "alpha": alpha,
        "extreme_conversion_anomaly": extreme_conversion_anomaly,
        "anomaly_reason": anomaly_reason,
        "groups": {
            "control": {
                "label": control_label,
                "users": int(control_n),
                "conversions": int(control_conversions),
                "conversion_rate": round(control_rate, 6),
                "wilson_ci": [round(float(control_ci[0]), 6), round(float(control_ci[1]), 6)],
            },
            "treatment": {
                "label": treatment_label,
                "users": int(treatment_n),
                "conversions": int(treatment_conversions),
                "conversion_rate": round(treatment_rate, 6),
                "wilson_ci": [round(float(treatment_ci[0]), 6), round(float(treatment_ci[1]), 6)],
            },
        },
        "lift": {
            "absolute_lift": round(absolute_lift, 6),
            "absolute_lift_pp": round(absolute_lift * 100.0, 4),
            "relative_lift_pct": relative_lift_pct,
        },
        "hypothesis_test": {
            "test_name": "Two-Proportion Z-test (two-sided)",
            "z_statistic": round(z_stat, 4),
            "p_value": round(p_value, 6),
            "statistically_significant": significant,
            "confidence_interval_method": "Newcombe",
            "confidence_interval": [round(float(diff_ci[0]), 6), round(float(diff_ci[1]), 6)],
        },
        "effect_size": {
            "cohens_h": round(cohens_h, 4),
            "interpretation": _interpret_cohens_h(cohens_h),
        },
        "power": {
            "observed_power": round(observed_power, 4),
        },
        "bootstrap": {
            "n_bootstraps": n_bootstraps,
            "observed_lift": round(absolute_lift, 6),
            "confidence_interval": [round(float(boot_low), 6), round(float(boot_high), 6)],
            "supports_effect": bootstrap_supports_effect,
            "histogram": [
                {
                    "bin_start": round(float(boot_hist_edges[i]), 6),
                    "bin_end": round(float(boot_hist_edges[i + 1]), 6),
                    "density": round(float(boot_hist_counts[i]), 4),
                }
                for i in range(len(boot_hist_counts))
            ],
        },
    }
