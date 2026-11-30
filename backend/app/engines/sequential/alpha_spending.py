import math
from typing import Any, Optional

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from app.engines.sequential.validator import CumulativeCheckpoint


def _obrien_fleming_spending(info_frac: float, alpha: float) -> float:
    """Lan-DeMets O'Brien-Fleming cumulative two-sided alpha-spending function."""
    if info_frac <= 0.0:
        return 0.0
    t = min(float(info_frac), 1.0)
    z_crit = float(norm.ppf(1.0 - alpha / 2.0))
    spent = 2.0 * (1.0 - float(norm.cdf(z_crit / math.sqrt(t))))
    return min(alpha, max(0.0, spent))


def compute_obf_boundaries(info_fractions: list[float], alpha: float) -> list[dict[str, float]]:
    """Compute exact two-sided Lan-DeMets O'Brien-Fleming critical Z boundaries via recursive integration."""
    n_looks = len(info_fractions)
    results: list[dict[str, float]] = []

    prev_spent = 0.0
    grid_points = 401
    prev_grid: Optional[np.ndarray] = None
    prev_density: Optional[np.ndarray] = None
    prev_t = 0.0

    for idx, raw_t in enumerate(info_fractions):
        t = min(1.0, max(1e-6, float(raw_t)))
        if idx > 0 and t <= prev_t:
            t = min(1.0, prev_t + 1e-6)

        cum_spent = _obrien_fleming_spending(t, alpha)
        inc_alpha = max(1e-12, cum_spent - prev_spent)

        if idx == 0 or prev_grid is None or prev_density is None:
            c_k = float(norm.ppf(1.0 - inc_alpha / 2.0))
            c_k = min(max(c_k, 0.5), 8.0)
            b_bound = c_k * math.sqrt(t)
            grid = np.linspace(-b_bound, b_bound, grid_points)
            density = norm.pdf(grid / math.sqrt(t)) / math.sqrt(t)
        else:
            dt = max(1e-9, t - prev_t)
            sd_inc = math.sqrt(dt)
            step_prev = prev_grid[1] - prev_grid[0] if len(prev_grid) > 1 else 0.0

            def exit_prob(c_candidate: float) -> float:
                b_cand = c_candidate * math.sqrt(t)
                # P(|B(t)| >= b_cand while staying inside previous boundaries)
                surv = np.trapezoid(
                    prev_density * (
                        1.0 - norm.cdf((b_cand - prev_grid) / sd_inc) + norm.cdf((-b_cand - prev_grid) / sd_inc)
                    ),
                    prev_grid,
                )
                return float(surv)

            # Find c_k where exit_prob(c_k) == inc_alpha
            low_c, high_c = 0.5, 8.0
            if exit_prob(low_c) <= inc_alpha:
                c_k = low_c
            elif exit_prob(high_c) >= inc_alpha:
                c_k = high_c
            else:
                c_k = float(brentq(lambda c: exit_prob(c) - inc_alpha, low_c, high_c, xtol=1e-4))

            b_bound = c_k * math.sqrt(t)
            grid = np.linspace(-b_bound, b_bound, grid_points)
            # Propagate continuation sub-density f_k(y) = int_{-b_{k-1}}^{b_{k-1}} f_{k-1}(x) phi((y-x)/sd) / sd dx
            diff_mat = (grid[:, None] - prev_grid[None, :]) / sd_inc
            kernel = norm.pdf(diff_mat) / sd_inc
            density = np.trapezoid(kernel * prev_density[None, :], prev_grid, axis=1)
            _ = step_prev

        prev_spent = cum_spent
        prev_grid = grid
        prev_density = density
        prev_t = t

        results.append(
            {
                "info_fraction": round(t, 4),
                "cumulative_alpha": round(cum_spent, 6),
                "incremental_alpha": round(inc_alpha, 6),
                "z_boundary": round(c_k, 4),
                "nominal_p_boundary": round(float(2.0 * (1.0 - norm.cdf(c_k))), 6),
            }
        )

    return results


def run_alpha_spending_sequence(
    checkpoints: list[CumulativeCheckpoint],
    alpha: float = 0.05,
    min_sample_per_group: int = 50,
    planned_max_n: Optional[int] = None,
    enable_futility: bool = True,
    futility_mde: float = 0.03,
    futility_cp_threshold: float = 0.10,
    futility_min_info_fraction: float = 0.35,
) -> dict[str, Any]:
    """Evaluate checkpoints using Lan-DeMets O'Brien-Fleming alpha-spending + conditional-power futility."""
    final_n = checkpoints[-1].control_n + checkpoints[-1].treatment_n
    max_n = max(final_n, int(planned_max_n)) if planned_max_n else final_n

    raw_fractions = [(ck.control_n + ck.treatment_n) / float(max_n) for ck in checkpoints]
    # Ensure strictly increasing fractions capped at 1.0
    info_fractions: list[float] = []
    for idx, frac in enumerate(raw_fractions):
        f_val = min(1.0, max(1e-4, frac))
        if idx > 0 and f_val <= info_fractions[-1]:
            f_val = min(1.0, info_fractions[-1] + 1e-4)
        info_fractions.append(f_val)

    boundaries = compute_obf_boundaries(info_fractions, alpha=alpha)
    z_final_alpha = float(norm.ppf(1.0 - alpha / 2.0))

    stopped_decision: Optional[str] = None
    stopped_step: Optional[int] = None
    stopped_label: Optional[str] = None

    history: list[dict[str, Any]] = []

    for ck, bnd in zip(checkpoints, boundaries):
        c_n = ck.control_n
        t_n = ck.treatment_n
        c_rate = ck.control_conversions / c_n if c_n > 0 else 0.0
        t_rate = ck.treatment_conversions / t_n if t_n > 0 else 0.0
        delta = t_rate - c_rate
        rel_lift = (delta / c_rate) * 100.0 if c_rate > 0 else None

        total_n = c_n + t_n
        p_pool = (ck.control_conversions + ck.treatment_conversions) / total_n if total_n > 0 else 0.0
        has_min_n = c_n >= min_sample_per_group and t_n >= min_sample_per_group

        if c_n > 0 and t_n > 0 and 0.0 < p_pool < 1.0:
            se_t = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / c_n + 1.0 / t_n))
            z_stat = delta / se_t
            nominal_p = float(2.0 * (1.0 - norm.cdf(abs(z_stat))))
        else:
            se_t = 0.0
            z_stat = 0.0
            nominal_p = 1.0

        # Two-sided conditional power under symmetric alternative |delta| == futility_mde (non-binding)
        t_frac = bnd["info_fraction"]
        cond_power: Optional[float] = None
        if enable_futility and 0.0 < p_pool < 1.0 and t_frac < 1.0 and c_n > 0 and t_n > 0:
            # Projected final SE at max_n preserving current allocation ratio
            c_ratio = c_n / total_n
            t_ratio = t_n / total_n
            se_final = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / (max_n * c_ratio) + 1.0 / (max_n * t_ratio)))
            drift = futility_mde / se_final if se_final > 0 else 0.0
            rem = max(1e-6, 1.0 - t_frac)
            sd_rem = math.sqrt(rem)
            mu_pos = z_stat * math.sqrt(t_frac) + drift * rem
            mu_neg = z_stat * math.sqrt(t_frac) - drift * rem
            cp_pos = float(norm.cdf((mu_pos - z_final_alpha) / sd_rem) + norm.cdf((-z_final_alpha - mu_pos) / sd_rem))
            cp_neg = float(norm.cdf((mu_neg - z_final_alpha) / sd_rem) + norm.cdf((-z_final_alpha - mu_neg) / sd_rem))
            cond_power = min(1.0, max(cp_pos, cp_neg))

        z_bound = bnd["z_boundary"]

        if stopped_decision is not None:
            decision = stopped_decision
            justification = (
                f"Experiment already reached {stopped_decision} at checkpoint {stopped_step} "
                f"('{stopped_label}')."
            )
        elif not has_min_n:
            decision = "CONTINUE"
            justification = (
                f"Minimum sample requirement ({min_sample_per_group}/group) not yet met "
                f"(control={c_n}, treatment={t_n})."
            )
        elif abs(z_stat) >= z_bound:
            decision = "STOP_EFFICACY"
            stopped_decision = decision
            stopped_step = ck.step
            stopped_label = ck.label
            direction = "positive" if z_stat > 0 else "negative"
            justification = (
                f"|Z|={abs(z_stat):.3f} crossed O'Brien-Fleming boundary ({z_bound:.3f}) "
                f"at info fraction {t_frac:.2f} ({direction} effect)."
            )
        elif (
            enable_futility
            and cond_power is not None
            and t_frac >= futility_min_info_fraction
            and cond_power < futility_cp_threshold
        ):
            decision = "STOP_FUTILITY"
            stopped_decision = decision
            stopped_step = ck.step
            stopped_label = ck.label
            justification = (
                f"Two-sided conditional power under |MDE|={futility_mde:.3f} dropped to {cond_power:.1%} "
                f"(< {futility_cp_threshold:.0%} threshold at info fraction {t_frac:.2f}); "
                "stopping for futility."
            )
        else:
            decision = "CONTINUE"
            cp_note = f", conditional power={cond_power:.1%}" if cond_power is not None else ""
            justification = (
                f"|Z|={abs(z_stat):.3f} within O'Brien-Fleming boundary ({z_bound:.3f}) "
                f"at info fraction {t_frac:.2f}{cp_note}."
            )

        history.append(
            {
                "step": ck.step,
                "label": ck.label,
                "control_n": c_n,
                "control_conversions": ck.control_conversions,
                "control_rate": round(c_rate, 6),
                "treatment_n": t_n,
                "treatment_conversions": ck.treatment_conversions,
                "treatment_rate": round(t_rate, 6),
                "absolute_lift": round(delta, 6),
                "absolute_lift_pp": round(delta * 100.0, 4),
                "relative_lift_pct": round(rel_lift, 4) if rel_lift is not None else None,
                "evidence_value": round(abs(z_stat), 4),
                "signed_z_statistic": round(z_stat, 4),
                "evidence_metric": "abs_z_statistic",
                "boundary_value": z_bound,
                "nominal_p_value": round(nominal_p, 6),
                "info_fraction": t_frac,
                "cumulative_alpha_spent": bnd["cumulative_alpha"],
                "conditional_power": round(cond_power, 4) if cond_power is not None else None,
                "decision": decision,
                "justification": justification,
            }
        )

    latest = history[-1]
    return {
        "method": "alpha_spending",
        "method_label": "Lan-DeMets O'Brien-Fleming Alpha-Spending",
        "parameters": {
            "hypothesis_type": "two_sided",
            "alpha": alpha,
            "min_sample_per_group": min_sample_per_group,
            "planned_max_n": max_n,
            "enable_futility": enable_futility,
            "futility_mde": futility_mde if enable_futility else None,
            "futility_cp_threshold": futility_cp_threshold if enable_futility else None,
            "futility_min_info_fraction": futility_min_info_fraction if enable_futility else None,
        },
        "current_decision": latest["decision"],
        "stopped_early": stopped_step is not None and stopped_step < len(history),
        "stopped_at_step": stopped_step,
        "stopped_at_label": stopped_label,
        "decision_explanation": latest["justification"],
        "current_summary": latest,
        "checkpoints": history,
    }
