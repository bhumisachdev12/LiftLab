import math
from typing import Any

from app.engines.sequential.validator import CumulativeCheckpoint


def run_msprt_sequence(
    checkpoints: list[CumulativeCheckpoint],
    alpha: float = 0.05,
    tau: float = 0.05,
    min_sample_per_group: int = 50,
) -> dict[str, Any]:
    """Evaluate sequential checkpoints using the Mixture Sequential Probability Ratio Test (mSPRT).

    Under H0: p_T - p_C = 0 with normal mixing prior Delta ~ N(0, tau^2):
        Lambda_t = sqrt(V_t / (V_t + tau^2)) * exp((delta_hat^2 * tau^2) / (2 * V_t * (V_t + tau^2)))
    Anytime-valid p-value: p_t = min(1, 1 / max_{s <= t} Lambda_s).
    Ville's inequality guarantees P_H0(exists t: Lambda_t >= 1/alpha) <= alpha.
    """
    tau_sq = tau * tau
    efficacy_boundary = 1.0 / alpha
    max_lambda = 1.0
    stopped_decision: str | None = None
    stopped_step: int | None = None
    stopped_label: str | None = None

    history: list[dict[str, Any]] = []

    for ck in checkpoints:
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
            v_t = p_pool * (1.0 - p_pool) * (1.0 / c_n + 1.0 / t_n)
            exponent = (delta * delta * tau_sq) / (2.0 * v_t * (v_t + tau_sq))
            # Guard float overflow on huge samples while preserving boundary crossing
            exponent_capped = min(exponent, 500.0)
            lambda_t = math.sqrt(v_t / (v_t + tau_sq)) * math.exp(exponent_capped)
        else:
            v_t = 0.0
            lambda_t = 1.0

        if has_min_n:
            max_lambda = max(max_lambda, lambda_t)

        always_valid_p = min(1.0, 1.0 / max_lambda)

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
        elif lambda_t >= efficacy_boundary:
            decision = "STOP_EFFICACY"
            stopped_decision = decision
            stopped_step = ck.step
            stopped_label = ck.label
            direction = "positive" if delta > 0 else "negative"
            justification = (
                f"mSPRT likelihood ratio ({lambda_t:.3f}) crossed efficacy boundary "
                f"({efficacy_boundary:.2f}); always-valid p={always_valid_p:.6f} <= alpha={alpha} "
                f"({direction} effect)."
            )
        else:
            decision = "CONTINUE"
            justification = (
                f"mSPRT likelihood ratio ({lambda_t:.3f}) below boundary ({efficacy_boundary:.2f}); "
                f"always-valid p={always_valid_p:.6f}."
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
                "evidence_value": round(lambda_t, 4),
                "evidence_metric": "likelihood_ratio",
                "log_evidence": round(math.log(max(lambda_t, 1e-12)), 4),
                "boundary_value": round(efficacy_boundary, 4),
                "always_valid_p_value": round(always_valid_p, 6),
                "decision": decision,
                "justification": justification,
            }
        )

    latest = history[-1]
    return {
        "method": "msprt",
        "method_label": "Mixture Sequential Probability Ratio Test (mSPRT)",
        "parameters": {
            "alpha": alpha,
            "tau": tau,
            "min_sample_per_group": min_sample_per_group,
            "efficacy_boundary_lambda": round(efficacy_boundary, 4),
        },
        "current_decision": latest["decision"],
        "stopped_early": stopped_step is not None and stopped_step < len(history),
        "stopped_at_step": stopped_step,
        "stopped_at_label": stopped_label,
        "decision_explanation": latest["justification"],
        "current_summary": latest,
        "checkpoints": history,
    }
