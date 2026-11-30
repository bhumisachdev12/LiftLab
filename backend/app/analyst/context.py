from typing import Any

from app.core.errors import ValidationError
from app.db.models import ExperimentRun

ENGINE_GUARDRAILS: dict[str, dict[str, Any]] = {
    "ml": {
        "framing": "Predictive Modeling (Observational Classification)",
        "rules": [
            "NEVER emit causal claims such as 'lift', 'p-value', or 'treatment effect'.",
            "Explicitly note if dataset_is_observational is true.",
            "Translate structured ML results into plain business insights: what LiftLab discovered, which risk tiers need attention, recommended actions, and model reliability vs baseline.",
            "Never mention individual customer IDs or raw CSV rows; discuss aggregated metrics and group patterns only.",
        ],
        "suggested_questions": [
            "What did LiftLab discover in this dataset?",
            "Which risk groups need attention and what should the business do next?",
            "How reliable are these predictions?",
            "Why was this model selected and what are its limitations?",
        ],
    },
    "ab_test": {
        "framing": "Randomized Experiment (Classical A/B Testing + Optional CUPED)",
        "rules": [
            "Distinguish statistical significance from practical/business impact.",
            "Report Sample Ratio Mismatch (SRM), lift, confidence intervals, power, and guardrail status.",
            "If CUPED is present, explain measured variance reduction honestly without exaggerating.",
        ],
        "suggested_questions": [
            "Should we ship this treatment based on the primary and guardrail metrics?",
            "How much did CUPED reduce variance and tighten the confidence interval?",
            "Are there any segment differences or SRM warnings to investigate?",
        ],
    },
    "sequential": {
        "framing": "Sequential Hypothesis Testing (Type I Error Controlled)",
        "rules": [
            "Explain the current decision (CONTINUE, STOP_EFFICACY, or STOP_FUTILITY) at the latest checkpoint.",
            "Explain how the sequential boundary controls Type I error compared to naive repeated t-tests.",
        ],
        "suggested_questions": [
            "Can we stop the experiment now or should we continue collecting data?",
            "How close is the sequential evidence to the stopping boundary?",
            "Why is this sequential procedure safer than peeking with fixed-alpha t-tests?",
        ],
    },
    "bandit": {
        "framing": "Traffic Optimization (Multi-Armed Bandit — NOT Hypothesis Testing)",
        "rules": [
            "Explicitly frame this as adaptive traffic optimization, NOT classical hypothesis testing.",
            "Compare Thompson Sampling vs. UCB1 rewards and traffic allocations.",
            "If regret_available is false (real observed data), explicitly state that oracle regret is unknown.",
        ],
        "suggested_questions": [
            "Which arm is receiving the most traffic and why?",
            "How did Thompson Sampling compare to UCB1 in cumulative reward and regret?",
            "Why is a bandit framing different from an A/B hypothesis test?",
        ],
    },
}


def _compact_result_for_context(engine_type: str, result: dict[str, Any]) -> dict[str, Any]:
    """Strip dense plotting/redundant arrays while preserving every statistical metric & summary field."""
    compact = dict(result)
    if engine_type == "ml":
        # Privacy & token-budget guardrails: NEVER forward record-level rows, curves, or redundant model blobs
        compact.pop("attention_records", None)
        compact.pop("models", None)  # model_comparison + selected_model_details already hold all metrics
        compact.pop("cross_validation", None)  # fold-level arrays are summarized in model_comparison
        sel = dict(compact.get("selected_model_details") or {})
        sel.pop("roc_curve", None)
        sel.pop("pr_curve", None)
        sel.pop("threshold_curve", None)
        sel.pop("classification_report", None)
        sel.pop("calibration_curve", None)
        if isinstance(sel.get("feature_importance"), list):
            sel["feature_importance"] = sel["feature_importance"][:6]
        if isinstance(sel.get("feature_importances"), list):
            sel["feature_importances"] = sel["feature_importances"][:6]
        compact["selected_model_details"] = sel

        if isinstance(compact.get("model_comparison"), list):
            compact["model_comparison"] = [
                {
                    "model": m.get("model"),
                    "threshold": m.get("threshold"),
                    "accuracy": m.get("accuracy"),
                    "precision": m.get("precision"),
                    "recall": m.get("recall"),
                    "f1": m.get("f1"),
                    "roc_auc": m.get("roc_auc"),
                    "pr_auc": m.get("pr_auc"),
                    "cv_roc_auc": m.get("cv_roc_auc"),
                    "cv_pr_auc": m.get("cv_pr_auc"),
                    "selection_score": m.get("selection_score"),
                }
                for m in compact["model_comparison"]
            ]

        bi = compact.get("business_insights")
        if isinstance(bi, dict):
            compact["business_insights"] = {
                "prediction_overview": bi.get("prediction_overview"),
                "model_quality": bi.get("model_quality"),
                "recommended_actions": bi.get("recommended_actions"),
            }
    elif engine_type == "ab_test":
        pm = dict(compact.get("primary_metrics") or {})
        boot = dict(pm.get("bootstrap") or {})
        boot.pop("histogram", None)
        pm["bootstrap"] = boot
        compact["primary_metrics"] = pm
    elif engine_type == "bandit":
        algos = {}
        for k, v in (compact.get("algorithms") or {}).items():
            av = dict(v)
            traj = av.get("trajectory") or []
            if len(traj) > 10:
                av["trajectory"] = [traj[0], traj[len(traj) // 2], traj[-1]]
            algos[k] = av
        compact["algorithms"] = algos
    return compact


def build_analyst_context(run: ExperimentRun) -> dict[str, Any]:
    """Construct validated, JSON-only context for a completed experiment run."""
    if run.status != "completed" or not run.result_json:
        raise ValidationError(
            message=(
                f"Experiment run '{run.id}' has no completed structured results yet "
                f"(status='{run.status}'). Run the engine before querying the Analyst."
            ),
            module="analyst",
            code="MISSING_RESULT_CONTEXT",
            details={"run_id": str(run.id), "status": run.status},
        )

    engine = run.engine_type
    guard = ENGINE_GUARDRAILS.get(
        engine,
        {
            "framing": engine,
            "rules": ["Cite only numbers present in the structured result JSON."],
            "suggested_questions": [],
        },
    )

    return {
        "run_id": str(run.id),
        "engine_type": engine,
        "framing": guard["framing"],
        "guardrail_rules": guard["rules"],
        "suggested_questions": guard["suggested_questions"],
        "config": run.config_json,
        "structured_results": _compact_result_for_context(engine, run.result_json),
    }
