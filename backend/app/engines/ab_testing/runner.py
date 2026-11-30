from typing import Any, Callable, Optional

import pandas as pd

from app.engines.ab_testing.cuped import compute_cuped_adjustment
from app.engines.ab_testing.guardrails import evaluate_guardrails
from app.engines.ab_testing.segments import evaluate_segments
from app.engines.ab_testing.stats import compute_primary_ab_stats
from app.engines.ab_testing.validator import validate_ab_dataframe

ProgressCallback = Optional[Callable[[int, str], None]]


def run_classical_ab_analysis(
    df: pd.DataFrame,
    dataset_name: str,
    study_design: str,
    group_column: str = "group",
    control_label: str = "control",
    treatment_label: str = "treatment",
    conversion_column: str = "converted",
    user_id_column: Optional[str] = None,
    cuped_covariate_column: Optional[str] = None,
    guardrail_columns: Optional[list[str]] = None,
    segment_columns: Optional[list[str]] = None,
    alpha: float = 0.05,
    srm_alpha: float = 0.001,
    expected_control_ratio: float = 0.5,
    allow_multi_arm_subset: bool = False,
    n_bootstraps: int = 10000,
    random_state: int = 42,
    progress_cb: ProgressCallback = None,
) -> dict[str, Any]:
    def report(pct: int, stage: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, stage)

    report(15, "validating_experiment_data")
    validated = validate_ab_dataframe(
        df=df,
        group_column=group_column,
        control_label=control_label,
        treatment_label=treatment_label,
        conversion_column=conversion_column,
        user_id_column=user_id_column,
        guardrail_columns=guardrail_columns,
        segment_columns=segment_columns,
        expected_control_ratio=expected_control_ratio,
        alpha=alpha,
        srm_alpha=srm_alpha,
        allow_multi_arm_subset=allow_multi_arm_subset,
    )

    report(40, "computing_primary_ab_statistics")
    control_conversions = int(validated.control_df[conversion_column].sum())
    treatment_conversions = int(validated.treatment_df[conversion_column].sum())

    primary = compute_primary_ab_stats(
        control_conversions=control_conversions,
        control_n=validated.control_n,
        treatment_conversions=treatment_conversions,
        treatment_n=validated.treatment_n,
        alpha=alpha,
        n_bootstraps=n_bootstraps,
        random_state=random_state,
        control_label=control_label,
        treatment_label=treatment_label,
    )

    cuped_result: Optional[dict[str, Any]] = None
    if cuped_covariate_column:
        report(65, "computing_cuped_variance_reduction")
        cuped_result = compute_cuped_adjustment(
            df=validated.df,
            group_column=group_column,
            control_label=control_label,
            treatment_label=treatment_label,
            conversion_column=conversion_column,
            covariate_column=cuped_covariate_column,
            guardrail_columns=guardrail_columns,
            alpha=alpha,
        )

    report(80, "evaluating_guardrails_and_segments")
    guardrails_result = evaluate_guardrails(
        control_df=validated.control_df,
        treatment_df=validated.treatment_df,
        conversion_column=conversion_column,
        guardrail_columns=guardrail_columns or [],
        alpha=alpha,
    )

    segments_result = evaluate_segments(
        df=validated.df,
        group_column=group_column,
        control_label=control_label,
        treatment_label=treatment_label,
        conversion_column=conversion_column,
        segment_columns=segment_columns or [],
        alpha=alpha,
    )

    report(95, "synthesizing_experiment_decision")
    primary_sig = primary["hypothesis_test"]["statistically_significant"]
    abs_lift = primary["lift"]["absolute_lift"]
    guardrails_sig = guardrails_result["any_significant"]
    srm_detected = validated.srm_result["srm_detected"]

    if primary.get("extreme_conversion_anomaly") and primary.get("anomaly_reason"):
        validated.warnings.append(primary["anomaly_reason"])
        validated.validation_checks.append(
            {
                "component": "Extreme conversion-rate anomaly",
                "status": "WARNING",
                "details": primary["anomaly_reason"],
            }
        )

    if srm_detected:
        decision = "REVIEW REQUIRED - SRM DETECTED"
        explanation = (
            "Sample Ratio Mismatch detected between control and treatment allocations. "
            "Verify randomization integrity before trusting treatment effect estimates."
        )
    elif primary_sig and abs_lift > 0 and guardrails_sig:
        decision = "REVIEW REQUIRED"
        explanation = (
            "Primary conversion metric improved significantly, but statistically significant "
            "guardrail metric differences require investigation."
        )
    elif primary_sig and abs_lift > 0:
        decision = "POSITIVE TREATMENT EFFECT"
        explanation = (
            "Treatment conversion rate is statistically significantly higher than control."
        )
    elif primary_sig and abs_lift < 0:
        decision = "NEGATIVE TREATMENT EFFECT"
        explanation = (
            "Treatment conversion rate is statistically significantly lower than control."
        )
    else:
        decision = "INCONCLUSIVE"
        explanation = (
            "No statistically significant difference detected between control and treatment."
        )

    return {
        "project": "LiftLab",
        "module": "classical_ab_testing",
        "dataset": dataset_name,
        "study_design": study_design,
        "configuration": {
            "group_column": group_column,
            "control_label": control_label,
            "treatment_label": treatment_label,
            "conversion_column": conversion_column,
            "user_id_column": user_id_column,
            "cuped_covariate_column": cuped_covariate_column,
            "alpha": alpha,
            "srm_alpha": srm_alpha,
            "expected_control_ratio": expected_control_ratio,
        },
        "validation": {
            "total_users": validated.control_n + validated.treatment_n,
            "group_sample_sizes": validated.group_sample_sizes,
            "excluded_groups": validated.excluded_groups,
            "srm": validated.srm_result,
            "checks": validated.validation_checks,
            "warnings": validated.warnings,
        },
        "primary_metrics": primary,
        "cuped": cuped_result,
        "guardrails": guardrails_result,
        "segments": segments_result,
        "decision": {
            "verdict": decision,
            "explanation": explanation,
            "parametric_significant": primary_sig,
            "bootstrap_supports_effect": primary["bootstrap"]["supports_effect"],
            "cuped_significant": cuped_result["adjusted_significant"] if cuped_result else None,
        },
        "methodology_guardrails": {
            "randomized_assignment_assumed": True,
            "dataset_is_observational": study_design == "observational",
            "multiple_testing_corrections": {
                "guardrails": "Bonferroni" if guardrails_result["evaluated"] else None,
                "segments": "Benjamini-Hochberg FDR" if segments_result["evaluated"] else None,
            },
        },
    }
