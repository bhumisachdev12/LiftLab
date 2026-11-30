from typing import Any, Callable, Optional

import pandas as pd

from app.engines.sequential.alpha_spending import run_alpha_spending_sequence
from app.engines.sequential.msprt import run_msprt_sequence
from app.engines.sequential.validator import (
    CumulativeCheckpoint,
    build_checkpoints_from_dataframe,
    build_checkpoints_from_inputs,
)
from app.schemas.sequential import SequentialMethod

ProgressCallback = Optional[Callable[[int, str], None]]


def run_sequential_analysis(
    source_label: str,
    study_design: str,
    df: Optional[pd.DataFrame] = None,
    raw_checkpoints: Optional[list[dict[str, Any]]] = None,
    checkpoints_are_cumulative: bool = False,
    checkpoint_column: Optional[str] = "checkpoint",
    num_checkpoints: int = 10,
    group_column: str = "group",
    control_label: str = "control",
    treatment_label: str = "treatment",
    conversion_column: str = "converted",
    user_id_column: Optional[str] = None,
    method: SequentialMethod = SequentialMethod.MSPRT,
    alpha: float = 0.05,
    min_sample_per_group: int = 50,
    msprt_tau: float = 0.05,
    planned_max_n: Optional[int] = None,
    enable_futility: bool = True,
    futility_mde: float = 0.03,
    futility_cp_threshold: float = 0.10,
    futility_min_info_fraction: float = 0.35,
    progress_cb: ProgressCallback = None,
) -> dict[str, Any]:
    def report(pct: int, stage: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, stage)

    report(20, "validating_sequential_checkpoints")
    checkpoints: list[CumulativeCheckpoint]
    if df is not None:
        checkpoints = build_checkpoints_from_dataframe(
            df=df,
            group_column=group_column,
            control_label=control_label,
            treatment_label=treatment_label,
            conversion_column=conversion_column,
            checkpoint_column=checkpoint_column,
            num_checkpoints=num_checkpoints,
            user_id_column=user_id_column,
        )
    elif raw_checkpoints is not None:
        checkpoints = build_checkpoints_from_inputs(
            raw_checkpoints=raw_checkpoints,
            are_cumulative=checkpoints_are_cumulative,
        )
    else:
        raise ValueError("Either df or raw_checkpoints must be provided.")

    report(60, f"evaluating_{method.value}_boundaries")
    if method == SequentialMethod.MSPRT:
        seq_out = run_msprt_sequence(
            checkpoints=checkpoints,
            alpha=alpha,
            tau=msprt_tau,
            min_sample_per_group=min_sample_per_group,
        )
    else:
        seq_out = run_alpha_spending_sequence(
            checkpoints=checkpoints,
            alpha=alpha,
            min_sample_per_group=min_sample_per_group,
            planned_max_n=planned_max_n,
            enable_futility=enable_futility,
            futility_mde=futility_mde,
            futility_cp_threshold=futility_cp_threshold,
            futility_min_info_fraction=futility_min_info_fraction,
        )

    report(95, "formatting_sequential_results")
    return {
        "project": "LiftLab",
        "module": "sequential_testing",
        "dataset": source_label,
        "study_design": study_design,
        "total_checkpoints": len(checkpoints),
        **seq_out,
        "methodology_guardrails": {
            "repeated_fixed_alpha_tests_used": False,
            "type_1_error_controlled_at": alpha,
            "dataset_is_observational": study_design == "observational",
        },
    }
