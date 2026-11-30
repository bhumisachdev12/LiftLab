from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.core.errors import NotFoundError, SessionAccessDeniedError
from app.db.models import BanditEvent, ExperimentRun
from app.db.session import get_db
from app.engines.ab_testing.cuped import compute_cuped_adjustment
from app.engines.ab_testing.validator import validate_ab_dataframe
from app.engines.bandits.validator import validate_bandit_dataset
from app.engines.sequential.validator import (
    build_checkpoints_from_dataframe,
    build_checkpoints_from_inputs,
)
from app.schemas.ab_test import (
    ABTestEnqueueResponse,
    ABTestRequest,
    ExperimentHistoryItem,
)
from app.schemas.bandit import (
    BanditEnqueueResponse,
    BanditEventResponse,
    BanditRequest,
)
from app.schemas.job import JobStatus
from app.schemas.sequential import (
    SequentialTestEnqueueResponse,
    SequentialTestRequest,
)
from app.services.dataset_service import (
    assert_study_design_allowed,
    get_dataset_or_404,
    load_dataset_csv,
)
from app.services.job_queue import enqueue_job
from app.services.session_service import assert_session_matches, require_verified_session

router = APIRouter(prefix="/experiments", tags=["experiments"])


@router.post("/ab-test", response_model=ABTestEnqueueResponse, status_code=202)
def enqueue_ab_test(
    request: ABTestRequest,
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ABTestEnqueueResponse:
    assert_session_matches(verified_session_id, request.session_id, module="ab_testing")
    dataset = get_dataset_or_404(db, request.dataset_id, session_id=verified_session_id)
    assert_study_design_allowed(dataset, "ab_test")
    df = load_dataset_csv(dataset)

    # Validate upfront before enqueueing so invalid configs return 422 immediately
    validated = validate_ab_dataframe(
        df=df,
        group_column=request.group_column,
        control_label=request.control_label,
        treatment_label=request.treatment_label,
        conversion_column=request.conversion_column,
        user_id_column=request.user_id_column,
        guardrail_columns=request.guardrail_columns,
        segment_columns=request.segment_columns,
        expected_control_ratio=request.expected_control_ratio,
        alpha=request.alpha,
        srm_alpha=request.srm_alpha,
        allow_multi_arm_subset=request.allow_multi_arm_subset,
    )
    if request.cuped_covariate_column:
        compute_cuped_adjustment(
            df=validated.df,
            group_column=request.group_column,
            control_label=request.control_label,
            treatment_label=request.treatment_label,
            conversion_column=request.conversion_column,
            covariate_column=request.cuped_covariate_column,
            guardrail_columns=request.guardrail_columns,
            alpha=request.alpha,
        )

    config_payload = {
        "dataset_id": str(dataset.id),
        "group_column": request.group_column,
        "control_label": request.control_label,
        "treatment_label": request.treatment_label,
        "conversion_column": request.conversion_column,
        "user_id_column": request.user_id_column,
        "cuped_covariate_column": request.cuped_covariate_column,
        "guardrail_columns": request.guardrail_columns,
        "segment_columns": request.segment_columns,
        "alpha": request.alpha,
        "srm_alpha": request.srm_alpha,
        "expected_control_ratio": request.expected_control_ratio,
        "allow_multi_arm_subset": request.allow_multi_arm_subset,
        "n_bootstraps": request.n_bootstraps,
        "random_state": request.random_state,
    }

    run = ExperimentRun(
        session_id=verified_session_id,
        dataset_id=dataset.id,
        engine_type="ab_test",
        status="queued",
        config_json=config_payload,
    )
    db.add(run)
    db.commit()
    db.refresh(run)

    job = enqueue_job(
        db=db,
        session_id=verified_session_id,
        job_type="ab_test",
        payload=config_payload,
        max_attempts=settings.worker_max_attempts,
        experiment_run_id=run.id,
    )

    return ABTestEnqueueResponse(
        run_id=run.id,
        job_id=job.id,
        status=JobStatus(job.status),
        dataset_id=dataset.id,
        dataset_name=dataset.name,
    )


@router.post("/sequential", response_model=SequentialTestEnqueueResponse, status_code=202)
def enqueue_sequential_test(
    request: SequentialTestRequest,
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> SequentialTestEnqueueResponse:
    assert_session_matches(verified_session_id, request.session_id, module="sequential")
    source_label = "Inline Checkpoints"
    dataset_id_val = None

    if request.dataset_id is not None:
        dataset = get_dataset_or_404(db, request.dataset_id, session_id=verified_session_id)
        assert_study_design_allowed(dataset, "sequential")
        df = load_dataset_csv(dataset)
        build_checkpoints_from_dataframe(
            df=df,
            group_column=request.group_column,
            control_label=request.control_label,
            treatment_label=request.treatment_label,
            conversion_column=request.conversion_column,
            checkpoint_column=request.checkpoint_column,
            num_checkpoints=request.num_checkpoints,
            user_id_column=request.user_id_column,
        )
        source_label = dataset.name
        dataset_id_val = dataset.id
    elif request.checkpoints is not None:
        raw = [ck.model_dump() for ck in request.checkpoints]
        build_checkpoints_from_inputs(
            raw_checkpoints=raw,
            are_cumulative=request.checkpoints_are_cumulative,
        )

    config_payload = {
        "dataset_id": str(dataset_id_val) if dataset_id_val else None,
        "checkpoints": [ck.model_dump() for ck in request.checkpoints]
        if request.checkpoints
        else None,
        "checkpoints_are_cumulative": request.checkpoints_are_cumulative,
        "checkpoint_column": request.checkpoint_column,
        "num_checkpoints": request.num_checkpoints,
        "group_column": request.group_column,
        "control_label": request.control_label,
        "treatment_label": request.treatment_label,
        "conversion_column": request.conversion_column,
        "user_id_column": request.user_id_column,
        "method": request.method.value,
        "alpha": request.alpha,
        "min_sample_per_group": request.min_sample_per_group,
        "msprt_tau": request.msprt_tau,
        "planned_max_n": request.planned_max_n,
        "enable_futility": request.enable_futility,
        "futility_mde": request.futility_mde,
        "futility_cp_threshold": request.futility_cp_threshold,
        "futility_min_info_fraction": request.futility_min_info_fraction,
    }

    run = ExperimentRun(
        session_id=verified_session_id,
        dataset_id=dataset_id_val,
        engine_type="sequential",
        status="queued",
        config_json=config_payload,
    )
    db.add(run)
    db.commit()
    db.refresh(run)

    job = enqueue_job(
        db=db,
        session_id=verified_session_id,
        job_type="sequential",
        payload=config_payload,
        max_attempts=settings.worker_max_attempts,
        experiment_run_id=run.id,
    )

    return SequentialTestEnqueueResponse(
        run_id=run.id,
        job_id=job.id,
        status=JobStatus(job.status),
        method=request.method,
        source_label=source_label,
    )


@router.post("/bandit", response_model=BanditEnqueueResponse, status_code=202)
def enqueue_bandit_experiment(
    request: BanditRequest,
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> BanditEnqueueResponse:
    assert_session_matches(verified_session_id, request.session_id, module="bandits")
    source_label = "Simulated Multi-Arm Bandit"
    dataset_id_val = None

    if request.dataset_id is not None:
        dataset = get_dataset_or_404(db, request.dataset_id, session_id=verified_session_id)
        assert_study_design_allowed(dataset, "bandit")
        df = load_dataset_csv(dataset)
        validate_bandit_dataset(
            df=df,
            arm_column=request.arm_column,
            reward_column=request.reward_column,
        )
        source_label = dataset.name
        dataset_id_val = dataset.id

    config_payload = {
        "dataset_id": str(dataset_id_val) if dataset_id_val else None,
        "arms": [a.model_dump() for a in request.arms] if request.arms else None,
        "rounds": request.rounds,
        "arm_column": request.arm_column,
        "reward_column": request.reward_column,
        "algorithm": request.algorithm.value,
        "reward_metric": request.reward_metric,
        "prior_alpha": request.prior_alpha,
        "prior_beta": request.prior_beta,
        "ucb_c": request.ucb_c,
        "random_state": request.random_state,
    }

    run = ExperimentRun(
        session_id=verified_session_id,
        dataset_id=dataset_id_val,
        engine_type="bandit",
        status="queued",
        config_json=config_payload,
    )
    db.add(run)
    db.commit()
    db.refresh(run)

    job = enqueue_job(
        db=db,
        session_id=verified_session_id,
        job_type="bandit",
        payload=config_payload,
        max_attempts=settings.worker_max_attempts,
        experiment_run_id=run.id,
    )

    return BanditEnqueueResponse(
        run_id=run.id,
        job_id=job.id,
        status=JobStatus(job.status),
        algorithm=request.algorithm,
        source_label=source_label,
    )


@router.get("/bandit/{run_id}/events", response_model=list[BanditEventResponse])
def list_bandit_events(
    run_id: UUID,
    algorithm: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
) -> list[BanditEventResponse]:
    run = db.get(ExperimentRun, run_id)
    if run is None or run.engine_type != "bandit":
        raise NotFoundError(
            message=f"Bandit run '{run_id}' not found.",
            module="bandits",
            code="BANDIT_RUN_NOT_FOUND",
        )
    if run.session_id != verified_session_id:
        raise SessionAccessDeniedError(
            message="Bandit run does not belong to the active session.",
            module="bandits",
        )
    stmt = (
        select(BanditEvent)
        .where(BanditEvent.run_id == run_id)
        .order_by(BanditEvent.algorithm.asc(), BanditEvent.pull_number.asc())
    )
    if algorithm:
        stmt = stmt.where(BanditEvent.algorithm == algorithm)
    rows = db.execute(stmt.offset(offset).limit(limit)).scalars().all()
    return [
        BanditEventResponse(
            id=ev.id,
            run_id=ev.run_id,
            algorithm=ev.algorithm,
            pull_number=ev.pull_number,
            selected_arm=ev.selected_arm,
            reward=ev.reward,
            propensity=ev.propensity,
            cumulative_reward=ev.cumulative_reward,
            cumulative_regret=ev.cumulative_regret,
            arm_allocations=ev.arm_allocations_json,
            event_timestamp=ev.event_timestamp,
        )
        for ev in rows
    ]


@router.get("/history", response_model=list[ExperimentHistoryItem])
def list_experiment_history(
    session_id: Optional[str] = Query(default=None, min_length=1, max_length=64),
    engine_type: Optional[str] = Query(default=None),
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
) -> list[ExperimentHistoryItem]:
    assert_session_matches(verified_session_id, session_id, module="experiments")
    stmt = (
        select(ExperimentRun)
        .where(ExperimentRun.session_id == verified_session_id)
        .order_by(ExperimentRun.created_at.desc())
    )
    if engine_type:
        stmt = stmt.where(ExperimentRun.engine_type == engine_type)
    rows = db.execute(stmt.limit(50)).scalars().all()

    items: list[ExperimentHistoryItem] = []
    for r in rows:
        summary = None
        if r.result_json and r.engine_type == "ab_test":
            pm = r.result_json.get("primary_metrics", {})
            summary = {
                "verdict": r.result_json.get("decision", {}).get("verdict"),
                "absolute_lift_pp": pm.get("lift", {}).get("absolute_lift_pp"),
                "p_value": pm.get("hypothesis_test", {}).get("p_value"),
                "cuped_variance_reduction_pct": (
                    r.result_json.get("cuped", {}).get("variance_reduction_pct")
                    if r.result_json.get("cuped")
                    else None
                ),
            }
        elif r.result_json and r.engine_type == "sequential":
            cs = r.result_json.get("current_summary", {})
            summary = {
                "method": r.result_json.get("method"),
                "decision": r.result_json.get("current_decision"),
                "stopped_at_step": r.result_json.get("stopped_at_step"),
                "absolute_lift_pp": cs.get("absolute_lift_pp"),
                "evidence_value": cs.get("evidence_value"),
            }
        elif r.result_json and r.engine_type == "ml":
            ms = r.result_json.get("model_selection") or {}
            sel_metrics = (r.result_json.get("selected_model_details") or {}).get("metrics") or {}
            summary = {
                "selected_model": ms.get("selected_model"),
                "model_version": r.result_json.get("model_version"),
                "target_column": r.result_json.get("target_column"),
                "threshold": ms.get("selected_threshold"),
                "accuracy": sel_metrics.get("accuracy"),
                "roc_auc": sel_metrics.get("roc_auc"),
                "pr_auc": sel_metrics.get("pr_auc"),
                "f1": sel_metrics.get("f1"),
            }
        elif r.result_json and r.engine_type == "bandit":
            prim = r.result_json.get("primary_algorithm", "thompson_sampling")
            prim_res = r.result_json.get("algorithms", {}).get(prim, {})
            summary = {
                "evaluation_mode": r.result_json.get("evaluation_mode"),
                "primary_algorithm": prim,
                "total_reward": prim_res.get("total_reward"),
                "cumulative_regret": prim_res.get("cumulative_regret"),
                "best_arm": prim_res.get("best_performing_arm_empirical"),
            }
        from app.api.analyst import _headline_for_run

        items.append(
            ExperimentHistoryItem(
                id=r.id,
                session_id=r.session_id,
                dataset_id=r.dataset_id,
                engine_type=r.engine_type,
                status=r.status,
                headline=_headline_for_run(r),
                config_json=r.config_json,
                summary=summary,
                duration_ms=r.duration_ms,
                created_at=r.created_at,
                completed_at=r.completed_at,
            )
        )
    return items


@router.get("/runs/{run_id}")
def get_experiment_run(
    run_id: UUID,
    session_id: Optional[str] = Query(default=None, min_length=1, max_length=64),
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
) -> dict:
    from app.engines.ml.leakage import audit_ml_artifact_leakage

    assert_session_matches(verified_session_id, session_id, module="experiments")
    run = db.get(ExperimentRun, run_id)
    if run is None:
        raise NotFoundError(
            message=f"Experiment run '{run_id}' not found.",
            module="experiments",
            code="EXPERIMENT_RUN_NOT_FOUND",
        )
    if run.session_id != verified_session_id:
        raise SessionAccessDeniedError(
            message="Experiment run does not belong to the active session.",
            module="experiments",
        )
    result_payload = dict(run.result_json) if isinstance(run.result_json, dict) else run.result_json
    if run.engine_type == "ml" and isinstance(result_payload, dict):
        ds = db.get(Dataset, run.dataset_id) if run.dataset_id else None
        feat_cols = (result_payload.get("data") or {}).get("numeric_features", []) + (
            (result_payload.get("data") or {}).get("categorical_features", [])
        )
        sel_metrics = ((result_payload.get("selected_model_details") or {}).get("metrics") or {})
        affected, audit_note, flagged = audit_ml_artifact_leakage(
            feature_columns=feat_cols,
            test_metrics=sel_metrics,
            confirmed_leakage_columns=result_payload.get("confirmed_leakage_columns"),
            dataset_profile=ds.profile_json if ds else None,
        )
        if affected:
            result_payload["historical_leakage_audit"] = {
                "affected_by_leakage": True,
                "flagged_columns": flagged,
                "note": audit_note,
            }

    return {
        "id": str(run.id),
        "session_id": run.session_id,
        "dataset_id": str(run.dataset_id) if run.dataset_id else None,
        "engine_type": run.engine_type,
        "status": run.status,
        "config_json": run.config_json,
        "result_json": result_payload,
        "error_json": run.error_json,
        "duration_ms": run.duration_ms,
        "created_at": run.created_at,
        "completed_at": run.completed_at,
    }
