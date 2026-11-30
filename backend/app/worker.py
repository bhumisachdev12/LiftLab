"""Separate persistent worker process for asynchronous LiftLab jobs.

Run natively as:
    python -m app.worker
    python -m app.worker --once
"""

import argparse
from contextlib import contextmanager
import logging
import os
import signal
import socket
import sys
import threading
import time
from typing import Any, Callable, Iterator
from uuid import UUID

from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.core.memory import release_memory
from app.db.session import SessionLocal
from app.services.job_queue import (
    claim_next_job,
    mark_job_completed,
    mark_job_failed,
    update_job_progress,
)
from app.services.lifecycle_service import cleanup_expired_resources

logger = logging.getLogger("liftlab.worker")

JobHandler = Callable[[Session, UUID, dict[str, Any]], dict[str, Any]]
_HANDLERS: dict[str, JobHandler] = {}
_SHUTDOWN = threading.Event()


def register_handler(job_type: str, handler: JobHandler) -> None:
    _HANDLERS[job_type] = handler


def _handle_foundation_check(
    db: Session, job_id: UUID, payload: dict[str, Any]
) -> dict[str, Any]:
    """Phase 0 verification handler demonstrating progress, retry, and persistence."""
    if payload.get("simulate_fail_always"):
        raise RuntimeError("Simulated permanent worker failure for retry verification.")

    fail_until = int(payload.get("simulate_fail_until_attempt", 0))
    from app.db.models import Job

    job = db.get(Job, job_id)
    current_attempt = job.attempts if job is not None else 1
    if fail_until > 0 and current_attempt <= fail_until:
        raise RuntimeError(
            f"Simulated transient failure on attempt {current_attempt}/{fail_until}."
        )

    update_job_progress(db, job_id, 35, "validating_payload")
    update_job_progress(db, job_id, 75, "executing_task")
    return {
        "acknowledged": True,
        "attempt": current_attempt,
        "echo": payload.get("echo", "ok"),
    }


def _handle_ml_train(
    db: Session, job_id: UUID, payload: dict[str, Any]
) -> dict[str, Any]:
    """Execute dataset-agnostic binary classification training in the worker process."""
    from app.engines.ml.preparation import load_dataset_dataframe, validate_and_prepare_ml_data
    from app.engines.ml.trainer import train_and_evaluate_models
    from app.schemas.job import TrainingMode
    from app.schemas.ml import ModelPreference
    from app.services.artifact_service import save_ml_model
    from app.services.dataset_service import assert_study_design_allowed, get_dataset_or_404
    from app.db.models import Job

    settings = get_settings()
    job = db.get(Job, job_id)
    if job is None:
        raise RuntimeError(f"Job '{job_id}' vanished before execution.")

    dataset_id = UUID(str(payload["dataset_id"]))
    dataset = get_dataset_or_404(db, dataset_id)
    assert_study_design_allowed(dataset, "ml")

    update_job_progress(db, job_id, 5, "loading_dataset")
    df = load_dataset_dataframe(dataset)

    training_mode = TrainingMode(payload.get("training_mode", "fast"))
    model_preference = ModelPreference(payload.get("model_preference", "auto"))

    from app.core.errors import ValidationError

    prepared, _ = validate_and_prepare_ml_data(
        dataset=dataset,
        df=df,
        target_column=payload["target_column"],
        positive_label=payload.get("positive_label"),
        drop_columns=payload.get("drop_columns") or [],
        exclude_detected_identifiers=payload.get("exclude_detected_identifiers", True),
        exclude_constant_columns=payload.get("exclude_constant_columns", True),
        training_mode=training_mode,
        random_state=int(payload.get("random_state", 42)),
    )
    if prepared.confirmed_leakage_columns and not payload.get("allow_confirmed_leakage", False):
        raise ValidationError(
            message=(
                f"Training blocked due to confirmed target leakage: {', '.join(prepared.confirmed_leakage_columns)}."
            ),
            module="ml",
            code="CONFIRMED_TARGET_LEAKAGE",
            details={"confirmed_leakage_columns": prepared.confirmed_leakage_columns},
        )

    del df
    artifacts = train_and_evaluate_models(
        prepared=prepared,
        dataset_name=dataset.name,
        target_column=payload["target_column"],
        study_design=dataset.study_design,
        training_mode=training_mode,
        model_preference=model_preference,
        custom_threshold=payload.get("custom_threshold"),
        random_state=int(payload.get("random_state", 42)),
        progress_cb=lambda pct, stage: update_job_progress(db, job_id, pct, stage),
    )

    if job.experiment_run_id is None:
        raise RuntimeError("ML training job is missing linked experiment_run_id.")

    update_job_progress(db, job_id, 96, "persisting_model_artifact")
    saved_model = save_ml_model(
        db=db,
        settings=settings,
        run_id=job.experiment_run_id,
        model_name=artifacts.selected_model_name,
        threshold=artifacts.selected_threshold,
        feature_schema=artifacts.feature_schema,
        target_mapping=artifacts.target_mapping,
        bundle=artifacts.model_bundle,
        session_id=job.session_id,
        dataset_id=dataset.id,
        model_version="1.0.0",
        training_config=artifacts.training_config,
        evaluation_metrics=artifacts.evaluation_metrics,
    )

    result_json = dict(artifacts.result_json)
    result_json["model_id"] = str(saved_model.id)
    result_json["model_version"] = saved_model.model_version
    result_json["artifact_size_bytes"] = saved_model.artifact_size_bytes
    return result_json


def _handle_ab_test(
    db: Session, job_id: UUID, payload: dict[str, Any]
) -> dict[str, Any]:
    """Execute Classical A/B Testing + CUPED in the separate worker process."""
    from app.engines.ab_testing.runner import run_classical_ab_analysis
    from app.services.dataset_service import (
        assert_study_design_allowed,
        get_dataset_or_404,
        load_dataset_csv,
    )

    dataset_id = UUID(str(payload["dataset_id"]))
    dataset = get_dataset_or_404(db, dataset_id)
    assert_study_design_allowed(dataset, "ab_test")

    update_job_progress(db, job_id, 5, "loading_experiment_dataset")
    df = load_dataset_csv(dataset)

    return run_classical_ab_analysis(
        df=df,
        dataset_name=dataset.name,
        study_design=dataset.study_design,
        group_column=payload["group_column"],
        control_label=payload["control_label"],
        treatment_label=payload["treatment_label"],
        conversion_column=payload["conversion_column"],
        user_id_column=payload.get("user_id_column"),
        cuped_covariate_column=payload.get("cuped_covariate_column"),
        guardrail_columns=payload.get("guardrail_columns") or [],
        segment_columns=payload.get("segment_columns") or [],
        alpha=float(payload.get("alpha", 0.05)),
        srm_alpha=float(payload.get("srm_alpha", 0.001)),
        expected_control_ratio=float(payload.get("expected_control_ratio", 0.5)),
        allow_multi_arm_subset=bool(payload.get("allow_multi_arm_subset", False)),
        n_bootstraps=int(payload.get("n_bootstraps", 10000)),
        random_state=int(payload.get("random_state", 42)),
        progress_cb=lambda pct, stage: update_job_progress(db, job_id, pct, stage),
    )


def _handle_sequential(
    db: Session, job_id: UUID, payload: dict[str, Any]
) -> dict[str, Any]:
    """Execute sequential hypothesis testing (mSPRT or alpha-spending) in the worker process."""
    from app.engines.sequential.runner import run_sequential_analysis
    from app.schemas.sequential import SequentialMethod
    from app.services.dataset_service import (
        assert_study_design_allowed,
        get_dataset_or_404,
        load_dataset_csv,
    )

    df = None
    source_label = "inline_checkpoints"
    study_design = "randomized"

    if payload.get("dataset_id"):
        dataset_id = UUID(str(payload["dataset_id"]))
        dataset = get_dataset_or_404(db, dataset_id)
        assert_study_design_allowed(dataset, "sequential")
        update_job_progress(db, job_id, 5, "loading_sequential_dataset")
        df = load_dataset_csv(dataset)
        source_label = dataset.name
        study_design = dataset.study_design

    return run_sequential_analysis(
        source_label=source_label,
        study_design=study_design,
        df=df,
        raw_checkpoints=payload.get("checkpoints"),
        checkpoints_are_cumulative=bool(payload.get("checkpoints_are_cumulative", False)),
        checkpoint_column=payload.get("checkpoint_column"),
        num_checkpoints=int(payload.get("num_checkpoints", 10)),
        group_column=payload.get("group_column", "group"),
        control_label=payload.get("control_label", "control"),
        treatment_label=payload.get("treatment_label", "treatment"),
        conversion_column=payload.get("conversion_column", "converted"),
        user_id_column=payload.get("user_id_column"),
        method=SequentialMethod(payload.get("method", "msprt")),
        alpha=float(payload.get("alpha", 0.05)),
        min_sample_per_group=int(payload.get("min_sample_per_group", 50)),
        msprt_tau=float(payload.get("msprt_tau", 0.05)),
        planned_max_n=payload.get("planned_max_n"),
        enable_futility=bool(payload.get("enable_futility", True)),
        futility_mde=float(payload.get("futility_mde", 0.03)),
        futility_cp_threshold=float(payload.get("futility_cp_threshold", 0.10)),
        futility_min_info_fraction=float(payload.get("futility_min_info_fraction", 0.35)),
        progress_cb=lambda pct, stage: update_job_progress(db, job_id, pct, stage),
    )


def _handle_bandit(
    db: Session, job_id: UUID, payload: dict[str, Any]
) -> dict[str, Any]:
    """Execute Multi-Armed Bandit simulation/replay and persist pull events."""
    from sqlalchemy import delete, insert

    from app.db.models import BanditEvent, Job
    from app.engines.bandits.runner import run_bandit_experiment
    from app.schemas.bandit import BanditAlgorithm
    from app.services.dataset_service import (
        assert_study_design_allowed,
        get_dataset_or_404,
        load_dataset_csv,
    )

    job = db.get(Job, job_id)
    if job is None or job.experiment_run_id is None:
        raise RuntimeError(f"Bandit job '{job_id}' missing linked experiment_run_id.")

    df = None
    source_label = "simulated_arms"
    study_design = "bandit"

    if payload.get("dataset_id"):
        dataset_id = UUID(str(payload["dataset_id"]))
        dataset = get_dataset_or_404(db, dataset_id)
        assert_study_design_allowed(dataset, "bandit")
        update_job_progress(db, job_id, 5, "loading_bandit_dataset")
        df = load_dataset_csv(dataset)
        source_label = dataset.name
        study_design = dataset.study_design

    result_json, events = run_bandit_experiment(
        source_label=source_label,
        study_design=study_design,
        algorithm=BanditAlgorithm(payload.get("algorithm", "both")),
        reward_metric=payload.get("reward_metric", "converted"),
        arms_config=payload.get("arms"),
        rounds=int(payload.get("rounds", 1000)),
        df=df,
        arm_column=payload.get("arm_column", "arm"),
        reward_column=payload.get("reward_column", "reward"),
        prior_alpha=float(payload.get("prior_alpha", 1.0)),
        prior_beta=float(payload.get("prior_beta", 1.0)),
        ucb_c=float(payload.get("ucb_c", 1.0)),
        random_state=int(payload.get("random_state", 42)),
        progress_cb=lambda pct, stage: update_job_progress(db, job_id, pct, stage),
    )

    update_job_progress(db, job_id, 95, "persisting_bandit_events")
    run_id = job.experiment_run_id
    db.execute(delete(BanditEvent).where(BanditEvent.run_id == run_id))
    if events:
        db.execute(
            insert(BanditEvent),
            [{"run_id": run_id, **ev} for ev in events],
        )
    db.commit()
    return result_json


register_handler("foundation_check", _handle_foundation_check)
register_handler("ml_train", _handle_ml_train)
register_handler("ab_test", _handle_ab_test)
register_handler("sequential", _handle_sequential)
register_handler("bandit", _handle_bandit)


def process_one_job(
    db: Session,
    worker_id: str,
    lock_timeout_seconds: int = 600,
    retry_base_seconds: int = 2,
) -> bool:
    """Claim and execute a single queued job. Returns True if a job was processed."""
    job = claim_next_job(
        db=db,
        worker_id=worker_id,
        lock_timeout_seconds=lock_timeout_seconds,
    )
    if job is None:
        return False

    handler = _HANDLERS.get(job.job_type)
    if handler is None:
        mark_job_failed(
            db=db,
            job_id=job.id,
            error_message=f"No handler registered for job_type='{job.job_type}'.",
            retry_base_seconds=retry_base_seconds,
        )
        return True

    started = time.monotonic()
    try:
        logger.info(
            "Executing job=%s type=%s attempt=%s/%s",
            job.id,
            job.job_type,
            job.attempts,
            job.max_attempts,
        )
        result = handler(db, job.id, job.payload_json or {})
        elapsed_ms = int((time.monotonic() - started) * 1000)
        mark_job_completed(db, job.id, result_json=result, duration_ms=elapsed_ms)
        logger.info("Completed job=%s in %dms", job.id, elapsed_ms)
    except Exception as exc:
        logger.exception("Job=%s failed on attempt=%s: %s", job.id, job.attempts, exc)
        mark_job_failed(
            db=db,
            job_id=job.id,
            error_message=str(exc),
            retry_base_seconds=retry_base_seconds,
        )
    return True


def _signal_handler(signum: int, _frame: Any) -> None:
    logger.info("Received signal %s; shutting down worker gracefully...", signum)
    _SHUTDOWN.set()


def _run_lifecycle_cleanup(settings: Settings) -> None:
    """Prune expired ephemeral storage and sessions without interrupting job processing."""
    try:
        with SessionLocal() as db:
            summary = cleanup_expired_resources(db=db, settings=settings)
        if any(
            summary[key] > 0
            for key in (
                "datasets_deleted",
                "files_deleted",
                "orphans_deleted",
                "sessions_deleted",
                "rate_limits_deleted",
            )
        ):
            logger.info("Lifecycle cleanup completed: %s", summary)
    except Exception:
        logger.exception("Lifecycle cleanup failed")


def run_worker(once: bool = False, embedded: bool = False) -> None:
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    worker_id = f"{socket.gethostname()}:{os.getpid()}"
    if not embedded:  # signal handlers may only be set from the main thread
        signal.signal(signal.SIGINT, _signal_handler)
        signal.signal(signal.SIGTERM, _signal_handler)

    logger.info("LiftLab worker started (worker_id=%s, once=%s)", worker_id, once)
    _run_lifecycle_cleanup(settings)
    last_cleanup_ts = time.monotonic()

    while not _SHUTDOWN.is_set():
        now_monotonic = time.monotonic()
        if (
            not once
            and now_monotonic - last_cleanup_ts >= settings.lifecycle_cleanup_interval_seconds
        ):
            _run_lifecycle_cleanup(settings)
            last_cleanup_ts = now_monotonic

        with SessionLocal() as db:
            processed = process_one_job(
                db=db,
                worker_id=worker_id,
                lock_timeout_seconds=settings.worker_lock_timeout_seconds,
                retry_base_seconds=settings.worker_retry_base_seconds,
            )
        if once:
            if not processed:
                break
            continue
        if processed:
            release_memory()
        else:
            _SHUTDOWN.wait(settings.worker_poll_interval_seconds)

    logger.info("LiftLab worker stopped.")


def _run_embedded_worker() -> None:
    while not _SHUTDOWN.is_set():
        try:
            run_worker(embedded=True)
        except Exception:  # e.g. database briefly unreachable
            logger.exception("Embedded worker stopped unexpectedly; restarting in 5s")
            _SHUTDOWN.wait(5)


@contextmanager
def embedded_worker() -> Iterator[None]:
    """Run the job worker on a background thread for the lifetime of the API process."""
    _SHUTDOWN.clear()
    # Hand the interpreter lock to API requests quickly while a job is computing
    previous_interval = sys.getswitchinterval()
    sys.setswitchinterval(0.001)
    thread = threading.Thread(target=_run_embedded_worker, name="liftlab-worker", daemon=True)
    thread.start()
    try:
        yield
    finally:
        _SHUTDOWN.set()
        thread.join(timeout=5)  # an unfinished job is retried after WORKER_LOCK_TIMEOUT_SECONDS
        sys.setswitchinterval(previous_interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LiftLab persistent job worker")
    parser.add_argument(
        "--once",
        action="store_true",
        help="Drain currently eligible jobs and exit.",
    )
    args = parser.parse_args()
    run_worker(once=args.once)
