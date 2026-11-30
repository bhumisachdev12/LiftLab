from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
from typing import Optional
from uuid import UUID

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from app.config import Settings
from app.db.models import Dataset, ExperimentRun, Job, MLModel, RateLimitEvent, WorkspaceSession

logger = logging.getLogger("liftlab.lifecycle")


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def cleanup_expired_resources(
    db: Session,
    settings: Settings,
    now: Optional[datetime] = None,
) -> dict[str, int]:
    """Idempotently remove expired CSVs, temporary dataset/session/rate-limit records,
    while preserving completed experiment history and skipping active in-progress jobs.
    """
    ref_now = now or datetime.now(timezone.utc)
    upload_root = settings.upload_dir.resolve()
    samples_dir = (upload_root / "samples").resolve()

    # 1. Identify resources protected by active (queued/running/retry_scheduled) jobs
    active_jobs = (
        db.execute(
            select(Job).where(Job.status.in_(["queued", "running", "retry_scheduled"]))
        )
        .scalars()
        .all()
    )
    protected_dataset_ids: set[UUID] = set()
    protected_session_ids: set[str] = set()
    active_run_ids: set[UUID] = set()

    for job in active_jobs:
        protected_session_ids.add(job.session_id)
        if job.experiment_run_id is not None:
            active_run_ids.add(job.experiment_run_id)
        payload = job.payload_json or {}
        ds_raw = payload.get("dataset_id")
        if ds_raw:
            try:
                protected_dataset_ids.add(UUID(str(ds_raw)))
            except ValueError:
                pass

    if active_run_ids:
        linked_ds = (
            db.execute(
                select(ExperimentRun.dataset_id).where(
                    ExperimentRun.id.in_(active_run_ids),
                    ExperimentRun.dataset_id.is_not(None),
                )
            )
            .scalars()
            .all()
        )
        for ds_id in linked_ds:
            if ds_id is not None:
                protected_dataset_ids.add(ds_id)

    # 2. Delete expired datasets (and local CSVs) unless currently in active processing;
    # preserve completed ExperimentRun & MLModel records by nulling dataset_id first.
    all_datasets = db.execute(select(Dataset)).scalars().all()
    datasets_deleted = 0
    files_deleted = 0

    for ds in all_datasets:
        if _ensure_utc(ds.expires_at) > ref_now:
            continue
        if ds.id in protected_dataset_ids:
            continue

        if ds.storage_path:
            try:
                csv_path = Path(ds.storage_path).resolve()
                if (
                    csv_path.is_relative_to(upload_root)
                    and not csv_path.is_relative_to(samples_dir)
                    and csv_path.exists()
                    and csv_path.is_file()
                ):
                    csv_path.unlink(missing_ok=True)
                    files_deleted += 1
            except Exception:
                logger.warning("Failed to delete expired CSV for dataset=%s", ds.id)

        db.execute(
            update(ExperimentRun)
            .where(ExperimentRun.dataset_id == ds.id)
            .values(dataset_id=None)
        )
        db.execute(
            update(MLModel)
            .where(MLModel.dataset_id == ds.id)
            .values(dataset_id=None)
        )
        db.delete(ds)
        datasets_deleted += 1

    db.flush()

    # 3. Clean orphaned expired upload files (older than TTL, not referenced by active Datasets, never samples/)
    active_paths: set[Path] = set()
    remaining_paths = (
        db.execute(select(Dataset.storage_path).where(Dataset.storage_path.is_not(None)))
        .scalars()
        .all()
    )
    for p in remaining_paths:
        if p:
            try:
                active_paths.add(Path(p).resolve())
            except Exception:
                pass

    orphan_cutoff_ts = (ref_now - timedelta(hours=settings.session_ttl_hours)).timestamp()
    orphans_deleted = 0
    if upload_root.exists():
        for item in upload_root.rglob("*.csv"):
            try:
                resolved = item.resolve()
                if resolved.is_relative_to(samples_dir):
                    continue
                if resolved in active_paths:
                    continue
                if item.stat().st_mtime <= orphan_cutoff_ts:
                    item.unlink(missing_ok=True)
                    orphans_deleted += 1
            except Exception:
                continue

        # Remove empty session upload directories (excluding upload_root & samples_dir)
        for sub in list(upload_root.iterdir()):
            try:
                if sub.is_dir() and sub.resolve() != samples_dir and not any(sub.iterdir()):
                    sub.rmdir()
            except Exception:
                continue

    # 4. Remove expired workspace sessions not tied to active jobs
    all_sessions = db.execute(select(WorkspaceSession)).scalars().all()
    sessions_deleted = 0
    for ws in all_sessions:
        if _ensure_utc(ws.expires_at) <= ref_now and ws.session_id not in protected_session_ids:
            db.delete(ws)
            sessions_deleted += 1

    # 5. Remove stale rate limit events
    rl_cutoff = ref_now - timedelta(seconds=max(settings.llm_rate_limit_window_seconds, 3600))
    rl_res = db.execute(delete(RateLimitEvent).where(RateLimitEvent.created_at < rl_cutoff))
    rate_limits_deleted = int(rl_res.rowcount or 0)

    db.commit()
    return {
        "datasets_deleted": datasets_deleted,
        "files_deleted": files_deleted,
        "orphans_deleted": orphans_deleted,
        "sessions_deleted": sessions_deleted,
        "rate_limits_deleted": rate_limits_deleted,
    }
