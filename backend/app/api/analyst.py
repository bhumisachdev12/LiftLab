from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.analyst.context import ENGINE_GUARDRAILS, build_analyst_context
from app.analyst.rate_limiter import SlidingWindowRateLimiter, extract_client_ip
from app.analyst.service import (
    _load_run_and_history,
    _to_message_response,
    execute_analyst_query,
    stream_analyst_query,
)
from app.config import Settings, get_settings
from app.core.errors import NotFoundError, SessionAccessDeniedError
from app.db.models import AnalystMessage, ExperimentRun
from app.db.session import get_db
from app.schemas.analyst import (
    AnalystMessageResponse,
    AnalystQueryRequest,
    AnalystRunOption,
)
from app.services.session_service import assert_session_matches, require_verified_session

router = APIRouter(prefix="/analyst", tags=["analyst"])

_rate_limiter: SlidingWindowRateLimiter | None = None


def get_rate_limiter(settings: Settings = Depends(get_settings)) -> SlidingWindowRateLimiter:
    global _rate_limiter
    if (
        _rate_limiter is None
        or _rate_limiter.max_requests != settings.llm_rate_limit_requests
        or _rate_limiter.window_seconds != settings.llm_rate_limit_window_seconds
    ):
        _rate_limiter = SlidingWindowRateLimiter(
            max_requests=settings.llm_rate_limit_requests,
            window_seconds=settings.llm_rate_limit_window_seconds,
        )
    return _rate_limiter


def _headline_for_run(run: ExperimentRun) -> str:
    res = run.result_json or {}
    if run.engine_type == "ml":
        sel = res.get("model_selection", {}).get("selected_model", "ML")
        return f"ML: {sel} on {res.get('dataset', 'dataset')}"
    if run.engine_type == "ab_test":
        verdict = res.get("decision", {}).get("verdict", "A/B Test")
        return f"A/B: {verdict} ({res.get('dataset', 'dataset')})"
    if run.engine_type == "sequential":
        dec = res.get("current_decision", "Sequential")
        return f"Sequential ({res.get('method', '')}): {dec}"
    if run.engine_type == "bandit":
        prim = res.get("primary_algorithm", "bandit")
        best = res.get("algorithms", {}).get(prim, {}).get("best_performing_arm_empirical", "")
        return f"Bandit ({prim}): leading={best}"
    return run.engine_type


@router.get("/runs", response_model=list[AnalystRunOption])
def list_analyzable_runs(
    session_id: Optional[str] = Query(default=None, min_length=1, max_length=64),
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
) -> list[AnalystRunOption]:
    assert_session_matches(verified_session_id, session_id, module="analyst")
    rows = (
        db.execute(
            select(ExperimentRun)
            .where(
                ExperimentRun.session_id == verified_session_id,
                ExperimentRun.status == "completed",
            )
            .order_by(ExperimentRun.created_at.desc())
            .limit(40)
        )
        .scalars()
        .all()
    )
    return [
        AnalystRunOption(
            id=r.id,
            engine_type=r.engine_type,
            dataset_name=(r.result_json or {}).get("dataset"),
            study_design=(r.result_json or {}).get("study_design"),
            headline=_headline_for_run(r),
            created_at=r.created_at,
        )
        for r in rows
        if r.result_json
    ]


@router.get("/suggestions/{run_id}")
def get_analyst_suggestions(
    run_id: UUID,
    session_id: Optional[str] = Query(default=None, min_length=1, max_length=64),
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
) -> dict:
    assert_session_matches(verified_session_id, session_id, module="analyst")
    run = db.get(ExperimentRun, run_id)
    if run is None:
        raise NotFoundError(
            message=f"Experiment run '{run_id}' not found.",
            module="analyst",
            code="EXPERIMENT_RUN_NOT_FOUND",
        )
    if run.session_id != verified_session_id:
        raise SessionAccessDeniedError(
            message="Experiment run does not belong to the active session.",
            module="analyst",
        )
    guard = ENGINE_GUARDRAILS.get(run.engine_type, {})
    return {
        "run_id": str(run.id),
        "engine_type": run.engine_type,
        "framing": guard.get("framing", run.engine_type),
        "suggested_questions": guard.get("suggested_questions", []),
    }


@router.get("/history/{run_id}", response_model=list[AnalystMessageResponse])
def get_analyst_history(
    run_id: UUID,
    session_id: Optional[str] = Query(default=None, min_length=1, max_length=64),
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> list[AnalystMessageResponse]:
    assert_session_matches(verified_session_id, session_id, module="analyst")
    run = db.get(ExperimentRun, run_id)
    if run is None:
        raise NotFoundError(
            message=f"Experiment run '{run_id}' not found.",
            module="analyst",
            code="EXPERIMENT_RUN_NOT_FOUND",
        )
    if run.session_id != verified_session_id:
        raise SessionAccessDeniedError(
            message="Experiment run does not belong to the active session.",
            module="analyst",
        )
    rows = (
        db.execute(
            select(AnalystMessage)
            .where(AnalystMessage.run_id == run_id)
            .order_by(AnalystMessage.created_at.desc())
            .limit(settings.llm_max_history_messages * 2)
        )
        .scalars()
        .all()
    )
    return [_to_message_response(row) for row in reversed(rows)]


@router.post("/query", response_model=AnalystMessageResponse)
def query_analyst(
    http_request: Request,
    request: AnalystQueryRequest,
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    limiter: SlidingWindowRateLimiter = Depends(get_rate_limiter),
) -> AnalystMessageResponse:
    assert_session_matches(verified_session_id, request.session_id, module="analyst")
    client_ip = extract_client_ip(http_request, settings)
    SlidingWindowRateLimiter(
        max_requests=settings.analyst_ip_rate_limit_requests,
        window_seconds=settings.analyst_ip_rate_limit_window_seconds,
        module="analyst",
        limit_label="Analyst IP",
    ).check_and_consume(f"ip:analyst:{client_ip}", db=db)
    limiter.check_and_consume(verified_session_id, db=db)
    return execute_analyst_query(
        db=db,
        settings=settings,
        run_id=request.run_id,
        mode=request.mode,
        question=request.question,
        session_id=verified_session_id,
    )


@router.post("/stream")
def stream_analyst(
    http_request: Request,
    request: AnalystQueryRequest,
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    limiter: SlidingWindowRateLimiter = Depends(get_rate_limiter),
) -> StreamingResponse:
    assert_session_matches(verified_session_id, request.session_id, module="analyst")
    client_ip = extract_client_ip(http_request, settings)
    SlidingWindowRateLimiter(
        max_requests=settings.analyst_ip_rate_limit_requests,
        window_seconds=settings.analyst_ip_rate_limit_window_seconds,
        module="analyst",
        limit_label="Analyst IP",
    ).check_and_consume(f"ip:analyst:{client_ip}", db=db)
    limiter.check_and_consume(verified_session_id, db=db)
    # Pre-validate run existence, session ownership & completed result context before streaming begins
    run, _ = _load_run_and_history(
        db,
        request.run_id,
        settings.llm_max_history_messages,
        session_id=verified_session_id,
    )
    build_analyst_context(run)

    return StreamingResponse(
        stream_analyst_query(
            db=db,
            settings=settings,
            run_id=request.run_id,
            mode=request.mode,
            question=request.question,
            session_id=verified_session_id,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
