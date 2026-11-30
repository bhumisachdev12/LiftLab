from collections.abc import Iterator
import json
import logging
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.analyst.context import build_analyst_context
from app.analyst.groundedness import validate_response_grounding
from app.analyst.prompts import build_prompt_messages
from app.analyst.providers import DeterministicFallbackProvider, LLMProvider, get_llm_provider
from app.config import Settings
from app.core.errors import LLMProviderError, NotFoundError, SessionAccessDeniedError
from app.db.models import AnalystMessage, ExperimentRun
from app.schemas.analyst import AnalystMessageResponse, AnalystMode

logger = logging.getLogger("liftlab.analyst")

DEFAULT_MODE_PROMPTS: dict[AnalystMode, str] = {
    AnalystMode.PLAIN: "Explain the experiment results in plain language.",
    AnalystMode.TECHNICAL: "Provide a technical statistical breakdown of these results.",
    AnalystMode.BUSINESS: "Summarize the business implications, limitations, and evidence-backed next steps.",
    AnalystMode.QA: "Summarize the key findings from these results.",
}


def _load_run_and_history(
    db: Session,
    run_id: UUID,
    max_history: int,
    session_id: str | None = None,
) -> tuple[ExperimentRun, list[dict[str, str]]]:
    run = db.get(ExperimentRun, run_id)
    if run is None:
        raise NotFoundError(
            message=f"Experiment run '{run_id}' not found.",
            module="analyst",
            code="EXPERIMENT_RUN_NOT_FOUND",
        )
    if session_id is not None and run.session_id != session_id:
        raise SessionAccessDeniedError(
            message="Experiment run does not belong to the active session.",
            module="analyst",
        )

    past_rows = (
        db.execute(
            select(AnalystMessage)
            .where(AnalystMessage.run_id == run_id)
            .order_by(AnalystMessage.created_at.desc())
            .limit(max_history)
        )
        .scalars()
        .all()
    )
    history = [
        {"user_query": row.user_query, "response_text": row.response_text}
        for row in reversed(past_rows)
    ]
    return run, history


def _to_message_response(row: AnalystMessage) -> AnalystMessageResponse:
    return AnalystMessageResponse(
        id=row.id,
        run_id=row.run_id,
        mode=AnalystMode(row.mode),
        user_query=row.user_query,
        response_text=row.response_text,
        cited_fields=row.cited_fields or [],
        is_grounded=row.is_grounded,
        ungrounded_values=row.ungrounded_vals or [],
        policy_violations=[],
        provider=row.provider,
        created_at=row.created_at,
    )


def execute_analyst_query(
    db: Session,
    settings: Settings,
    run_id: UUID,
    mode: AnalystMode,
    question: str | None = None,
    provider_override: LLMProvider | None = None,
    session_id: str | None = None,
) -> AnalystMessageResponse:
    run, history = _load_run_and_history(
        db, run_id, settings.llm_max_history_messages, session_id=session_id
    )
    context = build_analyst_context(run)
    user_query = (question or "").strip() or DEFAULT_MODE_PROMPTS[mode]

    messages = build_prompt_messages(
        context=context,
        mode=mode,
        user_query=user_query,
        history=history,
    )

    provider = provider_override or get_llm_provider(settings)
    active_provider_name = provider.provider_name
    try:
        response_text = provider.generate(
            messages=messages,
            context=context,
            mode=mode,
            user_query=user_query,
        )
    except LLMProviderError as exc:
        if provider_override is not None or provider.provider_name == "deterministic_fallback":
            raise
        logger.warning(
            "Primary LLM provider '%s' failed (%s); falling back to deterministic analyst.",
            provider.provider_name,
            exc.code,
        )
        fallback = DeterministicFallbackProvider()
        active_provider_name = fallback.provider_name
        response_text = fallback.generate(
            messages=messages,
            context=context,
            mode=mode,
            user_query=user_query,
        )

    report = validate_response_grounding(
        response_text=response_text,
        result_json=run.result_json or {},
        config_json=run.config_json or {},
        engine_type=run.engine_type,
    )

    msg = AnalystMessage(
        run_id=run.id,
        mode=mode.value,
        user_query=user_query,
        response_text=response_text,
        cited_fields=report.cited_fields,
        is_grounded=report.is_grounded,
        ungrounded_vals=report.ungrounded_values + report.policy_violations,
        provider=active_provider_name,
    )
    db.add(msg)
    db.commit()
    db.refresh(msg)

    return AnalystMessageResponse(
        id=msg.id,
        run_id=msg.run_id,
        mode=AnalystMode(msg.mode),
        user_query=msg.user_query,
        response_text=msg.response_text,
        cited_fields=report.cited_fields,
        is_grounded=report.is_grounded,
        ungrounded_values=report.ungrounded_values,
        policy_violations=report.policy_violations,
        provider=msg.provider,
        created_at=msg.created_at,
    )


def stream_analyst_query(
    db: Session,
    settings: Settings,
    run_id: UUID,
    mode: AnalystMode,
    question: str | None = None,
    provider_override: LLMProvider | None = None,
    session_id: str | None = None,
) -> Iterator[str]:
    """Yield SSE events ('chunk' and final 'done') and persist groundedness audit."""
    run, history = _load_run_and_history(
        db, run_id, settings.llm_max_history_messages, session_id=session_id
    )
    context = build_analyst_context(run)
    user_query = (question or "").strip() or DEFAULT_MODE_PROMPTS[mode]

    messages = build_prompt_messages(
        context=context,
        mode=mode,
        user_query=user_query,
        history=history,
    )
    provider = provider_override or get_llm_provider(settings)
    active_provider_name = provider.provider_name

    chunks: list[str] = []
    try:
        for delta in provider.stream_generate(
            messages=messages,
            context=context,
            mode=mode,
            user_query=user_query,
        ):
            chunks.append(delta)
            yield f"event: chunk\ndata: {json.dumps({'delta': delta})}\n\n"
    except LLMProviderError as exc:
        if len(chunks) > 0:
            logger.warning(
                "LLM streaming interrupted mid-response (%s); emitting SSE error event.",
                exc.code,
            )
            err_payload = {
                "code": exc.code,
                "message": exc.message,
                "partial_text": "".join(chunks).strip(),
            }
            yield f"event: error\ndata: {json.dumps(err_payload)}\n\n"
            return
        if (
            provider_override is not None
            or provider.provider_name == "deterministic_fallback"
        ):
            raise
        logger.warning(
            "Primary LLM streaming provider '%s' failed (%s); falling back to deterministic analyst.",
            provider.provider_name,
            exc.code,
        )
        fallback = DeterministicFallbackProvider()
        active_provider_name = fallback.provider_name
        for delta in fallback.stream_generate(
            messages=messages,
            context=context,
            mode=mode,
            user_query=user_query,
        ):
            chunks.append(delta)
            yield f"event: chunk\ndata: {json.dumps({'delta': delta})}\n\n"
    except Exception as exc:
        logger.exception("Unexpected error during analyst streaming.")
        err_payload = {
            "code": "ANALYST_STREAM_ERROR",
            "message": "The AI Analyst stream was interrupted unexpectedly. Please retry.",
            "partial_text": "".join(chunks).strip(),
        }
        yield f"event: error\ndata: {json.dumps(err_payload)}\n\n"
        return

    full_text = "".join(chunks).strip()
    report = validate_response_grounding(
        response_text=full_text,
        result_json=run.result_json or {},
        config_json=run.config_json or {},
        engine_type=run.engine_type,
    )

    msg = AnalystMessage(
        run_id=run.id,
        mode=mode.value,
        user_query=user_query,
        response_text=full_text,
        cited_fields=report.cited_fields,
        is_grounded=report.is_grounded,
        ungrounded_vals=report.ungrounded_values + report.policy_violations,
        provider=active_provider_name,
    )
    db.add(msg)
    db.commit()
    db.refresh(msg)

    done_payload = {
        "id": str(msg.id),
        "run_id": str(msg.run_id),
        "mode": msg.mode,
        "user_query": msg.user_query,
        "response_text": msg.response_text,
        "cited_fields": report.cited_fields,
        "is_grounded": report.is_grounded,
        "ungrounded_values": report.ungrounded_values,
        "policy_violations": report.policy_violations,
        "provider": msg.provider,
        "created_at": msg.created_at.isoformat(),
    }
    yield f"event: done\ndata: {json.dumps(done_payload)}\n\n"
