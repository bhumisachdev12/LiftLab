from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.db.session import get_db
from app.schemas.common import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> HealthResponse:
    db_status = "ok"
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        db_status = "unreachable"

    llm_configured = bool(settings.groq_api_key.strip())
    return HealthResponse(
        status="ok" if db_status == "ok" else "degraded",
        database=db_status,
        environment=settings.app_env,
        llm_provider=settings.llm_provider,
        llm_configured=llm_configured,
        llm_model=settings.groq_model,
        engines_ready={
            "foundation": "ready",
            "ml": "ready",
            "ab_testing": "ready",
            "sequential": "ready",
            "bandits": "ready",
            "analyst": "ready" if (settings.llm_provider == "groq" and llm_configured) else "fallback",
        },
    )
