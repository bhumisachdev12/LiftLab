from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.analyst.rate_limiter import SlidingWindowRateLimiter, extract_client_ip

from app.config import Settings, get_settings
from app.db.models import WorkspaceSession
from app.db.session import get_db
from app.services.session_service import (
    create_workspace_session,
    require_verified_session,
)

router = APIRouter(prefix="/sessions", tags=["sessions"])


class SessionCreateResponse(BaseModel):
    session_id: str
    session_token: str
    expires_at: datetime


class SessionInfoResponse(BaseModel):
    session_id: str
    expires_at: datetime


def _set_session_cookie(
    response: Response,
    token: str,
    settings: Settings,
) -> None:
    response.set_cookie(
        key=settings.session_cookie_name,
        value=token,
        httponly=True,
        samesite="lax",
        secure=settings.app_env.strip().lower() == "production",
        max_age=settings.session_ttl_hours * 3600,
        path="/",
    )


@router.post("", response_model=SessionCreateResponse, status_code=201)
def create_session(
    http_request: Request,
    response: Response,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> SessionCreateResponse:
    client_ip = extract_client_ip(http_request, settings)
    SlidingWindowRateLimiter(
        max_requests=settings.session_create_rate_limit_requests,
        window_seconds=settings.session_create_rate_limit_window_seconds,
        module="security",
        limit_label="Session creation",
    ).check_and_consume(f"ip:sessions:{client_ip}", db=db)
    sid, token, row = create_workspace_session(db=db, settings=settings)
    _set_session_cookie(response, token, settings)
    return SessionCreateResponse(
        session_id=sid,
        session_token=token,
        expires_at=row.expires_at,
    )


@router.get("/current", response_model=SessionInfoResponse)
def get_current_session(
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
) -> SessionInfoResponse:
    row = db.get(WorkspaceSession, verified_session_id)
    assert row is not None
    return SessionInfoResponse(
        session_id=row.session_id,
        expires_at=row.expires_at,
    )


@router.post("/refresh", response_model=SessionInfoResponse)
def refresh_session(
    verified_session_id: str = Depends(require_verified_session),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> SessionInfoResponse:
    row = db.get(WorkspaceSession, verified_session_id)
    assert row is not None
    now = datetime.now(timezone.utc)
    row.expires_at = now + timedelta(hours=settings.session_ttl_hours)
    row.last_seen_at = now
    db.commit()
    db.refresh(row)
    return SessionInfoResponse(
        session_id=row.session_id,
        expires_at=row.expires_at,
    )
