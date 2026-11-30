from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import secrets
from typing import Optional

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.core.errors import LiftLabError, SessionAccessDeniedError
from app.db.models import WorkspaceSession
from app.db.session import get_db
from app.services.dataset_service import validate_session_id


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _get_signing_key(settings: Settings) -> bytes:
    configured = settings.session_secret_key.strip()
    if configured:
        return configured.encode("utf-8")
    if settings.app_env.strip().lower() == "production":
        raise RuntimeError("SESSION_SECRET_KEY must be configured in production.")
    # Deterministic dev/test key shared across multi-worker processes when SESSION_SECRET_KEY is unset
    digest = hashlib.sha256(f"liftlab-dev-session:{settings.database_url}".encode("utf-8")).digest()
    return digest


def _sign_payload(payload: str, key: bytes) -> str:
    return hmac.new(key, payload.encode("utf-8"), hashlib.sha256).hexdigest()


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def create_workspace_session(
    db: Session,
    settings: Settings,
    session_id: Optional[str] = None,
) -> tuple[str, str, WorkspaceSession]:
    """Create a server-issued session with HMAC-signed token stored hashed in DB."""
    sid = validate_session_id(session_id) if session_id is not None else f"ll_{secrets.token_urlsafe(9)}"
    nonce = secrets.token_urlsafe(24)
    payload = f"{sid}.{nonce}"
    sig = _sign_payload(payload, _get_signing_key(settings))
    token = f"{payload}.{sig}"
    token_hash = _hash_token(token)

    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(hours=settings.session_ttl_hours)

    existing = db.get(WorkspaceSession, sid)
    if existing is not None:
        existing.token_hash = token_hash
        existing.expires_at = expires_at
        existing.last_seen_at = now
        row = existing
    else:
        row = WorkspaceSession(
            session_id=sid,
            token_hash=token_hash,
            created_at=now,
            expires_at=expires_at,
            last_seen_at=now,
        )
        db.add(row)
    db.commit()
    db.refresh(row)
    return sid, token, row


def extract_session_token(request: Request, settings: Settings) -> Optional[str]:
    header_tok = request.headers.get("X-LiftLab-Session")
    if header_tok and header_tok.strip():
        return header_tok.strip()
    auth_header = request.headers.get("Authorization")
    if auth_header and auth_header.lower().startswith("bearer "):
        candidate = auth_header[7:].strip()
        if candidate:
            return candidate
    cookie_tok = request.cookies.get(settings.session_cookie_name)
    if cookie_tok and cookie_tok.strip():
        return cookie_tok.strip()
    return None


def verify_session_token(
    token: str,
    db: Session,
    settings: Settings,
) -> WorkspaceSession:
    """Verify HMAC signature, server DB token hash match, and expiration."""
    parts = token.split(".")
    if len(parts) != 3 or not all(parts):
        raise LiftLabError(
            code="INVALID_SESSION_TOKEN",
            message="Malformed or invalid session token.",
            status_code=401,
            module="security",
        )
    sid, nonce, supplied_sig = parts
    expected_sig = _sign_payload(f"{sid}.{nonce}", _get_signing_key(settings))
    if not hmac.compare_digest(supplied_sig, expected_sig):
        raise LiftLabError(
            code="INVALID_SESSION_TOKEN",
            message="Session token signature verification failed.",
            status_code=401,
            module="security",
        )

    row = db.get(WorkspaceSession, sid)
    if row is None or not hmac.compare_digest(_hash_token(token), row.token_hash):
        raise LiftLabError(
            code="INVALID_SESSION_TOKEN",
            message="Session token is invalid or has been revoked.",
            status_code=401,
            module="security",
        )

    now = datetime.now(timezone.utc)
    if _ensure_utc(row.expires_at) <= now:
        raise LiftLabError(
            code="SESSION_EXPIRED",
            message="Workspace session has expired. Start a new session to continue.",
            status_code=401,
            module="security",
        )

    row.last_seen_at = now
    db.commit()
    return row


def require_verified_session(
    request: Request,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> str:
    """FastAPI dependency enforcing server-validated session authentication."""
    token = extract_session_token(request, settings)
    if not token:
        raise LiftLabError(
            code="SESSION_TOKEN_MISSING",
            message="A valid server-issued session token is required.",
            status_code=401,
            module="security",
        )
    row = verify_session_token(token, db=db, settings=settings)
    return row.session_id


def assert_session_matches(
    verified_session_id: str,
    supplied_session_id: Optional[str],
    module: str = "security",
) -> str:
    """Validate optional client session_id parameter against the server-verified session."""
    if supplied_session_id is not None:
        cleaned = validate_session_id(supplied_session_id)
        if cleaned != verified_session_id:
            raise SessionAccessDeniedError(
                message="Requested session_id does not match the authenticated session.",
                module=module,
            )
    return verified_session_id
