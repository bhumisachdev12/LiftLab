from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
import ipaddress
import time
from typing import Optional

from fastapi import Request
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import LLMRateLimitError, RateLimitError
from app.db.models import RateLimitEvent


def _is_valid_ip(value: str) -> bool:
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        return False


def _ip_matches_trusted_list(ip_str: str, trusted_entries: list[str]) -> bool:
    if not trusted_entries or not _is_valid_ip(ip_str):
        return False
    addr = ipaddress.ip_address(ip_str)
    for entry in trusted_entries:
        candidate = entry.strip()
        if not candidate:
            continue
        try:
            if "/" in candidate:
                if addr in ipaddress.ip_network(candidate, strict=False):
                    return True
            else:
                if addr == ipaddress.ip_address(candidate):
                    return True
        except ValueError:
            continue
    return False


def extract_client_ip(request: Request, settings: Settings) -> str:
    """Resolve client IP safely, trusting forwarded headers only from configured proxies."""
    peer_ip = (request.client.host if request.client and request.client.host else "unknown").strip()
    trusted = list(getattr(settings, "trusted_proxy_ips", []) or [])
    if not _ip_matches_trusted_list(peer_ip, trusted):
        return peer_ip

    header_name = settings.client_ip_header.strip()
    if header_name:
        header_ip = request.headers.get(header_name, "").strip()
        if _is_valid_ip(header_ip):
            return header_ip

    xff = request.headers.get("x-forwarded-for", "")
    if xff:
        parts = [p.strip() for p in xff.split(",") if p.strip()]
        for candidate in reversed(parts):
            if not _is_valid_ip(candidate):
                continue
            if not _ip_matches_trusted_list(candidate, trusted):
                return candidate

    x_real_ip = request.headers.get("x-real-ip", "").strip()
    if x_real_ip and _is_valid_ip(x_real_ip):
        return x_real_ip
    return peer_ip


class SlidingWindowRateLimiter:
    """Multi-process DB-backed sliding-window rate limiter with in-memory unit fallback."""

    def __init__(
        self,
        max_requests: int = 30,
        window_seconds: int = 60,
        module: str = "analyst",
        limit_label: str = "Analyst",
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.module = module
        self.limit_label = limit_label
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def _raise_limit_error(self) -> None:
        details = {
            "max_requests": self.max_requests,
            "window_seconds": self.window_seconds,
        }
        if self.module == "analyst":
            raise LLMRateLimitError(
                message=(
                    f"{self.limit_label} rate limit exceeded ({self.max_requests} requests per "
                    f"{self.window_seconds}s). Please wait before trying again."
                ),
                details=details,
            )
        raise RateLimitError(
            message=(
                f"{self.limit_label} rate limit exceeded ({self.max_requests} requests per "
                f"{self.window_seconds}s). Please wait before trying again."
            ),
            module=self.module,
            details=details,
        )

    def check_and_consume(self, key: str, db: Optional[Session] = None) -> None:
        if db is None:
            now_mono = time.monotonic()
            cutoff_mono = now_mono - self.window_seconds
            q = self._buckets[key]
            while q and q[0] < cutoff_mono:
                q.popleft()
            if len(q) >= self.max_requests:
                self._raise_limit_error()
            q.append(now_mono)
            return

        now_utc = datetime.now(timezone.utc)
        cutoff_utc = now_utc - timedelta(seconds=self.window_seconds)
        db.execute(
            delete(RateLimitEvent).where(
                RateLimitEvent.rate_key == key,
                RateLimitEvent.created_at < cutoff_utc,
            )
        )
        active_count = int(
            db.execute(
                select(func.count(RateLimitEvent.id)).where(
                    RateLimitEvent.rate_key == key,
                    RateLimitEvent.created_at >= cutoff_utc,
                )
            ).scalar_one()
        )
        if active_count >= self.max_requests:
            db.commit()
            self._raise_limit_error()
        db.add(RateLimitEvent(rate_key=key, created_at=now_utc))
        db.commit()

    def reset(self, db: Optional[Session] = None) -> None:
        self._buckets.clear()
        if db is not None:
            db.execute(delete(RateLimitEvent))
            db.commit()
