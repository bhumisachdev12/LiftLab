from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
import time
from typing import Optional

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.core.errors import LLMRateLimitError
from app.db.models import RateLimitEvent


class SlidingWindowRateLimiter:
    """Multi-process DB-backed sliding-window rate limiter with in-memory unit fallback."""

    def __init__(self, max_requests: int = 30, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def check_and_consume(self, key: str, db: Optional[Session] = None) -> None:
        if db is None:
            now_mono = time.monotonic()
            cutoff_mono = now_mono - self.window_seconds
            q = self._buckets[key]
            while q and q[0] < cutoff_mono:
                q.popleft()
            if len(q) >= self.max_requests:
                raise LLMRateLimitError(
                    message=(
                        f"Analyst rate limit exceeded ({self.max_requests} queries per "
                        f"{self.window_seconds}s). Please wait before sending another query."
                    ),
                    details={
                        "max_requests": self.max_requests,
                        "window_seconds": self.window_seconds,
                    },
                )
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
            raise LLMRateLimitError(
                message=(
                    f"Analyst rate limit exceeded ({self.max_requests} queries per "
                    f"{self.window_seconds}s). Please wait before sending another query."
                ),
                details={
                    "max_requests": self.max_requests,
                    "window_seconds": self.window_seconds,
                },
            )
        db.add(RateLimitEvent(rate_key=key, created_at=now_utc))
        db.commit()

    def reset(self, db: Optional[Session] = None) -> None:
        self._buckets.clear()
        if db is not None:
            db.execute(delete(RateLimitEvent))
            db.commit()
