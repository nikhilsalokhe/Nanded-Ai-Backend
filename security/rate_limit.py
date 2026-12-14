"""In-memory sliding-window rate limits (per process; use a shared store if the backend is scaled out)."""
from __future__ import annotations

import time
from collections import defaultdict, deque

from fastapi import Request

from config import settings

_hits: dict[str, deque[float]] = defaultdict(deque)


def client_ip(request: Request) -> str:
    if settings.trust_proxy:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def allow(key: str, limit: int, window_seconds: float = 60.0) -> bool:
    now = time.monotonic()
    window = _hits[key]
    while window and now - window[0] > window_seconds:
        window.popleft()
    if len(window) >= limit:
        return False
    window.append(now)
    return True


def reset() -> None:
    _hits.clear()
