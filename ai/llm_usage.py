"""Usage guard and usage log for the hosted models, kept per provider (Groq, OpenRouter).

- Configurable limits per minute and per day for each provider (``GROQ_MAX_REQUESTS_*``,
  ``OPENROUTER_MAX_REQUESTS_*``) and per month for both together (``LLM_MAX_REQUESTS_PER_MONTH``). Once a limit is
  reached that provider is not called; the deterministic, record-based answers keep working.
- When a provider reports that its free quota is used up, it is not called again until the quota resets (the time
  the provider gives, otherwise the next UTC midnight) instead of failing request after request.
- Every call is logged with metadata only: time, provider, model, purpose, outcome, latency and token counts. No
  message text, no customer id, no API key.

Counts are kept in memory and, when MongoDB is reachable, seeded from the usage log so a restart does not reset
the day's or month's counts.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from config import settings

log = logging.getLogger("nanded.llm")

_lock = threading.Lock()


@dataclass
class _State:
    minute: deque = field(default_factory=deque)
    day_key: Optional[str] = None
    day_count: int = 0
    blocked_until: Optional[datetime] = None
    blocked_reason: Optional[str] = None
    last: dict[str, Any] = field(default_factory=dict)


_states: dict[str, _State] = {}
_month_key: Optional[str] = None
_month_count = 0
_seeded = False


@dataclass(frozen=True)
class Refusal:
    reason: str  # "minute_limit" | "daily_limit" | "monthly_limit" | "quota_exhausted"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _state(provider: str) -> _State:
    return _states.setdefault(provider, _State())


def _seed(now: datetime) -> None:
    """Start today's and this month's counts from the usage log (best effort)."""
    global _seeded, _month_count, _month_key
    _seeded = True
    try:
        from database import mongodb

        col = mongodb.llm_usage()
        month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        _month_count = col.count_documents({"at": {"$gte": month_start}, "sent": True})
        _month_key = now.strftime("%Y-%m")
        for name in ("groq", "openrouter"):
            st = _state(name)
            st.day_count = col.count_documents({"at": {"$gte": day_start}, "sent": True, "provider": name})
            st.day_key = now.strftime("%Y-%m-%d")
    except Exception as exc:  # noqa: BLE001 - counting is best effort; never block a request on it
        log.info("LLM usage counts not loaded from MongoDB: %s", type(exc).__name__)


def _roll(now: datetime, st: _State) -> None:
    global _month_key, _month_count
    if not _seeded:
        _seed(now)
    day, month = now.strftime("%Y-%m-%d"), now.strftime("%Y-%m")
    if st.day_key not in (None, day):
        st.day_count = 0
    if _month_key not in (None, month):
        _month_count = 0
    st.day_key, _month_key = day, month
    if st.blocked_until is not None and now >= st.blocked_until:
        st.blocked_until, st.blocked_reason = None, None


def _limits(provider: str) -> tuple[int, int]:
    p = settings.provider(provider)
    return p.max_per_minute, p.max_per_day


def acquire(provider: str) -> Optional[Refusal]:
    """Reserve one call to ``provider``. Returns a Refusal (and reserves nothing) when a limit says no."""
    global _month_count
    now = _now()
    per_minute, per_day = _limits(provider)
    with _lock:
        st = _state(provider)
        _roll(now, st)
        if st.blocked_until is not None:
            return Refusal(st.blocked_reason or "quota_exhausted")
        t = time.monotonic()
        while st.minute and t - st.minute[0] > 60:
            st.minute.popleft()
        if per_minute and len(st.minute) >= per_minute:
            return Refusal("minute_limit")
        if per_day and st.day_count >= per_day:
            return Refusal("daily_limit")
        if settings.llm_max_requests_per_month and _month_count >= settings.llm_max_requests_per_month:
            return Refusal("monthly_limit")
        st.minute.append(t)
        st.day_count += 1
        _month_count += 1
    return None


def exhausted(provider: Optional[str] = None) -> Optional[str]:
    """Why no model can be called for now (both providers when none is named), without reserving a call."""
    names = [provider] if provider else [n for n in (settings.llm_provider, settings.llm_secondary_provider) if n]
    reasons = []
    now = _now()
    with _lock:
        for name in names:
            st = _state(name)
            _roll(now, st)
            _, per_day = _limits(name)
            if not settings.provider(name).configured:
                reasons.append("not_configured")
            elif st.blocked_until is not None:
                reasons.append(st.blocked_reason or "quota_exhausted")
            elif per_day and st.day_count >= per_day:
                reasons.append("daily_limit")
            elif settings.llm_max_requests_per_month and _month_count >= settings.llm_max_requests_per_month:
                reasons.append("monthly_limit")
            else:
                return None
    usable = [r for r in reasons if r != "not_configured"]
    return usable[0] if usable else None


def block_until_reset(provider: str, reason: str, reset_at: Optional[datetime] = None) -> None:
    """The provider says its free quota is used up: stop calling it until the quota resets."""
    now = _now()
    until = reset_at if reset_at and reset_at > now else (now + timedelta(days=1)).replace(
        hour=0, minute=0, second=0, microsecond=0)
    with _lock:
        st = _state(provider)
        st.blocked_until, st.blocked_reason = until, reason
    log.warning("LLM calls to %s paused until %s (%s)", provider, until.isoformat(timespec="minutes"), reason)


def record(provider: str, model: str, purpose: str, outcome: str, latency_ms: Optional[int] = None,
           usage: Optional[dict[str, Any]] = None, sent: bool = True) -> None:
    """Log one call's metadata (and keep the latest per provider for the status endpoint)."""
    usage = usage or {}
    entry = {
        "at": _now(), "provider": provider, "model": model, "purpose": purpose, "outcome": outcome, "sent": sent,
        "latency_ms": latency_ms, "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"), "total_tokens": usage.get("total_tokens"),
        "cost": usage.get("cost"),
    }
    st = _state(provider)
    st.last = {k: v for k, v in entry.items() if k != "at"} | {"at": entry["at"].isoformat(timespec="seconds")}
    log.info("llm call provider=%s purpose=%s outcome=%s latency_ms=%s tokens=%s/%s", provider, purpose, outcome,
             latency_ms, entry["prompt_tokens"], entry["completion_tokens"])
    try:
        from database import mongodb

        mongodb.llm_usage().insert_one(entry)
    except Exception as exc:  # noqa: BLE001 - the log is best effort
        log.debug("LLM usage not stored: %s", type(exc).__name__)


def last_call() -> Optional[dict[str, Any]]:
    """The most recent call to any provider."""
    calls = [st.last for st in _states.values() if st.last]
    return max(calls, key=lambda c: c["at"]) if calls else None


def status() -> dict[str, Any]:
    """Counts and limits per provider (no secrets), for the admin page."""
    now = _now()
    out: dict[str, Any] = {"providers": {}, "free_model_only": settings.llm_free_model_only}
    with _lock:
        for role, name in (("primary", settings.llm_provider), ("secondary", settings.llm_secondary_provider)):
            if not name:
                continue
            st = _state(name)
            _roll(now, st)
            p = settings.provider(name)
            out["providers"][name] = {
                "role": role, "model": p.model, "configured": p.configured, "requests_today": st.day_count,
                "limits": {"per_minute": p.max_per_minute, "per_day": p.max_per_day},
                "paused_until": st.blocked_until.isoformat(timespec="minutes") if st.blocked_until else None,
                "paused_reason": st.blocked_reason, "last_call": dict(st.last) or None,
            }
        out["requests_this_month"] = _month_count
        out["monthly_limit"] = settings.llm_max_requests_per_month
        out["requests_today"] = sum(st.day_count for st in _states.values())
    return out


def reset_for_tests() -> None:
    global _month_key, _month_count, _seeded
    with _lock:
        _states.clear()
        _month_key = None
        _month_count = 0
        _seeded = True
