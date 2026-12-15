"""Hosted LLM client: Groq (openai/gpt-oss-120b, primary) and OpenRouter (Gemma 4 26B A4B, free, secondary: tricky
questions and backup), both through the OpenAI-compatible Chat Completions API.

- The API key stays on the server: it is read from the environment, sent only in the Authorization header, and
  never logged or returned.
- No paid usage: on OpenRouter only a model id ending in ":free" is called, no fallback model list ("models") is
  sent, so OpenRouter can never route the request to a paid model.
- Every call passes the usage guard (``ai.llm_usage``) first and is logged with metadata only.
- Provider errors (invalid key, rate limit, free quota used up, model unavailable, timeout, network failure, invalid
  response) are logged in detail and raised as ``LLMUnavailable(reason)``. Customers never see them: the caller
  falls back to the deterministic answers built from the customer's record.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Union

import httpx

from ai import llm_usage
from config import Provider, settings

log = logging.getLogger("nanded.llm")

# Reasons a call did not produce an answer (LLMUnavailable.reason).
NOT_CONFIGURED = "not_configured"
PAID_MODEL_BLOCKED = "paid_model_blocked"
INVALID_KEY = "invalid_key"
RATE_LIMITED = "rate_limited"
QUOTA_EXHAUSTED = "quota_exhausted"
LOCAL_LIMIT = "local_limit"
MODEL_UNAVAILABLE = "model_unavailable"
TIMEOUT = "timeout"
NETWORK = "network"
BAD_RESPONSE = "bad_response"


class LLMUnavailable(Exception):
    """The hosted model is not configured, not allowed, or the call failed. ``reason`` is one of the codes above."""

    def __init__(self, reason: str = "unavailable"):
        super().__init__(reason)
        self.reason = reason


ToolCall = dict[str, Any]  # {"name": str, "arguments": dict}


def _payload(provider: Provider, messages: list[dict[str, Any]], max_tokens: int, json_mode: bool,
             temperature: float, tools: Optional[list[dict[str, Any]]], tool_choice: Any,
             reasoning: Optional[str]) -> dict[str, Any]:
    payload: dict[str, Any] = {"model": provider.model, "messages": messages, "temperature": temperature}
    effort = reasoning if reasoning in ("low", "medium", "high") else None
    if provider.name == "openrouter":
        # Thinking tokens count against max_tokens: leave room for them.
        payload["max_tokens"] = max_tokens + (2500 if effort else 0)
        payload["reasoning"] = {"effort": effort, "exclude": True} if effort else {"enabled": False}
    else:
        payload["max_completion_tokens"] = max_tokens + (1500 if effort in ("medium", "high") else 0)
        if "gpt-oss" in provider.model:
            payload["reasoning_effort"] = effort or "low"
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice or "auto"
        payload["temperature"] = 0
    elif json_mode:
        payload["response_format"] = {"type": "json_object"}
        payload["temperature"] = 0
    return payload


def _error_text(response: httpx.Response) -> str:
    try:
        err = response.json().get("error") or {}
        return f"{err.get('code', '')} {err.get('message', '')}"[:300]
    except (ValueError, AttributeError):
        return ""


_TRY_AGAIN = re.compile(r"try again in (?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?", re.I)


def _reset_time(response: httpx.Response) -> Optional[datetime]:
    """When the quota frees up: OpenRouter's X-RateLimit-Reset (ms), or Groq's "try again in 14m24s"."""
    raw = response.headers.get("x-ratelimit-reset")
    try:
        if raw:
            return datetime.fromtimestamp(int(raw) / 1000, tz=timezone.utc)
    except (TypeError, ValueError, OSError):
        pass
    m = _TRY_AGAIN.search(_error_text(response))
    if m and any(m.groups()):
        h, mi, sec = (float(x) if x else 0.0 for x in m.groups())
        return datetime.now(timezone.utc) + timedelta(hours=h, minutes=mi, seconds=sec + 1)
    return None


def _classify(response: httpx.Response) -> str:
    code, text = response.status_code, _error_text(response).lower()
    if code == 401 or code == 403 and "key" in text:
        return INVALID_KEY
    if code == 402:
        return QUOTA_EXHAUSTED  # would need credits: never bought automatically
    if code == 429:
        if "per-day" in text or "per day" in text or "daily" in text or "quota" in text:
            return QUOTA_EXHAUSTED
        return RATE_LIMITED
    if code in (404, 502, 503, 529) or "no endpoints" in text:
        return MODEL_UNAVAILABLE
    if code == 408:
        return TIMEOUT
    return BAD_RESPONSE


async def _post(provider: Provider, payload: dict[str, Any], purpose: str, retry: bool = True) -> dict[str, Any]:
    """One guarded request to one provider, with one short retry on a per-minute rate limit (when ``retry``: not
    when a backup provider is next, which is faster than waiting)."""
    if not provider.free_model_only:
        log.error("LLM call refused: %s model %r is not a free (:free) model", provider.name, provider.model)
        llm_usage.record(provider.name, provider.model, purpose, PAID_MODEL_BLOCKED, sent=False)
        raise LLMUnavailable(PAID_MODEL_BLOCKED)
    if not provider.configured:
        raise LLMUnavailable(NOT_CONFIGURED)
    headers = {"Authorization": f"Bearer {provider.api_key}"}
    if provider.name == "openrouter":
        headers["X-Title"] = settings.app_name

    def note(outcome: str, latency: Optional[int] = None, usage: Optional[dict[str, Any]] = None,
             sent: bool = True) -> None:
        llm_usage.record(provider.name, provider.model, purpose, outcome, latency, usage, sent)

    for attempt in range(2):
        refusal = llm_usage.acquire(provider.name)
        if refusal is not None:
            note(f"{LOCAL_LIMIT}:{refusal.reason}", sent=False)
            raise LLMUnavailable(QUOTA_EXHAUSTED if refusal.reason == "quota_exhausted" else LOCAL_LIMIT)
        started = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=settings.llm_timeout_seconds) as client:
                response = await client.post(f"{provider.base_url}/chat/completions", headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            note(TIMEOUT, int((time.monotonic() - started) * 1000))
            raise LLMUnavailable(TIMEOUT) from exc
        except httpx.HTTPError as exc:
            log.warning("LLM request to %s failed: %s", provider.name, type(exc).__name__)
            note(NETWORK, int((time.monotonic() - started) * 1000))
            raise LLMUnavailable(NETWORK) from exc
        latency = int((time.monotonic() - started) * 1000)

        body: Any = None
        try:
            body = response.json()
        except ValueError:
            pass
        # OpenRouter can report a provider error inside a 200 response.
        if response.status_code == 200 and isinstance(body, dict) and body.get("error") and not body.get("choices"):
            log.warning("LLM %s error in response: %s", provider.name, str(body.get("error"))[:300])
            note(MODEL_UNAVAILABLE, latency)
            raise LLMUnavailable(MODEL_UNAVAILABLE)
        if response.status_code == 200:
            try:
                message = body["choices"][0]["message"]
            except (KeyError, IndexError, TypeError) as exc:
                note(BAD_RESPONSE, latency, body.get("usage") if isinstance(body, dict) else None)
                raise LLMUnavailable(BAD_RESPONSE) from exc
            note("ok", latency, body.get("usage"))
            return message

        reason = _classify(response)
        log.warning("LLM %s HTTP %s (%s) for model %s: %s", provider.name, response.status_code, reason,
                    provider.model, _error_text(response))
        note(reason, latency)
        if reason == QUOTA_EXHAUSTED:
            llm_usage.block_until_reset(provider.name, reason, _reset_time(response))
        upstream_busy = "rate-limited upstream" in response.text or "upstream_provider" in response.text
        if reason == RATE_LIMITED and attempt == 0 and (retry or upstream_busy):
            # A free model's shared upstream pool is briefly busy: worth one short retry before the backup.
            try:
                wait = float(response.headers.get("retry-after", "3" if upstream_busy else "2"))
            except ValueError:
                wait = 2.0
            if wait <= 6:
                await asyncio.sleep(wait)
                continue
        raise LLMUnavailable(reason)
    raise LLMUnavailable(RATE_LIMITED)


def _tool_calls(message: dict[str, Any]) -> list[ToolCall]:
    """The tool calls in a reply, arguments parsed. A call with unreadable arguments is dropped, never guessed."""
    calls: list[ToolCall] = []
    for raw in message.get("tool_calls") or []:
        fn = (raw or {}).get("function") or {}
        name = str(fn.get("name") or "").strip()
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except ValueError:
                log.info("Tool call %s dropped: arguments are not JSON", name)
                continue
        if name and isinstance(args, dict):
            calls.append({"name": name, "arguments": args})
    return calls


def _order(provider: Optional[str], fallback: bool) -> list[Provider]:
    """The provider to use first, then (as a backup) the other configured one."""
    first = provider or settings.llm_provider
    names = [first]
    if fallback:
        other = settings.llm_secondary_provider if first == settings.llm_provider else settings.llm_provider
        if other and other != first:
            names.append(other)
    return [settings.provider(n) for n in names]


async def chat_completion(messages: list[dict[str, Any]], max_tokens: int = 700, json_mode: bool = False,
                          temperature: float = 0.2, tools: Optional[list[dict[str, Any]]] = None,
                          tool_choice: Any = None, provider: Optional[str] = None, reasoning: Optional[str] = None,
                          fallback: bool = True) -> Union[str, list[ToolCall]]:
    """The reply text, or with ``tools`` the list of tool calls (the text when the model called no tool).

    ``provider`` picks the model to ask first (default: the primary, LLM_PROVIDER); when it fails and ``fallback``
    is on, the other configured provider is asked once. ``reasoning`` (low / medium / high) lets the model think
    first: used for tricky questions."""
    purpose = "plan_tools" if tools else ("json" if json_mode else "answer")
    error: Optional[LLMUnavailable] = None
    order = _order(provider, fallback)
    for i, p in enumerate(order):
        if not p.configured and p.free_model_only:
            error = error or LLMUnavailable(NOT_CONFIGURED)
            continue
        try:
            message = await _post(p, _payload(p, messages, max_tokens, json_mode, temperature, tools, tool_choice,
                                              reasoning), purpose,
                                  retry=not any(q.configured for q in order[i + 1:]))
        except LLMUnavailable as exc:
            if error is not None:
                log.info("Backup model %s also unavailable: %s", p.name, exc.reason)
            error = exc
            continue
        if tools:
            calls = _tool_calls(message)
            if calls:
                return calls
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
        error = LLMUnavailable(BAD_RESPONSE)
    raise error or LLMUnavailable(NOT_CONFIGURED)


async def check_connection(provider: Optional[str] = None) -> dict[str, Any]:
    """A one-call check that a provider's model answers (used by scripts/check_llm.py, not by customers)."""
    started = time.monotonic()
    p = settings.provider(provider)
    reply = await chat_completion([{"role": "user", "content": "Reply with the single word: ready"}], max_tokens=40,
                                  temperature=0, provider=p.name, fallback=False)
    return {"provider": p.name, "model": p.model, "reply": str(reply)[:40],
            "latency_ms": int((time.monotonic() - started) * 1000)}
