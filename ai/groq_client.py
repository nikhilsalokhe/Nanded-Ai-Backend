"""Minimal Groq client using its OpenAI-compatible Chat Completions endpoint.

The API key stays on the server. Provider error details are logged without
message content and are never returned to the customer.
"""
from __future__ import annotations

import asyncio
import logging

import httpx

from config import settings

log = logging.getLogger("nanded.groq")


class LLMUnavailable(Exception):
    """Raised when the hosted model is not configured or the call fails."""


async def chat_completion(messages: list[dict[str, str]], max_tokens: int = 700) -> str:
    if not settings.llm_configured:
        raise LLMUnavailable("not configured")

    payload: dict = {
        "model": settings.groq_model,
        "messages": messages,
        "temperature": 0.2,
        "max_completion_tokens": max_tokens,
    }
    if "gpt-oss" in settings.groq_model:
        payload["reasoning_effort"] = "low"

    response = None
    for attempt in range(2):
        try:
            async with httpx.AsyncClient(timeout=settings.groq_timeout_seconds) as client:
                response = await client.post(
                    f"{settings.groq_base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {settings.groq_api_key}"},
                    json=payload,
                )
        except httpx.HTTPError as exc:
            log.warning("Groq request failed: %s", type(exc).__name__)
            raise LLMUnavailable("request failed") from exc
        if response.status_code != 429 or attempt == 1:
            break
        # Free-tier rate limit: wait briefly once if the provider says it is short.
        try:
            wait = float(response.headers.get("retry-after", "2"))
        except ValueError:
            wait = 2.0
        if wait > 6:
            break
        log.info("Groq rate limited; retrying in %.1fs", wait)
        await asyncio.sleep(wait)

    if response.status_code != 200:
        log.warning("Groq returned HTTP %s for model %s", response.status_code, settings.groq_model)
        raise LLMUnavailable(f"http {response.status_code}")

    try:
        content = response.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError, ValueError, TypeError) as exc:
        raise LLMUnavailable("bad response") from exc
    if not content or not content.strip():
        raise LLMUnavailable("empty response")
    return content.strip()
