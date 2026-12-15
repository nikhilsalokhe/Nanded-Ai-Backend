"""Check that both hosted models really answer, and that each can make tool calls.

    python scripts/check_llm.py

Prints, per provider (primary Groq, secondary Gemma via OpenRouter): the model, whether only a free model can be
called, the reply, latency and the tools the model chose for a sample two-part question. Never prints an API key.
Uses two model calls per provider.
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai import llm_client, tools  # noqa: E402
from config import settings  # noqa: E402

SAMPLE = "LATEST CUSTOMER MESSAGE:\nmazi booking amount kiti aahe ani shevatcha payment kadhi zala?"


async def check(role: str, name: str) -> bool:
    p = settings.provider(name)
    print(f"\n[{role}] {p.name}: {p.model}  ({p.base_url})")
    print(f"  free model only: {p.free_model_only}   key present: {bool(p.api_key) and not p.api_key.startswith('your_')}")
    if not p.configured:
        print("  NOT CONFIGURED")
        return False
    try:
        info = await llm_client.check_connection(p.name)
        print(f"  reply: {info['reply']!r} in {info['latency_ms']} ms")
        reasoning = settings.openrouter_reasoning if role == "secondary" else None
        calls = await llm_client.chat_completion(
            [{"role": "system", "content": tools.SYSTEM}, {"role": "user", "content": SAMPLE}],
            max_tokens=600, tools=tools.definitions(), tool_choice="auto", provider=p.name, fallback=False,
            reasoning=reasoning)
        if isinstance(calls, list):
            for c in calls:
                v = tools.validate(c)
                print(f"  tool call: {c['name']} -> {'intent ' + v.intent if v else 'REJECTED'}"
                      f" | {c['arguments'].get('question', '')!r}")
        else:
            print(f"  no tool call; text reply: {str(calls)[:120]!r}")
    except llm_client.LLMUnavailable as exc:
        print(f"  FAILED: {exc.reason} (details in the backend log)")
        return False
    return True


async def main() -> int:
    ok = await check("primary", settings.llm_provider)
    if settings.llm_secondary_provider:
        ok = await check("secondary", settings.llm_secondary_provider) and ok
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
