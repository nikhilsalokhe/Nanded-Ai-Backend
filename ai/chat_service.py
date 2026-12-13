"""Controlled chat orchestration.

1. Resolve the reply language.
2. Detect the intent.
3. Supported record questions -> deterministic backend answer (+ structured blocks).
   For Romanized Marathi/Hindi the hosted LLM may rephrase that verified answer.
4. Other questions -> the hosted LLM, given only the sanitized record.
5. Every LLM reply is validated (numbers must come from the record, no PII,
   no balance claims). Anything that fails falls back to a safe deterministic reply.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

from ai import intents as I
from ai import document_answers, query_engine, responses
from ai.groq_client import LLMUnavailable, chat_completion
from ai.language import resolve_language
from ai.prompts import build_data_context, build_messages
from services.calculations import indicative_outstanding

log = logging.getLogger("nanded.chat")

SOURCE_VERIFIED = "verified-demo-data"
SOURCE_AI = "ai-assisted-demo-data"
SOURCE_FALLBACK = "assistant-guidance"

_DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)")
_BALANCE_CLAIM = re.compile(
    r"(balance|you owe|outstanding|remaining amount|बकाया|थकबाकी|शिल्लक|शेष|baki|bakaya|shillak)[^.।\n]{0,40}₹",
    re.IGNORECASE,
)
_BALANCE_CLAIM_AMOUNT = re.compile(
    r"(?:balance|you owe|outstanding|remaining amount|बकाया|थकबाकी|शिल्लक|शेष|baki|bakaya|shillak)[^.।\n]{0,40}?₹\s?([\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)
_OVERDUE_CLAIM = re.compile(r"\b(is|are) overdue\b|थकीत आहे|अतिदेय है", re.IGNORECASE)


@dataclass
class ChatResult:
    answer: str
    source: str
    language: str
    romanized: bool
    intent: str
    blocks: list[dict[str, Any]] = field(default_factory=list)


def _numbers(text: str) -> set[str]:
    found = set()
    for token in _NUMBER.findall(text.translate(_DEVA_DIGITS)):
        token = token.replace(",", "").rstrip(".")
        if "." in token:
            token = token.rstrip("0").rstrip(".")
        found.add(token)
    return found


def validate_llm_output(text: str, *trusted_sources: str) -> bool:
    """Reject replies that contain numbers not present in trusted sources, PII, or balance/overdue claims."""
    if _EMAIL.search(text) or _PHONE.search(text.translate(_DEVA_DIGITS)):
        return False
    if _OVERDUE_CLAIM.search(text):
        return False
    if _BALANCE_CLAIM.search(text):
        allowed_balance = _numbers(indicative_outstanding()["display"]["difference"])
        claimed = set()
        for m in _BALANCE_CLAIM_AMOUNT.finditer(text):
            claimed |= _numbers(m.group(1))
        if not claimed or not claimed <= allowed_balance:
            return False
    allowed: set[str] = set()
    for src in trusted_sources:
        allowed |= _numbers(src)
    for number in _numbers(text):
        if number in allowed:
            continue
        if number.isdigit() and int(number) <= 10:  # list numbering / small counts
            continue
        return False
    return True


_EXPLAIN = re.compile(
    r"\bexplain\b|\bmeaning\b|\bwhat does\b.*\bmean\b|\bwhat is meant\b|\bwhy\b|\bdifference between\b"
    r"|\bhow (is|are|was|were)\b.*\b(calculated|computed|charged|decided|levied)\b"
    r"|\bis (gst|tax)\b.*\b(charged|applicable|levied|included|payable)\b|\b(charged|levied)\b.*\b(gst|tax)\b"
    r"|\bwhat (is|are) (a |an )?(tds|gst|stamp[\s-]?duty|otm|one[\s-]?time maintenance|agreement value|infrastructure cost|club membership|business support services?)\b"
    r"|\bsamjha|\bsamjav|\bmatlab\b|\barth\b|\bkyu(n|on)?\b|\bkashasathi\b"
    r"|समजाव|समजून|समझा|अर्थ|मतलब|क्यों|कशासाठी|का लागतो|का आकार",
    re.IGNORECASE,
)


def is_explanatory(message: str) -> bool:
    return bool(_EXPLAIN.search(message))


async def _llm(
    message: str,
    lang: str,
    romanized: bool,
    history: list[dict[str, str]],
    verified: str | None,
    mode: str = "answer",
) -> str | None:
    try:
        reply = await chat_completion(build_messages(message, lang, romanized, history, verified, mode=mode))
    except LLMUnavailable:
        return None
    context = json.dumps(build_data_context(), ensure_ascii=False, default=str)
    if validate_llm_output(reply, context, verified or "", message):
        return reply
    log.info("LLM reply rejected by guardrail validation")
    return None


async def handle_chat(
    message: str,
    selected_language: str = "auto",
    previous_language: str | None = None,
    history: list[dict[str, str]] | None = None,
) -> ChatResult:
    history = history or []
    detected = resolve_language(message, selected_language, previous_language)
    lang, romanized = detected.code or "en", detected.romanized
    intent = I.detect_intent(message)

    # PDF requests are answered from the record with download buttons; no LLM involved.
    if intent in document_answers.BUILDERS:
        answer, blocks = document_answers.BUILDERS[intent](message, lang)
        return ChatResult(answer, SOURCE_VERIFIED, lang, romanized, intent, blocks)

    answer: str | None = None
    blocks: list[dict[str, Any]] = []
    if intent != I.SENSITIVE:
        specific = query_engine.answer_specific(message, lang) if intent != I.BALANCE else None
        if specific:
            intent, (answer, blocks) = specific
        elif intent in responses.BUILDERS:
            answer, blocks = responses.BUILDERS[intent](lang)
    else:
        answer, blocks = responses.BUILDERS[intent](lang)
        return ChatResult(answer, SOURCE_VERIFIED, lang, romanized, intent, blocks)

    # "Explain / why / what does X mean" → the model explains, grounded in the verified facts (if any).
    if is_explanatory(message):
        facts = answer if blocks else None  # a lookup that matched nothing is not a useful fact
        reply = await _llm(message, lang, romanized, history, verified=facts, mode="explain")
        if reply:
            return ChatResult(reply, SOURCE_AI, lang, romanized, intent, blocks)

    if answer is not None:
        if romanized:
            rephrased = await _llm(message, lang, romanized, history, verified=answer, mode="rephrase")
            if rephrased:
                answer = rephrased
        return ChatResult(answer, SOURCE_VERIFIED, lang, romanized, intent, blocks)

    reply = await _llm(message, lang, romanized, history, verified=None)
    if reply:
        return ChatResult(reply, SOURCE_AI, lang, romanized, intent, [])

    answer, blocks = responses.unsupported_answer(lang)
    return ChatResult(answer, SOURCE_FALLBACK, lang, romanized, intent, blocks)
