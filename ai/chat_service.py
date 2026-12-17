"""Controlled chat orchestration.

1. Resolve the reply language.
2. Understand the question: the hosted LLM turns it into a plan (intent + self-contained English rewrite, see
   ``ai.understanding``); without the LLM, the multilingual rule-based detector in ``ai.intents`` is used.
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
from typing import Any, Optional

from ai import intents as I
from ai import document_answers, query_engine, responses, understanding
from ai.llm_client import LLMUnavailable, chat_completion
from ai.language import DetectedLanguage, gender_neutral_marathi, resolve_language
from ai.understanding import Plan
from config import settings
from ai.prompts import build_data_context, build_messages
from services import financial_engine
from services.date_query import parse_date_query
from services.formatting import format_inr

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
# "next payment date", "when is my next installment", "pudhcha hapta kadhi", "अगली किस्त कब" — the next payment.
_NEXT_PAYMENT = re.compile(
    r"\b(next|upcoming|pudh(cha|chi|il)|agl[ia])\b[^.?!।]{0,25}\b(payment|installment|instalment|emi|hapta|kist|due|date)"
    r"|(पुढील|पुढचा|पुढची|अगली|अगला)[^.?!।]{0,25}(पेमेंट|हप्ता|किस्त|भुगतान|देय|तारीख|तिथि)",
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
        outstanding = financial_engine.calculate_outstanding_balance()
        if not outstanding.ok:  # no verified balance: the model may not state one
            return False
        allowed_balance = _numbers(str(outstanding.value)) | _numbers(format_inr(outstanding.value))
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
    r"|समजाव|समजून|समझा|अर्थ|मतलब|क्यों|कशासाठी|कशाला|का लागतो|का लागते|का आकार|का लावला|का लावली|का लावतात"
    r"|का घेतला|का घेतली|का घेतात|का भरावा|का भरावी|का द्यावा|का द्यावी|\bka lav(la|li|tat)\b|\bka ghet(la|li|at)\b",
    re.IGNORECASE,
)


def _quota_notice(lang: str) -> list[dict[str, Any]]:
    """When the free AI quota is used up, say so (the record-based answers keep working)."""
    from ai import llm_usage

    if llm_usage.exhausted() is None:
        return []
    text = {
        "en": "The AI assistant has reached its free usage limit for now, so it can't interpret this question. "
              "Questions about your booking, receipts, demand letters and payments are still answered from your "
              "record. Please try this question again later.",
        "mr": "एआय सहाय्यकाची मोफत वापर मर्यादा सध्या संपली आहे, त्यामुळे हा प्रश्न समजून घेता येत नाही. तुमचे बुकिंग, "
              "पावत्या, डिमांड लेटर आणि पेमेंट यांविषयीची उत्तरे तुमच्या रेकॉर्डवरून मिळत राहतील. कृपया हा प्रश्न नंतर पुन्हा विचारा.",
        "hi": "एआई सहायक की मुफ्त उपयोग सीमा अभी पूरी हो गई है, इसलिए यह प्रश्न समझा नहीं जा सकता। आपकी बुकिंग, रसीदें, "
              "डिमांड लेटर और भुगतान से जुड़े उत्तर आपके रिकॉर्ड से मिलते रहेंगे। कृपया यह प्रश्न बाद में फिर पूछें।",
    }[lang if lang in ("mr", "hi") else "en"]
    return [{"type": "notice", "data": {"tone": "info", "text": text}}]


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
        route: dict[str, Any] = {}
        if mode == "explain" and settings.llm_secondary_configured:  # "why / explain": Gemma reasons it through
            route = {"provider": settings.llm_secondary_provider, "reasoning": settings.openrouter_reasoning}
        reply = await chat_completion(build_messages(message, lang, romanized, history, verified, mode=mode),
                                      **route)
    except LLMUnavailable:
        return None
    context = json.dumps(build_data_context(), ensure_ascii=False, default=str)
    if validate_llm_output(reply, context, verified or "", message):
        return gender_neutral_marathi(reply) if lang == "mr" and not romanized else reply
    log.info("LLM reply rejected by guardrail validation")
    return None


# Plan intent (ai.understanding.INTENTS) -> the deterministic section builder that answers it.
PLAN_BUILDERS: dict[str, str] = {
    "booking_amount": I.BOOKING_AMOUNT,
    "booking_breakup": I.BREAKUP,
    "breakup_item": I.BREAKUP,
    "amount_paid": I.RECEIPT_TOTAL,
    "outstanding_balance": I.BALANCE,
    "paid_percentage": I.PAID_PERCENT,
    "demand_total": I.DEMAND_TOTAL,
    "compare_amounts": I.COMPARE,
    "schedule_calculation": I.SCHEDULE_CALC,
    "percentage_calculation": I.PERCENT_CALC,
    "calculation_details": I.CALC_DETAILS,
    "last_payment": I.LAST_PAYMENT,
    "first_payment": I.RECEIPTS,
    "payments_made": I.PAYMENTS_MADE,
    "receipt_query": I.RECEIPTS,
    "receipt_list": I.RECEIPTS,
    "receipt_count": I.RECEIPT_COUNT,
    "receipt_pdf": I.RECEIPT_PDF,
    "demand_pdf": I.DEMAND_PDF,
    "demands": I.DEMANDS,
    "demand_missing": I.DEMAND_MISSING,
    "no_fabrication": I.NO_FABRICATION,
    "payment_schedule": I.SCHEDULE,
    "installment_query": I.SCHEDULE,
    "next_due": I.NEXT_DUE,
    "property": I.PROPERTY,
    "booking_date": I.PROPERTY,
    "unit": I.PROPERTY,
    "building": I.PROPERTY,
    "project": I.PROPERTY,
    "documents": I.DOCUMENTS,
    "maintenance": I.MAINTENANCE,
    "support_tickets": I.TICKETS,
    "greeting": I.GREETING,
    "thanks": I.THANKS,
    "help": I.HELP,
    "sensitive": I.SENSITIVE,
}

# Plan intent -> focused query handlers that narrow the answer using the rewritten question (a month, a receipt
# number, a charge, an installment...). The first one that recognises the question answers it.
PLAN_REFINERS: dict[str, tuple[tuple[str, Any], ...]] = {
    "breakup_item": (("breakup_calculation", query_engine._breakup_aggregate), ("breakup_item", query_engine._breakup_items)),
    "amount_paid": (("receipt_query", query_engine._receipts),),
    "receipt_query": (("receipt_query", query_engine._receipts),),
    "last_payment": (("receipt_query", query_engine._receipts),),
    "first_payment": (("receipt_query", query_engine._receipts),),
    "installment_query": (("schedule_query", query_engine._schedule),),
    "booking_date": (("property_field", query_engine._property_field),),
    "unit": (("property_field", query_engine._property_field),),
    "building": (("property_field", query_engine._property_field),),
}

# Rewrites that make a plan's intent explicit for the focused handlers when the model's wording is loose.
_PLAN_HINTS = {
    "first_payment": "first receipt",
    "booking_date": "booking date",
    "unit": "unit number",
    "building": "building",
}


def _plan_language(detected: DetectedLanguage, plan: Optional[Plan], selected: str, message: str) -> DetectedLanguage:
    """The model's language reading settles cases the deterministic detector cannot (Devanagari with no clear
    Marathi/Hindi marker, Romanized Marathi/Hindi without marker words). An explicit selector choice still wins."""
    if plan is None or plan.language is None or selected in ("mr", "hi", "en"):
        return detected
    latin = not re.search(r"[\u0900-\u097F]", message)
    if detected.ambiguous and plan.language in ("mr", "hi"):
        return DetectedLanguage(plan.language)
    if latin and detected.code == "en" and plan.language in ("mr", "hi"):
        return DetectedLanguage(plan.language, romanized=True)
    return detected


def _refine(plan: Plan, message: str, lang: str) -> Optional[tuple[str, query_engine.Answer]]:
    refiners = PLAN_REFINERS.get(plan.intent, ())
    candidates = [q for q in (plan.query, message) if q]
    hint = _PLAN_HINTS.get(plan.intent)
    if hint:
        candidates.append(f"{plan.query} {hint}".strip())
    for name, handler in refiners:
        for q in candidates:
            result = handler(query_engine._norm(q), lang)
            if result:
                return name, result
    return None


def _message_answer(intent: str, message: str, lang: str, context: Optional[dict[str, Any]], rewrite: str = ""):
    """Calculations that read the question itself (a period, a rate, two amounts) or the conversation (details)."""
    from ai import calc_answers

    text = message if (parse_date_query(message) or not rewrite or calc_answers._RATE.search(message)) else rewrite
    if intent == I.CALC_DETAILS:
        return calc_answers.details_answer((context or {}).get("last_calc"), lang)
    if intent == I.COMPARE:
        return calc_answers.compare_answer(f"{message} {rewrite}" if rewrite else message, lang)
    if intent == I.PERCENT_CALC:
        return calc_answers.percentage_answer(text, lang)
    if intent == I.DEMAND_TOTAL:
        return calc_answers.demand_total_answer(text, lang)
    if intent == I.SCHEDULE_CALC:
        from services import financial_engine

        return calc_answers.render(financial_engine.calculate_payment_schedule(parse_date_query(text)), lang)
    if intent == I.PAID_PERCENT:
        from services import financial_engine

        return calc_answers.render(financial_engine.calculate_paid_percentage(), lang)
    return None


MESSAGE_INTENTS = (I.CALC_DETAILS, I.COMPARE, I.PERCENT_CALC, I.DEMAND_TOTAL, I.PAID_PERCENT, I.SCHEDULE_CALC)


async def _answer_from_plan(
    plan: Plan, message: str, lang: str, romanized: bool, history: list[dict[str, str]],
    context: Optional[dict[str, Any]] = None,
) -> Optional[ChatResult]:
    """Answer a question the model understood. Returns None for plans the rule-based flow should handle."""
    if plan.intent == "sensitive":
        answer, blocks = responses.BUILDERS[I.SENSITIVE](lang)
        return ChatResult(answer, SOURCE_VERIFIED, lang, romanized, I.SENSITIVE, blocks)

    if plan.intent == "demands" and (parse_date_query(message) or parse_date_query(plan.query)):
        plan = Plan("demand_pdf", plan.query, plan.refers_to_previous, plan.language)  # one dated letter, not the list
    if plan.intent in ("receipt_pdf", "demand_pdf"):
        intent = PLAN_BUILDERS[plan.intent]
        # The original message keeps receipt numbers / "latest" exactly as typed; the rewrite adds resolved ones.
        answer, blocks = document_answers.BUILDERS[intent](message, lang, plan.query)
        return ChatResult(answer, SOURCE_VERIFIED, lang, romanized, intent, blocks)

    if plan.intent == "explain":
        facts_answer = None
        facts_intent = I.detect_intent(plan.query or message)
        specific = query_engine.answer_specific(plan.query or message, lang)
        if specific:
            facts_intent, (facts_answer, facts_blocks) = specific
        elif facts_intent in responses.BUILDERS and facts_intent not in (I.HELP, I.GREETING, I.THANKS, I.SENSITIVE):
            facts_answer, facts_blocks = responses.BUILDERS[facts_intent](lang)
        else:
            facts_blocks = []
        reply = await _llm(message, lang, romanized, history, verified=facts_answer if facts_blocks else None, mode="explain")
        if reply:
            return ChatResult(reply, SOURCE_AI, lang, romanized, facts_intent, facts_blocks)
        if facts_answer is not None:
            return ChatResult(facts_answer, SOURCE_VERIFIED, lang, romanized, facts_intent, facts_blocks)
        return None

    if plan.intent in ("out_of_scope", "unclear"):
        reply = await _llm(message, lang, romanized, history, verified=None)
        if reply:
            return ChatResult(reply, SOURCE_AI, lang, romanized, I.UNKNOWN, [])
        answer, blocks = responses.unsupported_answer(lang)
        return ChatResult(answer, SOURCE_FALLBACK, lang, romanized, I.UNKNOWN, blocks + _quota_notice(lang))

    intent = PLAN_BUILDERS.get(plan.intent)
    if intent is None:
        return None
    if plan.intent in ("installment_query", "payment_schedule", "schedule_calculation") and _NEXT_PAYMENT.search(message):
        intent = I.NEXT_DUE  # "my next payment date" is the first unpaid installment, not the whole schedule
        answer, blocks = responses.BUILDERS[intent](lang)
        return ChatResult(answer, SOURCE_VERIFIED, lang, romanized, intent, blocks)
    if intent in MESSAGE_INTENTS:
        answered = _message_answer(intent, message, lang, context, plan.query)
        if answered is not None:
            return ChatResult(answered[0], SOURCE_VERIFIED, lang, romanized, intent, answered[1])
    refined = _refine(plan, message, lang)
    if refined:
        intent, (answer, blocks) = refined
    elif plan.intent == "first_payment" and (first := query_engine._receipts("first receipt", lang)):
        intent, (answer, blocks) = "receipt_query", first
    else:
        answer, blocks = responses.BUILDERS[intent](lang)
    return ChatResult(answer, SOURCE_VERIFIED, lang, romanized, intent, blocks)


async def _finish(result: ChatResult, message: str, history: list[dict[str, str]]) -> ChatResult:
    """Verified answers to Romanized questions are reworded into the customer's script (numbers unchanged)."""
    if result.source == SOURCE_VERIFIED and result.romanized and result.intent != I.SENSITIVE:
        rephrased = await _llm(message, result.language, True, history, verified=result.answer, mode="rephrase")
        if rephrased:
            result.answer = rephrased
    return result


async def handle_chat(
    message: str,
    selected_language: str = "auto",
    previous_language: str | None = None,
    history: list[dict[str, str]] | None = None,
    plan: Optional[Plan] = None,
    understand: bool = True,
    context: Optional[dict[str, Any]] = None,
    finish: bool = True,
    intent_hint: Optional[str] = None,
) -> ChatResult:
    """Answer one message. ``plan`` is the model's reading of it when the caller already has one; otherwise it
    is obtained here (``understand=False`` skips the model and uses only the rule-based detector)."""
    history = history or []
    detected = resolve_language(message, selected_language, previous_language)
    if plan is None and understand:
        plan = await understanding.understand(message, history, context, chat_completion)
    detected = _plan_language(detected, plan, selected_language, message)
    lang, romanized = detected.code or "en", detected.romanized

    if plan is not None:
        result = await _answer_from_plan(plan, message, lang, romanized, history, context)
        if result is not None:
            return (await _finish(result, message, history)) if finish else result

    intent = intent_hint or I.detect_intent(message)  # a part of a longer message: its intent was found in context
    if intent == I.DEMANDS and parse_date_query(message):
        intent = I.DEMAND_PDF  # "demand letter of January 2023": that letter, not every demand

    # PDF requests are answered from the record with download buttons; no LLM involved.
    if intent in document_answers.BUILDERS:
        answer, blocks = document_answers.BUILDERS[intent](message, lang)
        return ChatResult(answer, SOURCE_VERIFIED, lang, romanized, intent, blocks)

    answer: str | None = None
    blocks: list[dict[str, Any]] = []
    if intent in MESSAGE_INTENTS:
        answered = _message_answer(intent, message, lang, context)
        if answered is not None:
            verified = ChatResult(answered[0], SOURCE_VERIFIED, lang, romanized, intent, answered[1])
            return (await _finish(verified, message, history)) if finish else verified
    if intent != I.SENSITIVE:
        # One-figure answers are not narrowed further; the others may be (a month, a charge, an installment...).
        specific = query_engine.answer_specific(message, lang) if intent not in (I.BALANCE, I.BOOKING_AMOUNT) else None
        if specific and intent in (I.PAYMENTS_MADE, I.RECEIPT_TOTAL) and specific[0] != "receipt_query":
            specific = None  # e.g. the schedule's installment count is not "installments paid"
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
        verified = ChatResult(answer, SOURCE_VERIFIED, lang, romanized, intent, blocks)
        return (await _finish(verified, message, history)) if finish else verified

    reply = await _llm(message, lang, romanized, history, verified=None)
    if reply:
        return ChatResult(reply, SOURCE_AI, lang, romanized, intent, [])

    answer, blocks = responses.unsupported_answer(lang)
    return ChatResult(answer, SOURCE_FALLBACK, lang, romanized, intent, blocks + _quota_notice(lang))
