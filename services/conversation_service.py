"""Conversation storage (collection NC_AI_Conversations) and the chat turn with context memory.

One document per conversation, always tagged with the owner's sale_id; every read and write filters on
it, so a conversation can only be seen or changed by the customer who started it. The original customer
collection is never written.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Optional

from ai import chat_service, context_resolver, multi, understanding
from ai import intents as I
from ai.chat_service import PLAN_BUILDERS, SOURCE_AI, SOURCE_FALLBACK, SOURCE_VERIFIED, ChatResult, handle_chat
from ai.language import resolve_language
from ai.understanding import Plan
from config import settings
from database import mongodb
from services import learning, localize

RECENT_TURNS = 8  # messages sent to the LLM as-is; older ones are summarised
MAX_MESSAGES = 400
TITLE_LENGTH = 60


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: Any) -> Optional[str]:
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.isoformat()
    return value


def _new_id() -> str:
    return uuid.uuid4().hex


# --- serialisation -------------------------------------------------------------------


def public_message(m: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": m["id"],
        "role": m["role"],
        "content": m["content"],
        "created_at": _iso(m.get("created_at")),
        "edited_at": _iso(m.get("edited_at")),
        "language": m.get("language"),
        "romanized": m.get("romanized", False),
        "source": m.get("source"),
        "intent": m.get("intent"),
        "blocks": m.get("blocks", []),
        "feedback": m.get("feedback"),
    }


def public_summary(c: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": c["_id"],
        "title": c.get("title") or "New conversation",
        "created_at": _iso(c.get("created_at")),
        "updated_at": _iso(c.get("updated_at")),
        "message_count": c.get("message_count", len(c.get("messages", []))),
    }


def public_conversation(c: dict[str, Any]) -> dict[str, Any]:
    return {**public_summary(c), "messages": [public_message(m) for m in c.get("messages", [])],
            "active_context": c.get("active_context")}


# --- CRUD (always scoped to the owner) ----------------------------------------------------


def list_conversations(sale_id: int, limit: int = 50) -> list[dict[str, Any]]:
    cursor = mongodb.conversations().find({"sale_id": sale_id}, {"messages": 0}).sort("updated_at", -1).limit(limit)
    return [public_summary(c) for c in cursor]


def create(sale_id: int) -> dict[str, Any]:
    now = _now()
    doc = {"_id": _new_id(), "sale_id": sale_id, "title": None, "created_at": now, "updated_at": now,
           "messages": [], "message_count": 0, "active_context": None}
    mongodb.conversations().insert_one(doc)
    return doc


def get(sale_id: int, conversation_id: str) -> Optional[dict[str, Any]]:
    return mongodb.conversations().find_one({"_id": conversation_id, "sale_id": sale_id})


def delete(sale_id: int, conversation_id: str) -> bool:
    return mongodb.conversations().delete_one({"_id": conversation_id, "sale_id": sale_id}).deleted_count == 1


def _save(conv: dict[str, Any]) -> None:
    conv["updated_at"] = _now()
    if len(conv["messages"]) > MAX_MESSAGES:
        conv["messages"] = conv["messages"][-MAX_MESSAGES:]
    mongodb.conversations().update_one(
        {"_id": conv["_id"], "sale_id": conv["sale_id"]},
        {"$set": {"messages": conv["messages"], "active_context": conv.get("active_context"),
                  "title": conv.get("title"), "updated_at": conv["updated_at"],
                  "message_count": len(conv["messages"])}},
    )


# --- the chat turn -------------------------------------------------------------------


def _history(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Recent turns verbatim; earlier customer questions condensed into one summary line."""
    recent = messages[-RECENT_TURNS:]
    older = [m for m in messages[:-RECENT_TURNS] if m["role"] == "user"]
    history: list[dict[str, str]] = []
    if older:
        topics = "; ".join(m["content"][:80] for m in older[-12:])
        history.append({"role": "assistant", "content": f"(Earlier in this conversation the customer asked: {topics})"})
    history += [{"role": m["role"], "content": m["content"][:1500]} for m in recent]
    return history


def _context_before(messages: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    for m in reversed(messages):
        if m["role"] == "assistant":
            return m.get("context")
    return None


@dataclass
class Trace:
    """How a question was understood, for the question log (no customer data)."""
    plan_intent: Optional[str] = None
    rule_intent: Optional[str] = None
    learned_intent: Optional[str] = None
    english: Optional[str] = None
    parts: int = 1
    tricky: bool = False  # sent to the secondary model (Gemma) with reasoning


def _apply_learning(message: str, plan: Optional[Plan], trace: Trace) -> Optional[Plan]:
    """Admin-approved mappings: the same question pattern, the same English meaning, or (model down, no rule
    match) a very close approved example. Follow-ups that point back are left to the conversation context."""
    if plan is not None and plan.refers_to_previous:
        return plan
    learned = learning.exact(message) or (learning.same_english(plan.query) if plan is not None else None)
    if learned is None and plan is None and trace.rule_intent == I.UNKNOWN:
        near = learning.similar(message, k=1, minimum=learning.NEAR_MATCH)
        learned = near[0] if near else None
    if learned is None or learned.intent not in understanding.INTENTS:
        return plan
    trace.learned_intent = learned.intent
    if plan is None:
        return Plan(learned.intent, message, False, None)
    return replace(plan, intent=learned.intent)


MULTIPLE = "multiple"
# One question = (the customer's words for it, the model's reading or None, the intent its label comes from,
# whether it acts on what the previous question showed: "Show my latest receipt. Can I download it?")
Question = tuple[str, Optional[Plan], str, bool]
_NO_CONTEXT = (I.NO_FABRICATION,)
_ONE_QUESTION = (I.COMPARE, I.PERCENT_CALC, I.CALC_DETAILS)  # name several amounts, but ask one thing


# Intents the rules recognise reliably from a short, single question (the rule set is tested in three languages).
_SIMPLE = {I.BOOKING_AMOUNT, I.BALANCE, I.RECEIPT_TOTAL, I.PAID_PERCENT, I.LAST_PAYMENT, I.RECEIPT_LATEST,
           I.PROPERTY, I.SCHEDULE, I.BREAKUP, I.RECEIPTS, I.DEMANDS, I.GREETING, I.THANKS, I.HELP}


def _needs_model(message: str, rule_intent: str) -> bool:
    """Whether the model is asked to read this message (LLM_PLANNER_MODE). Saves free-quota calls on simple ones."""
    if settings.llm_planner_mode == "always":
        return True
    text = " ".join(message.split())
    if rule_intent not in _SIMPLE or len(text) > 90 or multi.is_tricky(text):
        return True
    if context_resolver.PRONOUN.search(text) or context_resolver.ELLIPTIC_START.search(text):
        return True  # a follow-up: the model resolves what it refers to
    return len(multi.split_questions(text)) > 1


def _questions(message: str, plan: Optional[Plan], trace: Trace) -> list[Question]:
    """Every question in the message. One item means an ordinary single question."""
    if (trace.learned_intent or trace.rule_intent in _NO_CONTEXT + _ONE_QUESTION
            or (plan is not None and plan.intent in _NO_CONTEXT + ("compare_amounts", "percentage_calculation"))):
        return []  # an approved mapping for this exact wording, or an instruction about answering: one message
    segments = multi.split_questions(message)
    if plan is not None and plan.tasks:
        # The model's tasks, each matched to the customer's own words for it when the rules can find them
        # (dates and numbers exactly as typed); otherwise the model's self-contained English question.
        unused = list(segments) if len(segments) > 1 else []
        out: list[Question] = []
        for task in plan.tasks:
            want = PLAN_BUILDERS.get(task.intent, task.intent)
            seg = next((x for x in unused if x.intent == want), None)
            if seg is not None:
                unused.remove(seg)
            sub = Plan(task.intent, task.query, False, plan.language)
            out.append((seg.text if seg else task.query, sub, task.intent, bool(seg and seg.followup)))
        return out
    if len(segments) < 2:
        seg = segments[0] if segments else None
        trimmed = seg is not None and " ".join(seg.text.split()) != " ".join(message.strip(" .?।").split())
        if plan is None and seg is not None and seg.intent != I.UNKNOWN and (
                seg.intent != trace.rule_intent or seg.followup or trimmed):
            # One question once conditions, exclusions and lead-ins are set aside ("Show my demand letters from 2023,
            # but do not show receipts"): answer it as the rules read that question, not the whole message.
            return [(seg.text, None, seg.intent, seg.followup)]
        return []
    if plan is None:
        return [(seg.text, None, seg.intent, seg.followup) for seg in segments]  # model unavailable: the rules' split
    # The model read one question, but the rules see several distinct ones, the model's among them: answer each
    # (the model's reading for its own part), so a second question is never dropped.
    mine = PLAN_BUILDERS.get(plan.intent, plan.intent)
    intents = [seg.intent for seg in segments]
    if plan.refers_to_previous or mine not in intents or len(set(intents)) != len(intents):
        return []
    return [(seg.text, plan if seg.intent == mine else None, plan.intent if seg.intent == mine else seg.intent,
             seg.followup) for seg in segments]


async def _answer_questions(message: str, questions: list[Question], lang: str, romanized: bool,
                            previous_language: Optional[str], history: list[dict[str, str]],
                            context: Optional[dict[str, Any]]) -> tuple[ChatResult, Optional[dict[str, Any]]]:
    """Answer each question on its own (from the signed-in customer's record) and combine them into one reply."""
    sections: list[tuple[Optional[str], str]] = []
    groups: list[list[dict[str, Any]]] = []
    sources: list[str] = []
    new_context = context
    for text, plan, label_intent, followup in questions:
        part = None
        resolution = None
        if followup or (plan is None and (label_intent == I.UNKNOWN or label_intent not in context_resolver.SELF_CONTAINED)):
            # A part that points back ("what is its date", "can I download it?") is answered from the context: the
            # conversation's, or the one an earlier part of this message just set ("Show my second receipt").
            resolution = context_resolver.resolve(text, lang, new_context)
            if resolution is not None and resolution.rewrite:
                text = resolution.rewrite
            elif resolution is not None:
                part = ChatResult(resolution.answer, SOURCE_VERIFIED, lang, romanized, resolution.intent, resolution.blocks)
                label_intent = label_intent if label_intent != I.UNKNOWN else resolution.intent
        if part is None:
            part = await handle_chat(text, lang, previous_language, history, plan=plan, understand=False,
                                     context=new_context, finish=False,
                                     intent_hint=label_intent if plan is None and label_intent != I.UNKNOWN else None)
        label_lang = "en" if romanized else lang
        if part.source == SOURCE_FALLBACK or part.intent == I.UNKNOWN:
            # say which part is missing; answer the rest
            body, blocks, name = multi.not_answered(text, lang), [], multi.not_available_label(label_lang)
        else:
            body, blocks = part.answer, [b for b in part.blocks if b.get("type") != "notice"]  # notice = the text
            sources.append(part.source)
            new_context = context_resolver.context_from_answer(part.intent, part.blocks, new_context) or new_context
            # The model's reading names the part best ("unit" -> Flat number); for a rule-based part the answer's
            # own, narrower intent does ("breakup_item" -> Charges rather than the whole breakup).
            name = multi.label_for(label_intent, text, label_lang) if plan is not None else (
                multi.label_for(part.intent, text, label_lang) or multi.label_for(label_intent, text, label_lang))
        if followup and resolution is not None and sections:
            # "Show my latest receipt. Can I download it?": one answer about one receipt, not two sections
            prev_name, prev_body = sections[-1]
            # a download names the item, its amount and date already; anything else adds to what was shown
            sections[-1] = (prev_name, body if part.intent.endswith("_pdf") else f"{prev_body} {body}")
            groups[-1] = groups[-1] + blocks
        else:
            sections.append((name, body))
            groups.append(blocks)
    if not sources:
        source = SOURCE_FALLBACK
    else:
        source = SOURCE_AI if SOURCE_AI in sources else SOURCE_VERIFIED
    if len(sections) == 1:  # one question after all: a plain answer, no heading
        text = sections[0][1]
        intent = part.intent if len(questions) == 1 else MULTIPLE
    else:
        text, intent = multi.combine_text(sections), MULTIPLE
    result = ChatResult(text, source, lang, romanized, intent, multi.combine_blocks(groups))
    return await chat_service._finish(result, message, history), new_context


async def _answer(message: str, language: str, previous_language: Optional[str],
                  prior: list[dict[str, Any]], trace: Optional[Trace] = None) -> tuple[ChatResult, Optional[dict[str, Any]]]:
    trace = trace if trace is not None else Trace()
    context = _context_before(prior)
    if previous_language is None:  # keep the conversation's language for short follow-ups
        previous_language = next((m.get("language") for m in reversed(prior) if m["role"] == "assistant"
                                  and m.get("language") in ("mr", "hi", "en")), None)
    detected = resolve_language(message, language, previous_language)
    lang, romanized = detected.code or "en", detected.romanized
    history = _history(prior)

    # 1. Understand the question with the conversation in view (None when the model is unavailable, or not needed:
    #    a simple one-line question the rules recognise is answered without a model call).
    trace.rule_intent = I.detect_intent(message)
    # A follow-up the conversation context settles ("its date?", "download it", "the second one") is answered from
    # that context without a model call: exact, and no quota used.
    early = None
    if (context and trace.rule_intent not in _NO_CONTEXT and not multi.is_tricky(message)
            and len(multi.split_questions(message)) <= 1):
        early = context_resolver.resolve(message, lang, context)
    plan = None
    if early is None and _needs_model(message, trace.rule_intent):
        trace.tricky = multi.is_tricky(message)
        plan = await understanding.understand(message, history, context, chat_service.chat_completion,
                                              examples=learning.similar(message), tricky=trace.tricky)
    trace.plan_intent = plan.intent if plan else None
    trace.english = plan.query if plan else None
    plan = _apply_learning(message, plan, trace)
    detected = chat_service._plan_language(detected, plan, language, message)
    lang, romanized = detected.code or "en", detected.romanized

    # Several questions in one message: answer every one of them.
    questions = _questions(message, plan, trace) if early is None else []
    if len(questions) > 1 or (questions and plan is None):
        trace.parts = len(questions)
        return await _answer_questions(message, questions, lang, romanized, previous_language, history, context)

    # 2. A follow-up that points back ("download it", "its date?", "the second one") is answered from the active
    #    context. When the model reads the message as a new, self-contained question, the context is not applied,
    #    so e.g. "booking amount sang" after a receipt answer is not mistaken for "that receipt's amount".
    resolution = early
    if resolution is None and (plan is None or plan.refers_to_previous) and trace.rule_intent not in _NO_CONTEXT:
        resolution = context_resolver.resolve(message, lang, context)
    if resolution is not None and resolution.rewrite:
        result = await handle_chat(resolution.rewrite, lang, previous_language, history, understand=False)
        result.romanized = romanized
        return result, context_resolver.context_from_answer(result.intent, result.blocks, resolution.context) or resolution.context
    if resolution is not None:
        result = ChatResult(resolution.answer, SOURCE_VERIFIED, lang, romanized, resolution.intent, resolution.blocks)
        return await chat_service._finish(result, message, history), resolution.context

    # 3. Everything else: the plan (or, without one, the rule-based detector) picks the deterministic answer.
    result = await handle_chat(message, language, previous_language, history, plan=plan, understand=False, context=context)
    return result, context_resolver.context_from_answer(result.intent, result.blocks, context)


async def _readable(result: ChatResult) -> ChatResult:
    """Marathi / Hindi replies: the record's English (charges, milestones, modes, notes) in Devanagari."""
    result.answer, result.blocks = await localize.localize_result(
        result.answer, result.blocks, result.language, result.romanized, chat_service.chat_completion)
    return result


def _assistant_message(result: ChatResult, context: Optional[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": _new_id(), "role": "assistant", "content": result.answer, "created_at": _now(), "edited_at": None,
        "language": result.language, "romanized": result.romanized, "source": result.source,
        "intent": result.intent, "blocks": result.blocks, "context": context,
    }


def _log_question(message: str, result: ChatResult, trace: Trace) -> Optional[str]:
    signals: list[str] = []
    if result.source == SOURCE_FALLBACK or result.intent in (I.UNKNOWN, "unclear") or trace.plan_intent == "unclear":
        signals.append("not_understood")
    if "out_of_scope" in (trace.plan_intent, result.intent):
        signals.append("out_of_scope")
    return learning.record(
        message, language=result.language, romanized=result.romanized, final_intent=result.intent,
        source="learned" if trace.learned_intent else ("model" if trace.plan_intent else "rules"),
        plan_intent=trace.plan_intent, rule_intent=trace.rule_intent, learned_intent=trace.learned_intent,
        english=trace.english, signals=tuple(signals),
    )


async def send(conv: dict[str, Any], message: str, language: str,
               previous_language: Optional[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    prior = conv["messages"]
    trace = Trace()
    result, context = await _answer(message, language, previous_language, prior, trace)
    result = await _readable(result)
    user = {"id": _new_id(), "role": "user", "content": message, "created_at": _now(), "edited_at": None,
            "language": result.language, "pattern_key": _log_question(message, result, trace)}
    assistant = _assistant_message(result, context)
    conv["messages"] = prior + [user, assistant]
    conv["active_context"] = context
    if not conv.get("title"):
        conv["title"] = message[:TITLE_LENGTH]
    _save(conv)
    return user, assistant


async def edit(conv: dict[str, Any], message_id: str, content: str, language: str,
               previous_language: Optional[str]) -> Optional[dict[str, Any]]:
    """Replace a customer message and answer it again. Messages after it belonged to the old question
    and are removed, and the context is rebuilt from the messages before it (never from the old answer)."""
    messages = conv["messages"]
    index = next((i for i, m in enumerate(messages) if m["id"] == message_id), None)
    if index is None or messages[index]["role"] != "user":
        return None
    prior = messages[:index]
    learning.flag(messages[index].get("pattern_key"), "edited")  # the customer re-worded it: the first try missed
    trace = Trace()
    result, context = await _answer(content, language, previous_language, prior, trace)
    result = await _readable(result)
    edited = {**messages[index], "content": content, "edited_at": _now(), "language": result.language,
              "pattern_key": _log_question(content, result, trace)}
    conv["messages"] = prior + [edited, _assistant_message(result, context)]
    conv["active_context"] = context
    if index == 0:
        conv["title"] = content[:TITLE_LENGTH]
    _save(conv)
    return conv


def feedback(conv: dict[str, Any], message_id: str, helpful: bool) -> Optional[dict[str, Any]]:
    """The customer's verdict on one answer. "Not helpful" puts the question's pattern in the review queue."""
    messages = conv["messages"]
    index = next((i for i, m in enumerate(messages) if m["id"] == message_id), None)
    if index is None or messages[index]["role"] != "assistant":
        return None
    value = "helpful" if helpful else "unhelpful"
    if messages[index].get("feedback") != value:  # count each answer once
        question = next((m for m in reversed(messages[:index]) if m["role"] == "user"), None)
        learning.flag(question.get("pattern_key") if question else None, value)
        messages[index] = {**messages[index], "feedback": value}
        _save(conv)
    return public_message(messages[index])
