"""Conversation storage (collection NC_AI_Conversations) and the chat turn with context memory.

One document per conversation, always tagged with the owner's sale_id; every read and write filters on
it, so a conversation can only be seen or changed by the customer who started it. The original customer
collection is never written.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from ai import context_resolver
from ai.chat_service import SOURCE_VERIFIED, ChatResult, handle_chat
from ai.language import resolve_language
from database import mongodb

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


async def _answer(message: str, language: str, previous_language: Optional[str],
                  prior: list[dict[str, Any]]) -> tuple[ChatResult, Optional[dict[str, Any]]]:
    context = _context_before(prior)
    if previous_language is None:  # keep the conversation's language for short follow-ups
        previous_language = next((m.get("language") for m in reversed(prior) if m["role"] == "assistant"
                                  and m.get("language") in ("mr", "hi", "en")), None)
    detected = resolve_language(message, language, previous_language)
    lang, romanized = detected.code or "en", detected.romanized
    history = _history(prior)

    resolution = context_resolver.resolve(message, lang, context)
    if resolution is not None and resolution.rewrite:
        result = await handle_chat(resolution.rewrite, lang, previous_language, history)
        result.romanized = romanized
        return result, context_resolver.context_from_answer(result.intent, result.blocks, resolution.context) or resolution.context
    if resolution is not None:
        return ChatResult(resolution.answer, SOURCE_VERIFIED, lang, romanized, resolution.intent, resolution.blocks), resolution.context

    result = await handle_chat(message, language, previous_language, history)
    return result, context_resolver.context_from_answer(result.intent, result.blocks, context)


def _assistant_message(result: ChatResult, context: Optional[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": _new_id(), "role": "assistant", "content": result.answer, "created_at": _now(), "edited_at": None,
        "language": result.language, "romanized": result.romanized, "source": result.source,
        "intent": result.intent, "blocks": result.blocks, "context": context,
    }


async def send(conv: dict[str, Any], message: str, language: str,
               previous_language: Optional[str]) -> tuple[dict[str, Any], dict[str, Any]]:
    prior = conv["messages"]
    result, context = await _answer(message, language, previous_language, prior)
    user = {"id": _new_id(), "role": "user", "content": message, "created_at": _now(), "edited_at": None,
            "language": result.language}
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
    result, context = await _answer(content, language, previous_language, prior)
    edited = {**messages[index], "content": content, "edited_at": _now(), "language": result.language}
    conv["messages"] = prior + [edited, _assistant_message(result, context)]
    conv["active_context"] = context
    if index == 0:
        conv["title"] = content[:TITLE_LENGTH]
    _save(conv)
    return conv
