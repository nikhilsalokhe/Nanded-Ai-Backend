"""Controlled learning from customer questions: a question log, an admin review queue, and approved mappings.

Nothing is learned automatically and the model is never retrained. The loop is:

1. **Log**: every question is reduced to a *pattern*: lower case, with dates, amounts, receipt numbers and e-mail
   addresses replaced by placeholders ("give me my demand letter dated {date}"). Patterns are counted with what
   the assistant understood (the model's intent, the rule-based intent, the final answer) and with signals that
   the answer missed: the assistant could not answer, the customer re-worded the question (edited it), or
   pressed "Not helpful". No customer id, conversation id or record value is stored, so the log is the same
   for every customer and holds no customer data.
2. **Review**: an admin sees the patterns that need attention (and the most frequent ones), and approves the
   right intent from the fixed catalogue, or rejects the pattern. Only an admin can create a mapping.
3. **Use**: approved mappings are applied to later questions from every customer:
   - the same pattern (any date / number in it) gets the approved intent directly, even when the model is down;
   - the model's English rewrite of a question that equals an approved question's rewrite gets its intent
     (so "Mala mazi booking amount sang" can match an approved "मला माझी बुकिंग अमाउंट सांग");
   - the closest approved examples are shown to the model as verified examples for similar questions;
   - with the model unavailable and no rule match, a very close approved example decides.
   The answer itself is always built from the signed-in customer's record: a mapping says *what* is asked,
   never what the answer is.

Similarity is a character n-gram + word overlap score. It works for Devanagari, Romanized Marathi/Hindi and
English spelling variants without a model download. ``score`` is the only place to change for an embedding model.
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

from pymongo import DESCENDING

from database import mongodb
from services.date_query import parse_date_query

log = logging.getLogger("nanded.learning")

SIGNALS = ("not_understood", "unhelpful", "edited", "out_of_scope")
REVIEW_SIGNALS = ("not_understood", "unhelpful", "edited")  # put a pattern in the review queue
NEAR_MATCH = 0.88      # model unavailable and no rule matched: a learned example this close decides
HINT_MATCH = 0.35      # examples at least this close are shown to the model
_CACHE_SECONDS = 30.0

_DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_AMOUNT = re.compile(r"(?:₹|rs\.?|inr)\s*[\d,]+(?:\.\d+)?", re.I)
_LONG_NUMBER = re.compile(r"(?<![\w{])[A-Za-z]*\d[\d,/-]{2,}[A-Za-z]*(?![\w}])")
_PUNCT = re.compile(r"[\"'`“”‘’?!.,;:()\[\]|।॥]+")
_SPACES = re.compile(r"\s+")


def _now() -> datetime:
    return datetime.now(timezone.utc)


# --- patterns -------------------------------------------------------------------------------------------


def mask(text: str) -> str:
    """The question without anything customer-specific: dates, amounts, long numbers, e-mails become placeholders."""
    t = (text or "").translate(_DEVA_DIGITS)[:400]
    t = _EMAIL.sub(" {email} ", t)
    for _ in range(3):  # up to three dates
        d = parse_date_query(t)
        if d is None or d.span == (0, 0):
            break
        t = f"{t[:d.span[0]]} {{date}} {t[d.span[1]:]}"
    t = _AMOUNT.sub(" {amount} ", t)
    t = _LONG_NUMBER.sub(" {number} ", t)
    t = _PUNCT.sub(" ", t.lower())
    return _SPACES.sub(" ", t).strip()[:300]


def key_of(pattern: str) -> str:
    return hashlib.sha1(pattern.encode("utf-8")).hexdigest()[:20]


# --- similarity --------------------------------------------------------------------------------------------


def _grams(text: str) -> Counter[str]:
    t = f" {text} "
    return Counter(t[i:i + 3] for i in range(len(t) - 2))


def _cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    return dot / (math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values())))


def score(a: str, b: str) -> float:
    """0..1 similarity of two masked patterns (character trigrams and shared words)."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    wa, wb = set(a.split()), set(b.split())
    words = len(wa & wb) / len(wa | wb) if wa | wb else 0.0
    return 0.6 * _cosine(_grams(a), _grams(b)) + 0.4 * words


# --- approved examples -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Example:
    id: str
    pattern: str
    intent: str
    language: Optional[str] = None
    english: Optional[str] = None
    score: float = 1.0


_cache: dict[str, Any] = {"at": 0.0, "examples": []}


def invalidate() -> None:
    _cache["at"] = 0.0


def approved_examples() -> list[Example]:
    if time.monotonic() - _cache["at"] < _CACHE_SECONDS:
        return _cache["examples"]
    try:
        docs = list(mongodb.intent_examples().find({"status": "approved"}).limit(5000))
    except Exception as exc:  # noqa: BLE001 - learning must never break an answer
        log.warning("Could not load approved examples: %s", type(exc).__name__)
        return _cache["examples"]
    _cache["examples"] = [Example(str(d["_id"]), d["pattern"], d["intent"], d.get("language"), d.get("english"))
                          for d in docs]
    _cache["at"] = time.monotonic()
    return _cache["examples"]


def exact(message: str) -> Optional[Example]:
    """An approved example with the same pattern as this question (its dates and numbers may differ)."""
    pattern = mask(message)
    return next((e for e in approved_examples() if e.pattern == pattern), None)


def same_english(rewrite: Optional[str]) -> Optional[Example]:
    """An approved example whose English rewrite is the same as this question's (cross-language match)."""
    if not rewrite:
        return None
    eng = mask(rewrite)
    return next((e for e in approved_examples() if e.english and e.english == eng), None)


def similar(message: str, k: int = 5, minimum: float = HINT_MATCH) -> list[Example]:
    pattern = mask(message)
    ranked = sorted(((score(pattern, e.pattern), e) for e in approved_examples()), key=lambda p: p[0], reverse=True)
    return [Example(e.id, e.pattern, e.intent, e.language, e.english, round(s, 3)) for s, e in ranked[:k] if s >= minimum]


# --- the question log --------------------------------------------------------------------------------------


def record(message: str, *, language: Optional[str], romanized: bool, final_intent: str, source: str,
           plan_intent: Optional[str], rule_intent: Optional[str], learned_intent: Optional[str],
           english: Optional[str], signals: tuple[str, ...] = ()) -> Optional[str]:
    """Count one question under its pattern. Returns the pattern key (kept on the customer's own message so later
    feedback on that answer can be counted), or None if logging failed."""
    pattern = mask(message)
    if not pattern:
        return None
    key = key_of(pattern)
    now = _now()
    inc: dict[str, int] = {"count": 1, f"final_intents.{final_intent or 'none'}": 1}
    if plan_intent:
        inc[f"model_intents.{plan_intent}"] = 1
    if rule_intent:
        inc[f"rule_intents.{rule_intent}"] = 1
    if learned_intent:
        inc["learned_hits"] = 1
    if plan_intent and rule_intent and _disagree(plan_intent, rule_intent):
        inc["disagreements"] = 1
    for s in signals:
        inc[f"signals.{s}"] = 1
    lang_key = f"{language or 'en'}{'-rom' if romanized else ''}"
    inc[f"languages.{lang_key}"] = 1
    try:
        col = mongodb.question_log()
        col.update_one(
            {"_id": key},
            {"$inc": inc,
             "$set": {"last_seen": now, "last_intent": final_intent, "last_source": source,
                      "last_model_intent": plan_intent, "english": mask(english) if english else None},
             "$setOnInsert": {"pattern": pattern, "first_seen": now, "status": "new"}},
            upsert=True,
        )
        if any(s in REVIEW_SIGNALS for s in signals):
            col.update_one({"_id": key, "status": {"$in": ["new", "ok"]}}, {"$set": {"status": "needs_review"}})
    except Exception as exc:  # noqa: BLE001 - never fail the customer's answer because of the log
        log.warning("Question log write failed: %s", type(exc).__name__)
        return None
    return key


def flag(key: Optional[str], signal: str) -> None:
    """A later signal on an earlier question (the customer edited it, or said the answer was not helpful)."""
    if not key or signal not in SIGNALS + ("helpful",):
        return
    try:
        col = mongodb.question_log()
        col.update_one({"_id": key}, {"$inc": {f"signals.{signal}": 1}, "$set": {"last_seen": _now()}})
        if signal in REVIEW_SIGNALS:
            # "Not helpful" also re-opens an approved pattern: the approved mapping may be wrong.
            reopen = ["new", "ok", "approved"] if signal == "unhelpful" else ["new", "ok"]
            col.update_one({"_id": key, "status": {"$in": reopen}}, {"$set": {"status": "needs_review"}})
    except Exception as exc:  # noqa: BLE001
        log.warning("Question log flag failed: %s", type(exc).__name__)


def _disagree(plan_intent: str, rule_intent: str) -> bool:
    from ai.chat_service import PLAN_BUILDERS  # plan names -> rule names

    mapped = PLAN_BUILDERS.get(plan_intent, plan_intent)
    return rule_intent not in ("unknown", mapped, plan_intent)


# --- admin -------------------------------------------------------------------------------------------------


def _public_entry(d: dict[str, Any]) -> dict[str, Any]:
    def top(field: str) -> Optional[str]:
        counts = d.get(field) or {}
        return max(counts, key=counts.get) if counts else None

    return {
        "key": d["_id"], "pattern": d.get("pattern"), "english": d.get("english"), "count": d.get("count", 0),
        "status": d.get("status", "new"), "first_seen": _iso(d.get("first_seen")), "last_seen": _iso(d.get("last_seen")),
        "languages": d.get("languages") or {}, "signals": d.get("signals") or {},
        "model_intent": top("model_intents"), "rule_intent": top("rule_intents"), "final_intent": top("final_intents"),
        "disagreements": d.get("disagreements", 0), "learned_hits": d.get("learned_hits", 0),
        "approved_intent": d.get("approved_intent"), "reviewed_at": _iso(d.get("reviewed_at")),
        "suggested_intent": d.get("approved_intent") or top("model_intents"),
    }


def _iso(v: Any) -> Optional[str]:
    if isinstance(v, datetime):
        return (v if v.tzinfo else v.replace(tzinfo=timezone.utc)).isoformat()
    return v


def list_questions(view: str = "review", limit: int = 100, search: str = "") -> list[dict[str, Any]]:
    """view: review (needs attention), frequent (most asked), disagreements, approved, rejected, all."""
    query: dict[str, Any] = {}
    sort = [("count", DESCENDING), ("last_seen", DESCENDING)]
    if view == "review":
        query["status"] = "needs_review"
        sort = [("last_seen", DESCENDING)]
    elif view == "disagreements":
        query["disagreements"] = {"$gt": 0}
        query["status"] = {"$nin": ["approved", "rejected"]}
    elif view in ("approved", "rejected"):
        query["status"] = view
        sort = [("reviewed_at", DESCENDING)]
    if search.strip():
        query["pattern"] = {"$regex": re.escape(mask(search)), "$options": "i"}
    docs = mongodb.question_log().find(query).sort(sort).limit(max(1, min(limit, 500)))
    return [_public_entry(d) for d in docs]


def stats() -> dict[str, Any]:
    col = mongodb.question_log()
    total_patterns = col.count_documents({})
    asked = 0
    by_intent: Counter[str] = Counter()
    for d in col.find({}, {"count": 1, "final_intents": 1}):
        asked += d.get("count", 0)
        for intent, n in (d.get("final_intents") or {}).items():
            by_intent[intent] += n
    return {
        "questions": asked, "patterns": total_patterns,
        "needs_review": col.count_documents({"status": "needs_review"}),
        "approved_mappings": mongodb.intent_examples().count_documents({"status": "approved"}),
        "top_intents": [{"intent": k, "count": v} for k, v in by_intent.most_common(12)],
    }


def approve(key: str, intent: str, reviewer: str = "admin") -> Optional[dict[str, Any]]:
    entry = mongodb.question_log().find_one({"_id": key})
    if entry is None:
        return None
    now = _now()
    langs = entry.get("languages") or {}
    language = (max(langs, key=langs.get).split("-")[0]) if langs else None
    examples = mongodb.intent_examples()
    examples.update_many({"key": key, "status": "approved"}, {"$set": {"status": "replaced", "replaced_at": now}})
    examples.insert_one({"_id": uuid.uuid4().hex, "key": key, "pattern": entry["pattern"], "english": entry.get("english"),
                         "intent": intent, "language": language, "status": "approved", "source": "review",
                         "approved_by": reviewer, "approved_at": now})
    mongodb.question_log().update_one({"_id": key}, {"$set": {"status": "approved", "approved_intent": intent,
                                                               "reviewed_at": now, "reviewed_by": reviewer}})
    invalidate()
    return _public_entry(mongodb.question_log().find_one({"_id": key}))


def reject(key: str, reviewer: str = "admin") -> Optional[dict[str, Any]]:
    """Not a pattern to learn from (noise, abuse, a one-off). Any approved mapping for it is withdrawn."""
    col = mongodb.question_log()
    if col.find_one({"_id": key}) is None:
        return None
    now = _now()
    mongodb.intent_examples().update_many({"key": key, "status": "approved"}, {"$set": {"status": "withdrawn", "withdrawn_at": now}})
    col.update_one({"_id": key}, {"$set": {"status": "rejected", "reviewed_at": now, "reviewed_by": reviewer},
                                  "$unset": {"approved_intent": ""}})
    invalidate()
    return _public_entry(col.find_one({"_id": key}))


def add_example(text: str, intent: str, language: Optional[str] = None, reviewer: str = "admin") -> dict[str, Any]:
    """An admin-written question variation for an intent (e.g. a new way to ask for the booking amount)."""
    pattern = mask(text)
    key = key_of(pattern)
    now = _now()
    examples = mongodb.intent_examples()
    examples.update_many({"key": key, "status": "approved"}, {"$set": {"status": "replaced", "replaced_at": now}})
    doc = {"_id": uuid.uuid4().hex, "key": key, "pattern": pattern, "english": None, "intent": intent,
           "language": language, "status": "approved", "source": "manual", "approved_by": reviewer, "approved_at": now}
    examples.insert_one(doc)
    mongodb.question_log().update_one(
        {"_id": key},
        {"$set": {"status": "approved", "approved_intent": intent, "reviewed_at": now, "reviewed_by": reviewer},
         "$setOnInsert": {"pattern": pattern, "first_seen": now, "count": 0}},
        upsert=True,
    )
    invalidate()
    return _public_example(doc)


def _public_example(d: dict[str, Any]) -> dict[str, Any]:
    return {"id": str(d["_id"]), "pattern": d["pattern"], "english": d.get("english"), "intent": d["intent"],
            "language": d.get("language"), "source": d.get("source"), "approved_at": _iso(d.get("approved_at"))}


def list_examples(limit: int = 500) -> list[dict[str, Any]]:
    docs = mongodb.intent_examples().find({"status": "approved"}).sort("approved_at", DESCENDING).limit(limit)
    return [_public_example(d) for d in docs]


def withdraw_example(example_id: str) -> bool:
    ex = mongodb.intent_examples().find_one({"_id": example_id, "status": "approved"})
    if ex is None:
        return False
    now = _now()
    mongodb.intent_examples().update_one({"_id": example_id}, {"$set": {"status": "withdrawn", "withdrawn_at": now}})
    mongodb.question_log().update_one({"_id": ex["key"], "status": "approved"},
                                      {"$set": {"status": "needs_review"}, "$unset": {"approved_intent": ""}})
    invalidate()
    return True
