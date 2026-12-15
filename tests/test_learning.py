"""Controlled learning: question log (masked, no customer ids), review signals, admin approval, and approved
mappings applied to later questions from any customer. Nothing is learned without an admin."""
from __future__ import annotations

import dataclasses

import pytest
from fastapi.testclient import TestClient

import ai.chat_service as chat_service
from ai import intents as I
from ai import understanding
from ai.llm_client import LLMUnavailable
from config import settings
from database import mongodb
from main import app
from security import admin as admin_security
from services import learning
from tests.mongo_fixtures import PROJECT

pytestmark = pytest.mark.real_auth
ADMIN_KEY = "test-admin-key"
NEW_WORDING = "what figure did I commit when reserving the home"


@pytest.fixture(autouse=True)
def setup(monkeypatch):
    async def down(*_a, **_k):
        raise LLMUnavailable("test")

    monkeypatch.setattr(chat_service, "chat_completion", down)
    monkeypatch.setattr(admin_security, "settings", dataclasses.replace(settings, admin_key=ADMIN_KEY))


def customer(unit: str = "A-101") -> TestClient:
    c = TestClient(app)
    c.post("/api/auth/verify-property", json={"project": PROJECT, "building": "A", "floor": "01st Floor", "unit": unit})
    assert c.post("/api/auth/verify-otp", json={"otp": settings.demo_otp}).status_code == 200
    return c


def admin() -> TestClient:
    c = TestClient(app)
    assert c.post("/api/admin/login", json={"key": ADMIN_KEY}).status_code == 204
    return c


def say(c: TestClient, message: str, conversation_id: str | None = None) -> dict:
    body = {"message": message, **({"conversation_id": conversation_id} if conversation_id else {})}
    r = c.post("/api/chat", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def log_entry(message: str) -> dict:
    return mongodb.question_log().find_one({"_id": learning.key_of(learning.mask(message))})


# --- the log ------------------------------------------------------------------------------------------------


def test_patterns_are_masked_and_hold_no_customer_data():
    c = customer()
    say(c, "PDF of receipt 500101 please")
    say(c, "PDF of receipt 500102 please")
    say(customer("A-102"), "Give me my demand letter dated 01/02/2024")
    entry = log_entry("PDF of receipt 999999 please")
    assert entry["pattern"] == "pdf of receipt {number} please" and entry["count"] == 2
    assert log_entry("Give me my demand letter dated 5 Jan 2023")["pattern"] == "give me my demand letter dated {date}"
    stored = str(list(mongodb.question_log().find()))
    for secret in ("5001", "500101", "Alice", "9000000001", "sale_id", "conversation"):
        assert secret not in stored


def test_unanswered_question_goes_to_review():
    say(customer(), NEW_WORDING)
    entry = log_entry(NEW_WORDING)
    assert entry["status"] == "needs_review" and entry["signals"]["not_understood"] == 1


def test_answered_question_is_not_queued():
    say(customer(), "Tell me my booking amount")
    assert log_entry("Tell me my booking amount")["status"] == "new"


def test_not_helpful_and_edits_queue_the_question():
    c = customer()
    r = say(c, "Tell me my booking amount")
    f = c.post(f"/api/conversations/{r['conversation_id']}/messages/{r['assistant_message']['id']}/feedback",
               json={"helpful": False})
    assert f.status_code == 200 and f.json()["feedback"] == "unhelpful"
    c.post(f"/api/conversations/{r['conversation_id']}/messages/{r['assistant_message']['id']}/feedback", json={"helpful": False})
    entry = log_entry("Tell me my booking amount")
    assert entry["status"] == "needs_review" and entry["signals"]["unhelpful"] == 1  # counted once per answer

    r = say(c, "show the thing", r["conversation_id"])
    c.patch(f"/api/conversations/{r['conversation_id']}/messages/{r['user_message']['id']}",
            json={"content": "show my receipts"})
    assert log_entry("show the thing")["signals"]["edited"] == 1


def test_feedback_only_on_own_conversation():
    r = say(customer(), "Tell me my booking amount")
    other = customer("A-102")
    f = other.post(f"/api/conversations/{r['conversation_id']}/messages/{r['assistant_message']['id']}/feedback",
                   json={"helpful": False})
    assert f.status_code == 404


# --- admin --------------------------------------------------------------------------------------------------


def test_admin_area_requires_the_admin_key(monkeypatch):
    assert TestClient(app).get("/api/admin/questions").status_code == 401
    assert customer().get("/api/admin/questions").status_code == 401  # a customer session is not an admin session
    assert TestClient(app).post("/api/admin/login", json={"key": "wrong"}).status_code == 401
    monkeypatch.setattr(admin_security, "settings", dataclasses.replace(settings, admin_key=""))
    assert TestClient(app).post("/api/admin/login", json={"key": "anything"}).status_code == 404


def test_customer_signals_never_create_a_mapping():
    c = customer()
    r = say(c, NEW_WORDING)
    c.post(f"/api/conversations/{r['conversation_id']}/messages/{r['assistant_message']['id']}/feedback", json={"helpful": True})
    assert mongodb.intent_examples().count_documents({}) == 0


def test_approved_mapping_answers_the_next_customer():
    first = say(customer(), NEW_WORDING)
    assert first["intent"] != I.BOOKING_AMOUNT
    a = admin()
    queue = a.get("/api/admin/questions", params={"view": "review"}).json()["questions"]
    entry = next(q for q in queue if q["pattern"] == learning.mask(NEW_WORDING))
    assert a.post(f"/api/admin/questions/{entry['key']}/approve", json={"intent": "nonsense"}).status_code == 422
    assert a.post(f"/api/admin/questions/{entry['key']}/approve", json={"intent": "booking_amount"}).json()["status"] == "approved"

    # Another customer, same wording, model unavailable: understood from the approved mapping, answered from
    # *their* record.
    r = say(customer("A-102"), NEW_WORDING.upper() + "?")
    assert r["intent"] == I.BOOKING_AMOUNT
    assert log_entry(NEW_WORDING)["learned_hits"] == 1


def test_dates_in_an_approved_pattern_are_kept_for_the_answer():
    a = admin()
    a.post("/api/admin/examples", json={"text": "kripaya {date} ka maang patra bhejo", "intent": "demand_pdf"})
    r = say(customer(), "kripaya 01/02/2024 ka maang patra bhejo")
    items = [b for b in r["blocks"] if b["type"] == "documents"][0]["data"]["items"]
    assert [i["ref_no"] for i in items] == ["50019"]


def test_rejected_and_withdrawn_mappings_are_not_used():
    say(customer(), NEW_WORDING)
    a = admin()
    key = learning.key_of(learning.mask(NEW_WORDING))
    a.post(f"/api/admin/questions/{key}/approve", json={"intent": "booking_amount"})
    a.post(f"/api/admin/questions/{key}/reject")
    assert say(customer(), NEW_WORDING)["intent"] != I.BOOKING_AMOUNT

    ex = a.post("/api/admin/examples", json={"text": NEW_WORDING, "intent": "booking_amount"}).json()
    assert say(customer(), NEW_WORDING)["intent"] == I.BOOKING_AMOUNT
    assert a.delete(f"/api/admin/examples/{ex['id']}").status_code == 204
    assert say(customer(), NEW_WORDING)["intent"] != I.BOOKING_AMOUNT


def test_close_variation_is_understood_offline_only_when_rules_fail():
    admin().post("/api/admin/examples", json={"text": NEW_WORDING, "intent": "booking_amount"})
    # Offline, only spelling variants are close enough; other wordings need the model (with the verified examples).
    assert say(customer(), "what figure did I commit when reservng the home")["intent"] == I.BOOKING_AMOUNT
    assert say(customer(), "what figure did I commit when reserving the car")["intent"] != I.BOOKING_AMOUNT
    assert say(customer(), "show my receipts")["intent"] == I.RECEIPTS  # rules still win where they know


def test_examples_are_given_to_the_model_and_english_meaning_matches(monkeypatch):
    seen: list[str] = []

    def planner(intent: str, query: str):
        async def complete(messages, **_k):
            seen.append(messages[-1]["content"])
            return f'{{"intent": "{intent}", "query": "{query}", "refers_to_previous": false, "language": "mr"}}'
        return complete

    # A Devanagari question the model misreads; the admin approves the right intent.
    from services import conversation_service

    monkeypatch.setattr(conversation_service, "_needs_model", lambda *_a: True)  # LLM_PLANNER_MODE=always
    monkeypatch.setattr(understanding, "_complete_override", planner("property", "What is my booking amount?"))
    say(customer(), "मला माझी बुकिंग अमाउंट सांग")
    key = learning.key_of(learning.mask("मला माझी बुकिंग अमाउंट सांग"))
    admin().post(f"/api/admin/questions/{key}/approve", json={"intent": "booking_amount"})

    # The same meaning in Roman script: the model again says "property", but its English rewrite equals the
    # approved question's rewrite, so the approved intent is used.
    r = say(customer("A-102"), "Mala mazi booking amount sang")
    assert r["intent"] == I.BOOKING_AMOUNT
    # Similar approved wording is shown to the model as a verified example.
    say(customer(), "मला माझी बुकिंगची अमाउंट सांगा")
    assert "VERIFIED EXAMPLES" in seen[-1] and "-> booking_amount" in seen[-1]


def test_review_views_and_stats():
    c = customer()
    for _ in range(3):
        say(c, "Tell me my booking amount")
    say(c, NEW_WORDING)
    a = admin()
    frequent = a.get("/api/admin/questions", params={"view": "frequent"}).json()["questions"]
    assert frequent[0]["pattern"] == "tell me my booking amount" and frequent[0]["count"] == 3
    stats = a.get("/api/admin/stats").json()
    assert stats["questions"] == 4 and stats["needs_review"] == 1
    assert {"intent": "booking_amount", "count": 3} in stats["top_intents"]
    assert len(a.get("/api/admin/intents").json()["intents"]) == len(understanding.INTENTS)
