"""Question understanding: Marathi / Romanized Marathi / Hindi / English intents, the booking amount, last payment,
payments made, the model's plan, and follow-ups that must not hijack new questions."""
from __future__ import annotations

import json
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

import ai.chat_service as chat_service
from ai import intents as I
from ai import understanding
from ai.llm_client import LLMUnavailable
from config import settings
from main import app
from services import calculations, customer_service, mongo_adapter
from services.formatting import format_inr
from tests.mongo_fixtures import DOCS, PROJECT

client = TestClient(app)
RECORD = customer_service.load_record()


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    async def unavailable(*_a, **_k):
        raise LLMUnavailable("test")

    monkeypatch.setattr(chat_service, "chat_completion", unavailable)


def ask(message, language="auto", **extra):
    r = client.post("/api/chat", json={"message": message, "language": language, **extra})
    assert r.status_code == 200, r.text
    return r.json()


def use_planner(monkeypatch, plans: dict[str, dict]):
    """Stand in for the hosted model's understanding step: message -> plan JSON."""

    async def planner(messages, **_kwargs):
        latest = messages[-1]["content"].rsplit("LATEST CUSTOMER MESSAGE:\n", 1)[-1].strip()
        if latest not in plans:
            raise LLMUnavailable("no plan")
        return json.dumps(plans[latest], ensure_ascii=False)

    monkeypatch.setattr(understanding, "_complete_override", planner)


# --- rule-based understanding (works without the model) -------------------------------------

@pytest.mark.parametrize("question,intent", [
    # the Marathi test questions
    ("मला माझी बुकिंग अमाउंट सांग.", I.BOOKING_AMOUNT),
    ("मी आतापर्यंत किती पैसे भरले आहेत?", I.RECEIPT_TOTAL),
    ("माझी किती रक्कम बाकी आहे?", I.BALANCE),
    ("माझ्या फ्लॅटची माहिती सांग.", I.PROPERTY),
    ("माझी शेवटची पेमेंट कधी झाली?", I.LAST_PAYMENT),
    ("माझ्या फ्लॅटचे एकूण किती पैसे आहेत?", I.BOOKING_AMOUNT),
    ("मी किती हप्ते भरले आहेत?", I.PAYMENTS_MADE),
    ("माझी रिसीट डाउनलोड करून दे.", I.RECEIPT_PDF),
    ("माझ्याकडे अजून किती पैसे भरणे बाकी आहे?", I.BALANCE),
    # Romanized Marathi
    ("Mala mazi booking amount sang.", I.BOOKING_AMOUNT),
    ("Mi aataparyant kiti paise bharle aahet?", I.RECEIPT_TOTAL),
    ("Mazi kiti amount baki aahe?", I.BALANCE),
    ("Maza last payment kadhi zala?", I.LAST_PAYMENT),
    ("Mala mazi receipt download karun de.", I.RECEIPT_PDF),
    # Hindi and English, direct and indirect
    ("मेरी बुकिंग राशि कितनी है?", I.BOOKING_AMOUNT),
    ("मैंने अब तक कितना भुगतान किया है?", I.RECEIPT_TOTAL),
    ("Mera last payment kab hua?", I.LAST_PAYMENT),
    ("What's my booking amount?", I.BOOKING_AMOUNT),
    ("What did my flat cost me in total?", I.BOOKING_AMOUNT),
    ("How much have I paid till now?", I.RECEIPT_TOTAL),
    ("When did I last pay?", I.LAST_PAYMENT),
    ("How much is left?", I.BALANCE),
    ("Am I done paying?", I.BALANCE),
    ("how much more do i need to pay", I.BALANCE),
    # the breakup is still the breakup
    ("Show my booking amount breakup.", I.BREAKUP),
    ("बुकिंग रकमेचा तपशील दाखवा", I.BREAKUP),
])
def test_rules_understand_intent(question, intent):
    assert I.detect_intent(question) == intent


def test_marathi_booking_amount_returns_only_the_amount():
    body = ask("मला माझी बुकिंग अमाउंट सांग.")
    total = format_inr(sum((i.amount for i in RECORD.booking_amount_breakup), Decimal("0")))
    assert body["intent"] == I.BOOKING_AMOUNT
    assert body["language"] == "mr"
    assert total in body["answer"] and "बुकिंग रक्कम" in body["answer"]
    # one figure, not the flat details or the full breakup card
    assert [b["type"] for b in body["blocks"]] == ["facts"]
    rows = body["blocks"][0]["data"]["rows"]
    assert len(rows) <= 2 and rows[0]["value"].startswith(total)  # the total (and GST included), no components
    assert "प्रकल्प" not in body["answer"]


def test_last_payment_is_latest_receipt_with_date():
    body = ask("माझी शेवटची पेमेंट कधी झाली?")
    latest = customer_service.load_record().receipts
    assert body["intent"] == I.LAST_PAYMENT
    card = body["blocks"][0]["data"]
    assert card["is_latest"] is True
    assert card["amount_display"] in body["answer"] and card["receipt_date"] in body["answer"]
    assert len(latest) > 0


def test_installments_paid_does_not_invent_allocation():
    body = ask("मी किती हप्ते भरले आहेत?")
    assert body["intent"] == I.PAYMENTS_MADE
    assert f"{len(RECORD.receipts)} पेमेंट" in body["answer"]
    assert "निश्चित सांगता येत नाही" in body["answer"]


def test_amount_paid_marathi():
    body = ask("मी आतापर्यंत किती पैसे भरले आहेत?")
    assert body["intent"] == I.RECEIPT_TOTAL
    assert format_inr(calculations.receipts_total()) in body["answer"]


# --- booking amount from MongoDB (Final_Booking_Amount) ----------------------------------------

def test_final_booking_amount_is_mapped_and_cross_checked():
    record = mongo_adapter.to_record(DOCS[0])
    assert record.customer.final_booking_amount == Decimal("2000000")
    token = customer_service.use_record(record)
    try:
        b = calculations.booking_amount()
        assert b["source"] == "record" and b["value"] == Decimal("2000000")
        # the fixture's breakup adds up to 19,50,000, so the mismatch is reported, not hidden
        assert b["matches_breakup"] is False
        text, blocks = chat_service.responses.booking_amount_answer("en")
        assert "₹20,00,000" in text and "₹19,50,000" in text  # the mismatch is stated, not hidden
        assert blocks[0]["data"]["status"] == "partial"
    finally:
        customer_service.reset_record(token)


def test_missing_booking_amount_is_not_guessed():
    doc = json.loads(json.dumps(DOCS[0], default=str))
    doc["CustomerDetails"]["Final_Booking_Amount"] = None
    doc["CustomerDetails"]["booking_amount_breakup"] = []
    token = customer_service.use_record(mongo_adapter.to_record(doc))
    try:
        text, _ = chat_service.responses.booking_amount_answer("mr")
        assert "उपलब्ध नाही" in text and "₹" not in text
    finally:
        customer_service.reset_record(token)


# --- the model's plan ---------------------------------------------------------------------

def test_plan_routes_indirect_question(monkeypatch):
    q = "So what did this whole place set me back?"
    use_planner(monkeypatch, {q: {"intent": "booking_amount", "query": "What is my booking amount?",
                                  "refers_to_previous": False, "language": "en"}})
    body = ask(q)
    assert body["intent"] == I.BOOKING_AMOUNT
    assert body["source"] == chat_service.SOURCE_VERIFIED


def test_plan_query_keeps_filters(monkeypatch):
    q = "cheque ne kiti bharle?"
    use_planner(monkeypatch, {q: {"intent": "amount_paid", "query": "How much have I paid by cheque?",
                                  "refers_to_previous": False, "language": "mr"}})
    body = ask(q)
    cheque = [r for r in RECORD.receipts if (r.payment_mode or "").lower() == "cheque"]
    assert body["intent"] == "receipt_query"
    assert format_inr(sum((r.amount for r in cheque), Decimal("0"))) in body["answer"]
    assert body["language"] == "mr"


def test_plan_with_unknown_intent_falls_back_to_rules(monkeypatch):
    q = "Mazi kiti amount baki aahe?"
    use_planner(monkeypatch, {q: {"intent": "make_coffee", "query": "x", "language": "mr"}})
    assert ask(q)["intent"] == I.BALANCE


def test_plan_never_supplies_figures():
    assert understanding.parse_plan('{"intent": "booking_amount", "query": "What is my booking amount?"}').intent == "booking_amount"
    assert understanding.parse_plan("not json") is None
    assert understanding.parse_plan('{"intent": "outstanding_balance", "amount": "₹5"}').query == ""


# --- follow-ups ------------------------------------------------------------------------------

@pytest.fixture
def signed_in() -> TestClient:
    c = TestClient(app)
    c.post("/api/auth/verify-property", json={"project": PROJECT, "building": "A", "floor": "01st Floor", "unit": "A-101"})
    assert c.post("/api/auth/verify-otp", json={"otp": settings.demo_otp}).status_code == 200
    return c


@pytest.mark.real_auth
def test_new_question_after_receipt_is_not_a_followup(signed_in):
    first = signed_in.post("/api/chat", json={"message": "Show my latest receipt"}).json()
    assert first["intent"] in (I.RECEIPT_LATEST, "receipt_query")
    second = signed_in.post("/api/chat", json={"message": "booking amount sang",
                                                "conversation_id": first["conversation_id"]}).json()
    assert second["intent"] == I.BOOKING_AMOUNT
    assert "₹20,00,000" in second["answer"]


@pytest.mark.real_auth
def test_followup_keeps_conversation_language(signed_in):
    first = signed_in.post("/api/chat", json={"message": "माझी किती रक्कम बाकी आहे?"}).json()
    assert first["language"] == "mr"
    second = signed_in.post("/api/chat", json={"message": "आणि शेवटची पावती?",
                                                "conversation_id": first["conversation_id"]}).json()
    assert second["language"] == "mr"


@pytest.mark.real_auth
def test_plan_resolves_followup(signed_in, monkeypatch):
    use_planner(monkeypatch, {
        "When did I last pay?": {"intent": "last_payment", "query": "When did I last pay?", "refers_to_previous": False,
                                 "language": "en"},
        "and how much was that one?": {"intent": "receipt_query", "query": "What is the amount of receipt 500103?",
                                       "refers_to_previous": True, "language": "en"},
    })
    first = signed_in.post("/api/chat", json={"message": "When did I last pay?"}).json()
    assert first["intent"] == I.LAST_PAYMENT and "500103" in first["answer"] and "₹3,00,000" in first["answer"]
    second = signed_in.post("/api/chat", json={"message": "and how much was that one?",
                                                "conversation_id": first["conversation_id"]}).json()
    assert "500103" in second["answer"] and "₹3,00,000" in second["answer"]
