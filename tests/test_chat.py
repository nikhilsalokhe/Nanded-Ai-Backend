import pytest
from fastapi.testclient import TestClient

import ai.chat_service as chat_service
from ai import intents as I
from ai.llm_client import LLMUnavailable
from ai.language import detect_language, resolve_language
from main import app
from services import customer_service

client = TestClient(app)
RECORD = customer_service.load_record()


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    """Tests run offline: the hosted LLM is treated as unavailable unless a test overrides it."""

    async def unavailable(*_a, **_k):
        raise LLMUnavailable("test")

    monkeypatch.setattr(chat_service, "chat_completion", unavailable)


def ask(message, language="auto", **extra):
    r = client.post("/api/chat", json={"message": message, "language": language, **extra})
    assert r.status_code == 200, r.text
    return r.json()


# --- language detection -------------------------------------------------------------

@pytest.mark.parametrize(
    "text,code,romanized",
    [
        ("Show my payment schedule.", "en", False),
        ("What is my latest receipt?", "en", False),
        ("Majha payment schedule dakhva.", "mr", True),
        ("Majhya receipt chi mahiti dya.", "mr", True),
        ("Majha booking amount kiti aahe?", "mr", True),
        ("Mera payment schedule dikhaiye", "hi", True),
        ("Meri rasid ki jankari dijiye", "hi", True),
        ("मेरा पेमेंट शेड्यूल दिखाइए।", "hi", False),
        ("मेरी रसीद की जानकारी दीजिए।", "hi", False),
        ("मेरी बुकिंग की जानकारी बताइए।", "hi", False),
        ("माझे पेमेंट शेड्यूल दाखवा.", "mr", False),
        ("माझ्या पावतीची माहिती द्या.", "mr", False),
        ("माझी बुकिंग रक्कम किती आहे?", "mr", False),
    ],
)
def test_language_detection(text, code, romanized):
    d = detect_language(text)
    assert (d.code, d.romanized) == (code, romanized)


def test_language_persists_without_signal():
    assert resolve_language("43", "auto", "mr").code == "mr"
    assert resolve_language("Show my receipts", "auto", "mr").code == "en"  # customer switched
    assert resolve_language("Show my receipts", "hi", None).code == "hi"  # explicit selector wins


# --- intents ------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text,intent",
    [
        ("Show my property details.", I.PROPERTY),
        ("Which project am I associated with?", I.PROPERTY),
        ("Show my booking amount breakup.", I.BREAKUP),
        ("Explain my payment schedule.", I.SCHEDULE),
        ("Show my latest receipt.", I.RECEIPT_LATEST),
        ("How many receipts are available?", I.RECEIPT_COUNT),
        ("How much have I paid?", I.RECEIPT_TOTAL),
        ("What documents are available?", I.DOCUMENTS),
        ("Can I download my agreement?", I.DOCUMENTS),
        ("Show my demand history.", I.DEMANDS),
        ("Do I have any maintenance records?", I.MAINTENANCE),
        ("What is the one time maintenance charge?", I.BREAKUP),
        ("Do I have any support tickets?", I.TICKETS),
        ("When is my next installment due?", I.NEXT_DUE),
        ("What is my outstanding balance?", I.BALANCE),
        ("What is my registered mobile number?", I.SENSITIVE),
        ("Majha payment schedule dakhva.", I.SCHEDULE),
        ("Majhya receipt chi mahiti dya.", I.RECEIPTS),
        ("Majha booking amount kiti aahe?", I.BOOKING_AMOUNT),  # the amount itself, not the breakup
        ("मेरा पेमेंट शेड्यूल दिखाइए।", I.SCHEDULE),
        ("मेरी रसीद की जानकारी दीजिए।", I.RECEIPTS),
        ("मेरी बुकिंग की जानकारी बताइए।", I.BOOKING_DETAILS),
        ("मेरी आखिरी रसीद कितने रुपये की है?", I.RECEIPT_LATEST),
        ("माझी शेवटची पावती दाखवा", I.RECEIPT_LATEST),
        ("पुढचा हप्ता कधी आहे?", I.NEXT_DUE),
    ],
)
def test_intent_detection(text, intent):
    assert I.detect_intent(text) == intent


SUGGESTION_INTENTS = {
    "property": I.PROPERTY, "breakup": I.BREAKUP, "schedule": I.SCHEDULE, "latest": I.RECEIPT_LATEST,
    "count": I.RECEIPT_COUNT, "documents": I.DOCUMENTS, "demands": I.DEMANDS, "maintenance": I.MAINTENANCE,
    "tickets": I.TICKETS,
}
# Mirrors frontend/lib/i18n.ts SUGGESTIONS so every quick-action card routes to the right answer.
SUGGESTIONS_MR_HI = {
    "property": ("माझ्या प्रॉपर्टीचा तपशील दाखवा.", "मेरी प्रॉपर्टी का विवरण दिखाइए।"),
    "breakup": ("माझ्या बुकिंग रकमेचा तपशील दाखवा.", "मेरी बुकिंग राशि का ब्रेकअप दिखाइए।"),
    "schedule": ("माझे पेमेंट शेड्यूल समजावून सांगा.", "मेरा पेमेंट शेड्यूल समझाइए।"),
    "latest": ("माझी शेवटची पावती दाखवा.", "मेरी आखिरी रसीद दिखाइए।"),
    "count": ("माझ्या किती पावत्या उपलब्ध आहेत?", "मेरी कितनी रसीदें उपलब्ध हैं?"),
    "documents": ("कोणते दस्तऐवज उपलब्ध आहेत?", "कौन से दस्तावेज़ उपलब्ध हैं?"),
    "demands": ("माझा डिमांड इतिहास दाखवा.", "मेरा डिमांड इतिहास दिखाइए।"),
    "maintenance": ("माझ्या मेंटेनन्स नोंदी आहेत का?", "क्या मेरे कोई मेंटेनेंस रिकॉर्ड हैं?"),
    "tickets": ("माझी कोणती सपोर्ट तिकीट आहेत का?", "क्या मेरे कोई सपोर्ट टिकट हैं?"),
}


@pytest.mark.parametrize("key", list(SUGGESTION_INTENTS))
def test_translated_suggestions_route_correctly(key):
    mr, hi = SUGGESTIONS_MR_HI[key]
    assert I.detect_intent(mr) == SUGGESTION_INTENTS[key]
    assert I.detect_intent(hi) == SUGGESTION_INTENTS[key]
    assert detect_language(mr).code == "mr"
    assert detect_language(hi).code == "hi"


# --- chat API -----------------------------------------------------------------------

def test_project_information_english():
    body = ask("Which project am I associated with?")
    assert body["language"] == "en"
    assert body["source"] == "verified-demo-data"
    assert "RHYTHM II (NRD-29)" in body["answer"] and "Unit 43" in body["answer"]
    assert body["blocks"][0]["type"] == "property"


def test_booking_breakup_chat():
    body = ask("Show my booking amount breakup")
    assert "₹3,70,20,332.64" in body["answer"]
    assert "not an outstanding balance" in body["answer"]
    block = body["blocks"][0]
    assert block["type"] == "booking_breakup" and block["data"]["count"] == 14


def test_marathi_devanagari_reply():
    body = ask("माझी बुकिंग रक्कम किती आहे?")
    assert body["language"] == "mr"
    assert "₹3,70,20,332.64" in body["answer"]
    assert "आहे" in body["answer"]


def test_hindi_reply():
    body = ask("मेरा पेमेंट शेड्यूल दिखाइए।")
    assert body["language"] == "hi"
    assert body["intent"] == I.SCHEDULE


def test_romanized_marathi_falls_back_to_verified_answer_without_llm():
    body = ask("Majhya receipt chi mahiti dya.")
    assert body["language"] == "mr" and body["romanized"] is True
    assert body["source"] == "verified-demo-data"


@pytest.mark.parametrize("q", ["When is my next installment due?", "Is any payment overdue?",
                               "What is my next payment date?"])
def test_next_due_from_schedule_and_receipts(q):
    # Sample record: receipts (₹3,67,78,733) are more than the 6 installments, so none remains; never "overdue".
    body = ask(q)
    assert body["intent"] == "next_due"
    assert body["answer"].startswith("Your receipts (₹3,67,78,733.00) cover all 6 installments")
    assert "official customer statement" in body["answer"]
    assert " is overdue" not in body["answer"] and " are overdue" not in body["answer"]


@pytest.mark.parametrize("message,plan_intent,expected", [
    ("What is my next payment date?", "installment_query", "next_due"),
    ("When is my next installment due?", "payment_schedule", "next_due"),
    ("माझा पुढील हप्ता कधी आहे?", "installment_query", "next_due"),
    ("Show my payment schedule", "payment_schedule", "payment_schedule"),
])
def test_model_reading_installments_still_answers_next_payment(message, plan_intent, expected):
    # The live model sometimes reads "next payment date" as an installment / schedule question.
    import asyncio
    from ai.understanding import Plan

    result = asyncio.run(chat_service.handle_chat(message, plan=Plan(plan_intent, message, False, None),
                                                  understand=False, finish=False))
    assert result.intent == expected


def test_outstanding_counts_installments_only():
    # Sample record: installments ₹3,45,87,062.64 (amount + GST), receipts ₹3,67,78,733 → receipts are more, so ₹0.
    body = ask("What is my outstanding balance?")
    answer = body["answer"]
    assert answer.startswith("Your 6 installments total ₹3,45,87,062.64 (amount + GST) and your 6 receipts total "
                             "₹3,67,78,733.00.")
    assert "₹21,91,670.36 more than the installments total" in answer and "(₹0.00)" in answer
    assert "₹2,41,599.64" not in answer  # never full schedule (incl. other charges) − receipts
    assert "Status: Partial" in body["blocks"][0]["data"]["note"]


@pytest.mark.parametrize(
    "q,phrase",
    [
        ("Can I download my agreement?", "Documents such as the agreement were not included"),
        ("Do I have any maintenance records?", "No maintenance records"),
        ("Do I have any support tickets?", "No support-ticket records"),
    ],
)
def test_missing_information(q, phrase):
    body = ask(q)
    assert phrase in body["answer"]


def test_support_ticket_no_action_claim():
    assert "cannot create or update" in ask("Raise a complaint ticket for me")["answer"]


def test_sensitive_request_refused():
    body = ask("Tell me the customer's email and password")
    assert body["intent"] == I.SENSITIVE
    assert "@" not in body["answer"]


def test_unknown_question_without_llm_gives_guidance():
    body = ask("What's the weather tomorrow?")
    assert body["source"] == "assistant-guidance"


def test_receipts_answer_matches_record():
    body = ask("How many receipts are available?")
    if RECORD.receipts:
        assert f"{len(RECORD.receipts)} receipt" in body["answer"]
    else:
        assert "No receipt entries" in body["answer"]


# --- validation ---------------------------------------------------------------------

def test_message_length_limit():
    r = client.post("/api/chat", json={"message": "a" * 5000})
    assert r.status_code == 422
    assert "too long" in r.json()["detail"]


def test_blank_message_rejected():
    assert client.post("/api/chat", json={"message": "   "}).status_code == 422


def test_invalid_language_rejected():
    assert client.post("/api/chat", json={"message": "hi", "language": "fr"}).status_code == 422


# --- LLM guardrails -----------------------------------------------------------------

def test_llm_reply_with_invented_amount_is_rejected(monkeypatch):
    async def liar(*_a, **_k):
        return "Your next payment of ₹5,55,555 is due on 1 Jan 2027."

    monkeypatch.setattr(chat_service, "chat_completion", liar)
    body = ask("Tell me something interesting about my home")
    assert "5,55,555" not in body["answer"]
    assert body["source"] == "assistant-guidance"


def test_llm_balance_claim_is_rejected(monkeypatch):
    async def liar(*_a, **_k):
        return "Your outstanding balance is ₹3,22,64,051."

    monkeypatch.setattr(chat_service, "chat_completion", liar)
    assert ask("Tell me something about my home")["source"] == "assistant-guidance"


def test_llm_valid_reply_is_used(monkeypatch):
    async def honest(*_a, **_k):
        return "Your agreement value is ₹3,22,64,051 for Unit 43."

    monkeypatch.setattr(chat_service, "chat_completion", honest)
    body = ask("Tell me about my home")
    assert body["source"] == "ai-assisted-demo-data"


def test_romanized_rephrase_used_when_valid(monkeypatch):
    async def rephrase(*_a, **_k):
        return "Tumcha project RHYTHM II (NRD-29), Building Rhythm II, Unit 43 aahe."

    monkeypatch.setattr(chat_service, "chat_completion", rephrase)
    body = ask("Majha project konta aahe?")
    assert body["answer"].startswith("Tumcha project")
    assert body["source"] == "verified-demo-data"
    assert body["blocks"][0]["type"] == "property"


# --- explanation routing and prompt modes -------------------------------------------

@pytest.mark.parametrize("q,expected", [
    ("Can you explain what the agreement value means?", True),
    ("Is GST charged on stamp duty?", True),
    ("Why is club membership scheduled later?", True),
    ("What is TDS?", True),
    ("हप्ता म्हणजे काय, समजावून सांगा", True),
    ("What is my stamp duty?", False),
    ("What is the agreement value?", False),
    ("Show my receipts", False),
])
def test_is_explanatory(q, expected):
    assert chat_service.is_explanatory(q) is expected


def test_explanation_keeps_verified_card(monkeypatch):
    seen = {}

    async def explainer(messages, *_a, **_k):
        seen["system"] = messages[0]["content"]
        return "Agreement value is the base price of your plot: ₹3,22,64,051, before GST."

    monkeypatch.setattr(chat_service, "chat_completion", explainer)
    body = ask("Explain what my agreement value means")
    assert body["source"] == "ai-assisted-demo-data"
    assert body["blocks"] and body["blocks"][0]["type"] == "facts"
    assert "VERIFIED FACTS" in seen["system"] and "₹3,22,64,051" in seen["system"]


def test_explanation_falls_back_when_llm_fails():
    body = ask("Explain what my agreement value means")  # LLM stubbed as unavailable
    assert body["source"] == "verified-demo-data" and "₹3,22,64,051" in body["answer"]


def test_rephrase_prompt_has_no_record(monkeypatch):
    seen = {}

    async def rephrase(messages, *_a, **_k):
        seen["system"] = messages[0]["content"]
        return "Tumchya record madhye 6 receipts aahet, ekun ₹3,67,78,733."

    monkeypatch.setattr(chat_service, "chat_completion", rephrase)
    ask("Majhya receipt chi mahiti dya")
    assert "VERIFIED ANSWER" in seen["system"]
    assert "RECEIPTS (no|date" not in seen["system"] and "BOOKING BREAKUP" not in seen["system"]
