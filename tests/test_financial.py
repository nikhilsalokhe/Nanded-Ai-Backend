"""Financial calculation engine: Decimal arithmetic from the signed-in customer's record, a status on every result,
the outstanding amount counted on installments only, and the spec's ten questions in English, Marathi and Hindi."""
from __future__ import annotations

from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

import ai.chat_service as chat_service
from ai import intents as I
from ai.llm_client import LLMUnavailable
from main import app
from security.session import CustomerSession, require_customer
from services import financial_engine as fe
from services import mongo_adapter
from services.customer_service import reset_record, use_record
from tests.mongo_fixtures import customer_doc
from tests.test_demand_dates import DEMANDS

client = TestClient(app)
RECORD = mongo_adapter.to_record(customer_doc(7101, "A-701", "07th Floor", "9000000071", demands=DEMANDS))
PAID = "₹6,50,000.00"  # receipts 710101 + 710102 + 710103
INSTALLMENTS = "₹10,50,000.00"  # 4 agreement-value installments, amount + GST
OUTSTANDING = "₹4,00,000.00"  # installments − receipts (other charges not included)


@pytest.fixture(autouse=True)
def signed_in(monkeypatch):
    async def down(*_a, **_k):
        raise LLMUnavailable("test")

    monkeypatch.setattr(chat_service, "chat_completion", down)

    async def customer() -> CustomerSession:
        use_record(RECORD)
        return CustomerSession(session_id="t", sale_id=7101, record=RECORD)

    app.dependency_overrides[require_customer] = customer
    yield
    app.dependency_overrides.pop(require_customer, None)


@pytest.fixture
def record():
    token = use_record(RECORD)
    yield RECORD
    reset_record(token)


def ask(message, conversation_id=None):
    body = {"message": message, **({"conversation_id": conversation_id} if conversation_id else {})}
    r = client.post("/api/chat", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def facts(r):
    return [b["data"] for b in r["blocks"] if b["type"] == "facts"]


# --- engine -----------------------------------------------------------------------------

def test_receipt_total_is_decimal_and_partial_without_status(record):
    calc = fe.calculate_total_receipts()
    assert calc.value == Decimal("650000") and isinstance(calc.value, Decimal)
    assert calc.status == fe.PARTIAL and "receipt_status_unverified" in calc.warnings
    assert sorted(l.ref for l in calc.lines if l.key == "receipt") == ["710101", "710102", "710103"]


def test_cancelled_and_repeated_receipts_are_excluded(record):
    first = record.receipts[0]
    receipts = [first, first.model_copy(), first.model_copy(update={"receipt_number": "X1", "status": "Cancelled"})]
    calc = fe.calculate_total_receipts(receipts=receipts)
    assert calc.value == first.amount


def test_outstanding_counts_installments_only(record):
    calc = fe.calculate_outstanding_balance()
    assert calc.status == fe.PARTIAL and calc.value == Decimal("400000")
    assert calc.extra["installments"] == Decimal("1050000") and calc.extra["excess"] is None
    assert {"other_charges_excluded", "no_payment_allocation", "receipt_status_unverified"} <= set(calc.warnings)


def test_outstanding_is_zero_when_receipts_exceed_installments(record):
    paid = fe.calculate_total_receipts().value
    entries = [e for e in RECORD.payment_schedules if e.is_installment]
    small = RECORD.model_copy(update={"payment_schedules": entries[:1]})
    token = use_record(small)
    try:
        calc = fe.calculate_outstanding_balance()
    finally:
        reset_record(token)
    first = (entries[0].amount or 0) + (entries[0].gst or 0)
    assert first < paid
    assert calc.value == 0 and calc.extra["excess"] == paid - first
    assert "receipts_exceed_installments" in calc.warnings


def test_next_due_is_first_installment_not_covered_by_receipts(record):
    calc = fe.calculate_next_due()
    entries = [e for e in RECORD.payment_schedules if e.is_installment]
    paid = fe.calculate_total_receipts().value
    running, expected = Decimal(0), None
    for n, e in enumerate(entries, 1):
        running += (e.amount or 0) + (e.gst or 0)
        if running > paid:
            expected = (n, e, running - paid)
            break
    n, entry, remaining = expected
    assert calc.status == fe.PARTIAL and calc.extra["number"] == n and calc.extra["entry"] is entry
    assert calc.value == min(remaining, (entry.amount or 0) + (entry.gst or 0))


def test_next_due_without_receipts_is_the_first_installment(record):
    token = use_record(RECORD.model_copy(update={"receipts": []}))
    try:
        calc = fe.calculate_next_due()
    finally:
        reset_record(token)
    first = [e for e in RECORD.payment_schedules if e.is_installment][0]
    assert calc.extra["number"] == 1 and calc.value == (first.amount or 0) + (first.gst or 0)
    assert "no_receipts_counted_as_unpaid" in calc.warnings


def test_outstanding_unavailable_without_receipts(record):
    token = use_record(RECORD.model_copy(update={"receipts": []}))
    try:
        calc = fe.calculate_outstanding_balance()
    finally:
        reset_record(token)
    assert calc.status == fe.UNAVAILABLE and calc.value is None and "no_receipts" in calc.warnings


def test_gst_needs_a_rate(record):
    assert fe.calculate_gst(Decimal("100000"), None).status == fe.UNAVAILABLE
    assert fe.calculate_gst(Decimal("100000"), Decimal("18")).value == Decimal("18000.00")


def test_revised_demand_letters_are_not_double_counted(record):
    calc = fe.calculate_demand_total()
    numbers = [l.ref for l in calc.lines if l.key == "demand"]
    assert len(numbers) == len(set(numbers))


# --- the spec's ten questions --------------------------------------------------------------

QUESTIONS = {
    "en": ["What is my total booking amount?", "How much have I paid so far?", "What is my outstanding amount?",
           "Calculate my total receipt amount.", "What percentage of my payable amount have I paid?",
           "Show my demand amount for January 2023.", "Calculate the total of my latest three receipts.",
           "Compare my booking amount and total paid amount.",
           "Give me my booking amount, paid amount, outstanding amount, and payment percentage in one answer.",
           "If my financial records are incomplete, explain why you cannot calculate the exact outstanding amount."],
    "mr": ["माझी एकूण बुकिंग रक्कम किती आहे?", "मी आतापर्यंत किती पैसे भरले आहेत?", "माझी थकबाकी रक्कम किती आहे?",
           "माझ्या सर्व पावत्यांची एकूण रक्कम काढा.", "माझ्या एकूण देय रकमेपैकी मी किती टक्के भरले आहेत?",
           "जानेवारी 2023 मधील माझी डिमांड रक्कम दाखवा.", "माझ्या नवीनतम तीन पावत्यांची एकूण रक्कम काढा.",
           "माझी बुकिंग रक्कम आणि एकूण भरलेली रक्कम यांची तुलना करा.",
           "माझी बुकिंग रक्कम, भरलेली रक्कम, थकबाकी रक्कम आणि पेमेंटची टक्केवारी एकाच उत्तरात द्या.",
           "माझ्या आर्थिक नोंदी अपूर्ण असतील तर नेमकी थकबाकी रक्कम का काढता येत नाही ते समजावून सांगा."],
    "hi": ["मेरी कुल बुकिंग राशि कितनी है?", "मैंने अब तक कितना भुगतान किया है?", "मेरी बकाया राशि कितनी है?",
           "मेरी सभी रसीदों की कुल राशि की गणना कीजिए।", "मेरी कुल देय राशि का कितना प्रतिशत मैंने भुगतान किया है?",
           "जनवरी 2023 की मेरी डिमांड राशि दिखाइए।", "मेरी तीन सबसे नई रसीदों का कुल योग बताइए।",
           "मेरी बुकिंग राशि और कुल भुगतान राशि की तुलना कीजिए।",
           "मेरी बुकिंग राशि, भुगतान राशि, बकाया राशि और भुगतान प्रतिशत एक ही उत्तर में दीजिए।",
           "अगर मेरे वित्तीय रिकॉर्ड अधूरे हैं, तो बताइए कि आप सही बकाया राशि की गणना क्यों नहीं कर सकते।"],
}
CASES = [(lang, n, q) for lang, qs in QUESTIONS.items() for n, q in enumerate(qs, 1)]


@pytest.mark.parametrize("lang,n,question", CASES, ids=[f"{l}-{n}" for l, n, _ in CASES])
def test_spec_questions(lang, n, question):
    r = ask(question)
    answer = r["answer"]
    assert r["language"] == lang
    if n == 1:
        assert r["intent"] == I.BOOKING_AMOUNT and "₹20,00,000.00" in answer
    elif n in (2, 4):
        assert r["intent"] == I.RECEIPT_TOTAL and PAID in answer
        assert facts(r)[0]["status"] == "partial"
    elif n in (3, 10):
        assert r["intent"] == I.BALANCE and OUTSTANDING in answer and INSTALLMENTS in answer
        assert facts(r)[0]["status"] == "partial"
    elif n == 5:
        assert r["intent"] == I.PAID_PERCENT and "%" in answer
    elif n == 6:
        # two letters in January 2023 (05 Jan, 27 Jan), each ₹1,00,000 + 5% GST: the answer says it is a sum
        assert r["intent"] == I.DEMAND_TOTAL and "₹2,10,000.00" in answer
    elif n == 7:
        assert "₹6,50,000.00" in answer and all(x in answer for x in ("710101", "710102", "710103"))
    elif n == 8:
        assert r["intent"] == I.COMPARE and "₹20,00,000.00" in answer and PAID in answer
    elif n == 9:
        parts = [s for s in answer.split("\n\n") if s.startswith("**")]
        assert len(parts) == 4, answer
        assert "₹20,00,000.00" in parts[0] and PAID in parts[1]
        assert OUTSTANDING in parts[2] and "%" in parts[3]
        assert [d["status"] for d in facts(r)][2] == "partial"


def test_amounts_use_indian_format_with_paise():
    assert "₹20,00,000.00" in ask("What is my total booking amount?")["answer"]


def test_follow_up_chain_recomputes_and_shows_details():
    r = ask("What is my total paid amount?")
    cid = r["conversation_id"]
    assert PAID in r["answer"]
    r = ask("What about my outstanding amount?", cid)
    assert r["intent"] == I.BALANCE and OUTSTANDING in r["answer"]
    r = ask("What percentage have I paid?", cid)
    assert r["intent"] == I.PAID_PERCENT
    r = ask("Show me the calculation details.", cid)
    assert r["intent"] == I.CALC_DETAILS
    assert "÷" in r["answer"] and "Formula:" in r["answer"] and PAID in r["answer"]


def test_details_without_a_previous_calculation_asks_which():
    r = ask("Show me the calculation details.")
    assert r["intent"] == I.CALC_DETAILS and "₹" not in r["answer"]


def test_gst_on_agreement_value_needs_the_rate_from_the_customer():
    r = ask("Calculate 18% GST on my agreement value")
    assert r["intent"] == I.PERCENT_CALC and "18.00%" in r["answer"]
    r = ask("How much GST will I pay on my agreement value?")
    assert "18%" not in r["answer"]  # no rate is assumed


def test_schedule_amount_due_in_a_period_never_claims_paid_installments():
    r = ask("How much is due in 2024 as per my payment schedule?")
    assert r["intent"] == I.SCHEDULE_CALC and facts(r)[0]["status"]
    assert "Which installments are paid cannot be determined" in r["answer"]
    assert "overdue" not in r["answer"].lower()
