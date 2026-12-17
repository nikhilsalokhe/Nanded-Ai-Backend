"""Specific-retrieval and calculation tests: each question must return only what was asked,
with figures that match an independent calculation from the raw JSON."""
import json
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

import ai.chat_service as chat_service
from ai.llm_client import LLMUnavailable
from config import settings
from main import app

client = TestClient(app)
RAW = json.loads(settings.data_file.read_text(encoding="utf-8"))
D = lambda v: Decimal(str(v))  # noqa: E731


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    async def unavailable(*_a, **_k):
        raise LLMUnavailable("test")

    monkeypatch.setattr(chat_service, "chat_completion", unavailable)


def ask(message, language="auto"):
    r = client.post("/api/chat", json={"message": message, "language": language})
    assert r.status_code == 200, r.text
    return r.json()


def block_types(body):
    return [b["type"] for b in body["blocks"]]


def inr(v):
    from services.formatting import format_inr
    return format_inr(D(v))


# --- independent reference figures (computed here, not by the app) ---------------------
BREAKUP = {i["particular"]: D(i["amount"]) for i in RAW["booking_amount_breakup"]}
SCHED = RAW["payment_schedules"]
INST = [e for e in SCHED if e["entry_type"] == "installment"]
RECEIPTS = RAW["receipts"]
PAYABLE = sum(D(e["amount"]) + D(e["gst"]) for e in SCHED)
RECEIVED = sum(D(r["amount"]) for r in RECEIPTS)
TOTAL_GST = sum(v for k, v in BREAKUP.items() if k.lower().startswith("gst"))


def test_reference_figures():
    assert PAYABLE == Decimal("37020332.64") == sum(BREAKUP.values())  # schedule reconciles to breakup
    assert RECEIVED == Decimal("36778733")
    assert TOTAL_GST == Decimal("2467281.64")
    assert sum(D(e["percentage"]) for e in INST) == 100


# 1. Specific retrieval — only the requested item ------------------------------------

@pytest.mark.parametrize(
    "question,expected,forbidden",
    [
        ("What is my stamp duty?", inr(BREAKUP["Stamp-duty"]), ["Agreement Value", "Club"]),
        ("What is the GST on agreement value?", inr(BREAKUP["GST on Agreement Value"]), ["Stamp", "Club"]),
        ("What is the agreement value?", inr(BREAKUP["Agreement Value"]), ["Stamp"]),
        ("How much is the club membership?", inr(BREAKUP["Club Membership"] + BREAKUP["GST on Club Membership"]), ["Stamp"]),
        ("What is the one time maintenance charge?", inr(BREAKUP["One Time Maintenance"]), ["Stamp"]),
        ("Registration charges?", inr(BREAKUP["Registration Charges"]), ["Club"]),
        ("स्टॅम्प ड्युटी किती आहे?", inr(BREAKUP["Stamp-duty"]), ["Club"]),
        ("क्लब मेंबरशिप कितनी है?", inr(BREAKUP["Club Membership"]), ["Stamp"]),
    ],
)
def test_single_breakup_item(question, expected, forbidden):
    body = ask(question)
    assert body["intent"] == "breakup_item", body["intent"]
    assert expected in body["answer"]
    assert block_types(body) == ["facts"]  # not the full breakup table
    rows = json.dumps(body["blocks"], ensure_ascii=False)
    for word in forbidden:
        assert word not in rows


def test_two_items_and_their_sum():
    body = ask("What are the stamp duty and registration charges?")
    expected = BREAKUP["Stamp-duty"] + BREAKUP["Registration Charges"]
    assert inr(expected) in body["answer"]


def test_society_charges_grouped():
    body = ask("What are my society charges?")
    assert inr(Decimal("5600")) in body["answer"]


@pytest.mark.parametrize("question,field,value", [
    ("What is my unit number?", "Unit", "43"),
    ("Which building is mine?", "Building", "Rhythm II"),
    ("What is my booking date?", "Booking date", "12 Jun 2025"),
])
def test_single_property_field(question, field, value):
    body = ask(question)
    rows = body["blocks"][0]["data"]["rows"]
    assert len(rows) == 1 and rows[0]["label"] == field and rows[0]["value"] == value


# 2. Outstanding amount -------------------------------------------------------------

@pytest.mark.parametrize("q", [
    "What is my outstanding amount?", "How much is pending?", "How much do I still owe?",
    "What is the remaining amount?", "माझी थकबाकी किती आहे?", "मेरा बकाया कितना है?", "Mera baki amount kitna hai?",
])
def test_outstanding_amount(q):
    body = ask(q)
    assert body["intent"] == "outstanding_balance"
    # Counted on installments only: installments (amount + GST) − all receipts, never below zero.
    installments = sum(D(e["amount"]) + D(e["gst"]) for e in INST)
    assert RECEIVED > installments  # this record: receipts also paid other charges
    assert inr(PAYABLE - RECEIVED) not in body["answer"]  # full schedule incl. other charges is never used
    assert inr(installments) in body["answer"] and inr(RECEIVED - installments) in body["answer"]
    data = body["blocks"][0]["data"]
    assert data["status"] == "partial"
    rows = [r["value"] for r in data["rows"]]
    assert inr(RECEIVED) in rows[-2] and inr(0) in rows[-1]


def test_schedule_shows_gst_totals():
    body = ask("Show my payment schedule")
    totals = next(b for b in body["blocks"] if b["type"] == "payment_schedule")["data"]["totals"]
    inst_gst = sum(D(e["gst"]) for e in INST)
    charge_gst = sum(D(e["gst"]) for e in SCHED if e not in INST)
    assert totals["installments"]["gst_display"] == inr(inst_gst)
    assert totals["charges"]["gst_display"] == inr(charge_gst)
    assert totals["all"]["total_display"] == inr(PAYABLE)
    assert f"GST recorded: {inr(inst_gst)} on installments and {inr(charge_gst)} on other charges." in body["answer"]
    assert "no GST on the agreement-value installments" not in body["answer"]  # this record has installment GST


def test_paid_percentage():
    body = ask("What percentage have I paid?")
    pct = (RECEIVED / PAYABLE * 100).quantize(Decimal("0.01"))
    assert f"{pct}%" in body["answer"]  # 99.35%


# 3. Data processing: filtering receipts ----------------------------------------------

def _sum(pred):
    return sum((D(r["amount"]) for r in RECEIPTS if pred(r)), Decimal("0"))


@pytest.mark.parametrize("question,pred", [
    ("How much did I pay by cheque?", lambda r: r["payment_mode"] == "Cheque"),
    ("How much have I paid in July?", lambda r: "Jul" in r["receipt_date"]),
    ("Total of receipts in June 2026", lambda r: "Jun 2026" in r["receipt_date"]),
    ("Receipts on 20 Jul 2026", lambda r: r["receipt_date"] == "20 Jul 2026"),
    ("How much was paid through ICICI bank?", lambda r: r["bank_name"] == "ICICI Bank"),
    ("How much was paid by NEFT?", lambda r: r["payment_mode"] == "NEFT"),
    ("Show TDS adjustment receipts", lambda r: "TDS" in r["bank_name"]),
    ("How much have I paid for stamp duty?", lambda r: "Stamp Duty" in r["narration"]),
    ("जुलै मध्ये किती पावत्या आहेत?", lambda r: "Jul" in r["receipt_date"]),
    ("जुलाई में कितना भुगतान किया?", lambda r: "Jul" in r["receipt_date"]),
])
def test_filtered_receipt_totals(question, pred):
    body = ask(question)
    assert body["intent"] == "receipt_query", body["intent"]
    assert inr(_sum(pred)) in body["answer"], body["answer"]
    assert inr(RECEIVED) not in body["answer"] or _sum(pred) == RECEIVED


def test_july_is_not_all_receipts():
    body = ask("How much have I paid in July?")
    assert inr(Decimal("25385787")) in body["answer"]
    assert inr(RECEIVED) not in body["answer"]


def test_count_with_filter():
    body = ask("How many receipts were paid by cheque?")
    n = sum(1 for r in RECEIPTS if r["payment_mode"] == "Cheque")
    assert f"{n} receipt" in body["answer"]


@pytest.mark.parametrize("question,expected_no", [
    ("Show receipt 318900", "318900"),
    ("Which is my largest receipt?", max(RECEIPTS, key=lambda r: D(r["amount"]))["receipt_number"]),
    ("What is my smallest receipt?", min(RECEIPTS, key=lambda r: D(r["amount"]))["receipt_number"]),
    ("Show my first receipt", "317745"),
    ("Latest cheque receipt", "318984"),
])
def test_single_receipt(question, expected_no, ):
    body = ask(question)
    assert block_types(body) == ["receipt"]
    assert body["blocks"][0]["data"]["receipt_number"] == expected_no


def test_average_receipt():
    body = ask("What is the average receipt amount by cheque?")
    cheque = [D(r["amount"]) for r in RECEIPTS if r["payment_mode"] == "Cheque"]
    assert inr((sum(cheque) / len(cheque)).quantize(Decimal("0.01"))) in body["answer"]


def test_no_match_is_honest():
    body = ask("Receipts in March 2026")
    assert "No receipts" in body["answer"]


# 4. Schedule lookups and calculations -------------------------------------------------

@pytest.mark.parametrize("question,index", [
    ("What is the amount of the 3rd installment?", 2),
    ("Show the first installment", 0),
    ("Last installment amount", 5),
    ("installment 4", 3),
    ("How much is due at possession?", 5),
    ("How much is payable on water and drainage connection?", 4),
    ("तिसरा हप्ता किती आहे?", 2),
    ("दूसरी किस्त कितनी है?", 1),
])
def test_specific_installment(question, index):
    e = INST[index]
    body = ask(question)
    assert body["intent"] == "schedule_query", body["intent"]
    assert inr(D(e["amount"]) + D(e["gst"])) in body["answer"]
    assert block_types(body) == ["facts"]


def test_installment_out_of_range():
    assert "only 6" in ask("What is the 9th installment?")["answer"] or "6" in ask("installment 9")["answer"]


def test_installments_by_percentage():
    body = ask("Which installments are 8%?")
    assert "picket" in body["answer"].lower() and "water" in body["answer"].lower()


def test_installment_total_and_count():
    total = sum(D(e["amount"]) + D(e["gst"]) for e in INST)
    assert inr(total) in ask("What is the total of all installments?")["answer"]
    assert "6 agreement-value installments" in ask("How many installments do I have?")["answer"]


def test_charge_schedule_date():
    body = ask("When is club membership scheduled?")
    assert "Club Membership" in body["answer"] and "GST" in body["answer"]
    rows = {r["label"]: r["value"] for r in body["blocks"][0]["data"]["rows"]}
    assert rows["Schedule date"] == "28 Jul 2026" and rows["Due date"] == "Not available"


# 5. Breakup calculations -----------------------------------------------------------------

def test_total_gst():
    body = ask("What is the total GST?")
    assert inr(TOTAL_GST) in body["answer"]


def test_total_excluding_gst():
    body = ask("Total cost without GST?")
    assert inr(sum(BREAKUP.values()) - TOTAL_GST) in body["answer"]


def test_other_charges_total():
    body = ask("What are my other charges?")
    expected = sum(v for k, v in BREAKUP.items() if "Agreement Value" not in k)
    assert inr(expected) in body["answer"]


def test_total_cost():
    assert inr(sum(BREAKUP.values())) in ask("What is the total cost of my property?")["answer"]


# 6. General questions still get the full view ------------------------------------------

@pytest.mark.parametrize("question,block", [
    ("Show my booking amount breakup", "booking_breakup"),
    ("Explain my payment schedule", "payment_schedule"),
    ("Show all my receipts", "receipts"),
    ("Show my property details", "property"),
])
def test_general_questions_show_full_section(question, block):
    assert block_types(ask(question))[0] == block


# 7. LLM guardrail with the new balance rule ----------------------------------------------

def test_llm_may_not_state_an_unverified_balance(monkeypatch):
    async def ok(*_a, **_k):
        return "Your flat is in a lovely project."

    async def balance(*_a, **_k):
        return "Your outstanding balance is ₹2,41,599.64."

    monkeypatch.setattr(chat_service, "chat_completion", ok)
    assert ask("Tell me something about my home")["source"] == "ai-assisted-demo-data"
    monkeypatch.setattr(chat_service, "chat_completion", balance)  # not the engine's figure (₹0.00): rejected
    assert ask("Tell me something about my home")["source"] == "assistant-guidance"


@pytest.mark.parametrize("question,expected", [
    ("what's my stamp duty and gst on club", "₹14,87,900"),
    ("how much gst on infrastructure", "₹36,000"),
    ("what is due at booking?", "₹96,84,377.24"),
    ("how much tds was adjusted", "₹3,26,641"),
    ("do I owe anything", "no amount is outstanding on your installments"),
    ("which receipt was for stamp duty", "318900"),
    ("tell me the second receipt", "318817"),
    ("How many payments have I made?", "6 receipts"),
    ("Majha stamp duty kiti aahe", "₹14,51,900"),
    ("Mera teesri kist kitni hai", "₹96,84,377.24"),
])
def test_varied_phrasings(question, expected):
    assert expected in ask(question)["answer"]


def test_charges_without_gst():
    body = ask("Which of my charges have no GST?")
    no_gst = [k for k in BREAKUP if not k.lower().startswith("gst") and f"GST on {k}" not in BREAKUP]
    assert body["intent"] == "breakup_calculation"
    for name in no_gst:
        assert name in body["answer"]
    assert "Club Membership" not in body["answer"]


def test_unlinked_charge_payment_status_not_claimed():
    body = ask("Has my club membership been paid?")
    assert "cannot be confirmed" in body["answer"]
