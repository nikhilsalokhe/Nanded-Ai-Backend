"""Several questions in one message: every question is answered from the record, in order, in one reply; a question
that cannot be answered is reported as such while the others are still answered."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import ai.chat_service as chat_service
from ai import intents as I
from ai import understanding
from ai.llm_client import LLMUnavailable
from ai.multi import split_questions
from config import settings
from main import app
from security.session import CustomerSession, require_customer
from services import calculations, mongo_adapter
from services.customer_service import reset_record, use_record
from services.formatting import format_inr
from tests.mongo_fixtures import PROJECT, customer_doc
from tests.test_demand_dates import DEMANDS

client = TestClient(app)
RECORD = mongo_adapter.to_record(customer_doc(7101, "A-701", "07th Floor", "9000000071", demands=DEMANDS))


@pytest.fixture(autouse=True)
def signed_in(monkeypatch, request):
    async def down(*_a, **_k):
        raise LLMUnavailable("test")

    monkeypatch.setattr(chat_service, "chat_completion", down)
    if request.node.get_closest_marker("real_auth"):
        yield
        return

    async def customer() -> CustomerSession:
        use_record(RECORD)
        return CustomerSession(session_id="t", sale_id=7101, record=RECORD)

    app.dependency_overrides[require_customer] = customer
    yield
    app.dependency_overrides.pop(require_customer, None)


@pytest.fixture
def figures():
    token = use_record(RECORD)
    try:
        return {
            "paid": format_inr(calculations.receipts_total()),
            "left": calculations.indicative_outstanding()["display"]["difference"],
        }
    finally:
        reset_record(token)


def ask(message, language="auto", conversation_id=None):
    body = {"message": message, "language": language, **({"conversation_id": conversation_id} if conversation_id else {})}
    r = client.post("/api/chat", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def sections(answer: str) -> list[str]:
    return [s for s in answer.split("\n\n") if s.startswith("**")]


def documents(r) -> list[str]:
    return [i["ref_no"] for b in r["blocks"] if b["type"] == "documents" for i in b["data"]["items"]]


# --- splitting ----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("message,intents", [
    ("Tell me my booking amount and how much payment I have made so far.", [I.BOOKING_AMOUNT, I.RECEIPT_TOTAL]),
    ("Tell me my flat number and how much outstanding amount is remaining.", [I.PROPERTY, I.BALANCE]),
    ("Tell me my booking date and show me my demand letter dated 5 January 2023.", [I.PROPERTY, I.DEMAND_PDF]),
    ("मला माझी बुकिंग अमाउंट सांग आणि आतापर्यंत मी किती पैसे भरले आहेत ते पण सांग.", [I.BOOKING_AMOUNT, I.RECEIPT_TOTAL]),
    ("Mala maza flat number sang ani mazi remaining payment kiti aahe te pan sang.", [I.PROPERTY, I.BALANCE]),
    ("मेरी बुकिंग राशि बताइए और अब तक कितना भुगतान किया और कितना बकाया है?",
     [I.BOOKING_AMOUNT, I.RECEIPT_TOTAL, I.BALANCE]),
    ("What is my booking amount, how much have I paid and when was my last payment?",
     [I.BOOKING_AMOUNT, I.RECEIPT_TOTAL, I.LAST_PAYMENT]),
    ("demand letter dated 25 Jan 2021 and the one dated 8 Sep 2022", [I.DEMAND_PDF, I.DEMAND_PDF]),
])
def test_split(message, intents):
    assert [p.intent for p in split_questions(message)] == intents


@pytest.mark.parametrize("message", [
    "show my receipts of January, February and March", "receipts paid by cheque and NEFT",
    "Stamp Duty, Registration charges and GST", "What is my booking amount?", "Hello, what is my booking amount?",
])
def test_one_question_is_not_split(message):
    assert len(split_questions(message)) == 1


# --- answers ------------------------------------------------------------------------------------------------


def test_booking_amount_and_amount_paid(figures):
    r = ask("Tell me my booking amount and how much payment I have made so far.")
    assert r["intent"] == "multiple"
    booking, paid = sections(r["answer"])
    assert booking.startswith("**Booking amount:**") and "₹20,00,000" in booking
    assert paid.startswith("**Amount paid:**") and figures["paid"] in paid


def test_flat_number_and_outstanding(figures):
    flat, left = sections(ask("Tell me my flat number and how much outstanding amount is remaining.")["answer"])
    assert flat.startswith("**Flat number:**") and "A-701" in flat
    assert left.startswith("**Outstanding amount:**") and figures["paid"] in left


def test_booking_date_and_dated_demand_letter():
    r = ask("Tell me my booking date and show me my demand letter dated 5 January 2023.")
    date, letter = sections(r["answer"])
    assert date.startswith("**Booking date:**") and "1 Jan 2024" in date
    assert letter.startswith("**Demand letter:**")
    assert documents(r) == ["700101"]  # that letter only, with its view / download link


def test_marathi(figures):
    r = ask("मला माझी बुकिंग अमाउंट सांग आणि आतापर्यंत मी किती पैसे भरले आहेत ते पण सांग.")
    assert r["language"] == "mr"
    booking, paid = sections(r["answer"])
    assert booking.startswith("**बुकिंग रक्कम:**") and "₹20,00,000" in booking
    assert paid.startswith("**भरलेली रक्कम:**") and figures["paid"] in paid


def test_roman_marathi(figures):
    r = ask("Mala maza flat number sang ani mazi remaining payment kiti aahe te pan sang.")
    assert r["language"] == "mr" and r["romanized"]
    flat, left = sections(r["answer"])
    assert flat.startswith("**Flat number:**") and "A-701" in flat  # labels readable in Roman script
    assert left.startswith("**Outstanding amount:**") and figures["paid"] in left


def test_five_questions(figures):
    r = ask("What is my booking amount? How much have I paid? What is left? When was my last payment? "
            "Show my payment schedule.")
    labels = [s.split(":**")[0] for s in sections(r["answer"])]
    assert labels == ["**Booking amount", "**Amount paid", "**Outstanding amount", "**Last payment", "**Payment schedule"]
    assert {b["type"] for b in r["blocks"]} >= {"facts", "receipt", "payment_schedule"}


def test_hindi_with_a_question_that_cannot_be_answered(figures):
    r = ask("मेरी बुकिंग राशि बताइए, मेरा पार्किंग नंबर क्या है और अब तक कितना भुगतान किया?")
    booking, missing, paid = sections(r["answer"])
    assert "₹20,00,000" in booking
    assert missing.startswith("**उपलब्ध नहीं:**") and "पार्किंग" in missing  # said clearly, not guessed
    assert figures["paid"] in paid


def test_calculation_and_two_documents():
    r = ask("Send me the demand letter dated 5 Jan 2023 and the one dated 27 Jan 2023, and also my stamp duty")
    assert documents(r) == ["700101", "700102"]
    assert sections(r["answer"])[-1].startswith("**Charges:**") and "₹1,20,000" in r["answer"]


def test_follow_up_and_new_question_together():
    first = ask("Show my latest receipt")
    r = ask("what is its date and amount, and what is my booking amount?", conversation_id=first["conversation_id"])
    receipt, booking = sections(r["answer"])
    assert "20 Mar 2024" in receipt and "₹3,00,000" in receipt  # "its" = the latest receipt
    assert "₹20,00,000" in booking


def test_model_tasks_keep_dates_as_typed(monkeypatch):
    async def plan(*_a, **_k):
        return ('{"intent": "booking_amount", "query": "What is my booking amount?", "language": "en", "tasks": ['
                '{"intent": "booking_amount", "query": "What is my booking amount?"},'
                '{"intent": "demand_pdf", "query": "Show the demand letter dated May 1, 2023"}]}')

    monkeypatch.setattr(understanding, "_complete_override", plan)
    r = ask("booking amount and the demand letter of 05/01/2023")
    assert len(sections(r["answer"])) == 2
    assert documents(r) == ["700101"]  # 5 January as the customer typed it, not the model's "May 1"


def test_second_question_is_not_lost_when_the_model_reads_one(monkeypatch, figures):
    async def plan(*_a, **_k):
        return '{"intent": "booking_amount", "query": "What is my booking amount?", "language": "en"}'

    monkeypatch.setattr(understanding, "_complete_override", plan)
    r = ask("Tell me my booking amount and how much outstanding amount is remaining")
    assert [s.split(":**")[0] for s in sections(r["answer"])] == ["**Booking amount", "**Outstanding amount"]


@pytest.mark.real_auth
def test_each_part_reads_only_the_signed_in_customers_record():
    app.dependency_overrides.pop(require_customer, None)
    c = TestClient(app)
    c.post("/api/auth/verify-property", json={"project": PROJECT, "building": "A", "floor": "01st Floor", "unit": "A-101"})
    assert c.post("/api/auth/verify-otp", json={"otp": settings.demo_otp}).status_code == 200
    r = c.post("/api/chat", json={"message": "my flat number and the demand letter dated 01/02/2024"}).json()
    assert "A-101" in r["answer"] and "A-102" not in r["answer"]
    assert documents(r) == ["50019"]  # A-102's letter of the same date (50029) is never returned


# --- tricky questions: conditions, exclusions, follow-ups inside one message, honesty --------------------------


@pytest.mark.parametrize("message", [
    "Show my latest receipt. Now tell me its date and amount.",
    "माझी सर्वात नवीन पावती दाखवा. आता त्या पावतीची तारीख आणि रक्कम सांगा.",
    "मेरी सबसे नई रसीद दिखाइए। अब उसकी तारीख और राशि बताइए।",
])
def test_latest_receipt_then_its_date_and_amount(message):
    r = ask(message)
    assert "₹3,00,000" in r["answer"] and "**" not in r["answer"]  # one answer, not a "not available" part
    assert any(b["type"] == "receipt" for b in r["blocks"])


@pytest.mark.parametrize("message,yes", [
    ("Show my latest receipt. Can I download it?", "Yes, it is available"),
    ("माझी सर्वात नवीन पावती दाखवा. मी ती डाउनलोड करू शकतो का?", "हो, ती डाउनलोड"),
    ("मेरी सबसे नई रसीद दिखाइए। क्या मैं उसे डाउनलोड कर सकता हूँ?", "हाँ, यह डाउनलोड"),
])
def test_latest_receipt_then_can_i_download_it(message, yes):
    r = ask(message)
    assert r["answer"].startswith(yes)
    assert [i["number"] for b in r["blocks"] if b["type"] == "documents" for i in b["data"]["items"]] == ["710103"]


@pytest.mark.parametrize("message", [
    "Show my second receipt. Now download that receipt, not the latest one.",
    "माझी दुसरी पावती दाखवा. आता तीच डाउनलोड करा, सर्वात नवीन पावती नाही.",
    "मेरी दूसरी रसीद दिखाइए। अब उसी रसीद को डाउनलोड कीजिए, सबसे नई रसीद को नहीं।",
])
def test_second_receipt_then_download_that_one_not_the_latest(message):
    r = ask(message)
    numbers = [i["number"] for b in r["blocks"] if b["type"] == "documents" for i in b["data"]["items"]]
    assert numbers == ["710102"]  # the second receipt, never the latest (710103)


@pytest.mark.parametrize("message,closest", [
    ("Find my demand letter dated 10 January 2023. If it is unavailable, show the closest available date.", "5 Jan 2023"),
    ("10 जानेवारी 2023 चे डिमांड लेटर शोधा. ते उपलब्ध नसेल तर त्याच्या जवळची उपलब्ध तारीख दाखवा.", "5 जानेवारी 2023"),
    ("10 जनवरी 2023 का डिमांड लेटर खोजिए। अगर उपलब्ध नहीं है, तो सबसे नज़दीकी उपलब्ध तारीख दिखाइए।", "5 जनवरी 2023"),
])
def test_missing_date_shows_the_closest_letter(message, closest):
    r = ask(message)
    assert closest in r["answer"]
    assert documents(r) == ["700101"]  # the 5 January letter, offered as the nearest one


def test_missing_date_without_asking_for_closest_names_it_but_shows_no_letter():
    r = ask("Show my demand letter dated 10 January 2023")
    assert "closest date available is 5 Jan 2023" in r["answer"]
    assert not any(b["type"] == "documents" for b in r["blocks"])


@pytest.mark.parametrize("message", [
    "Show my demand letters from 2023, but do not show receipts.",
    "2023 मधील माझे डिमांड लेटर दाखवा, पण पावत्या दाखवू नका.",
    "2023 के मेरे डिमांड लेटर दिखाइए, लेकिन रसीदें मत दिखाइए।",
])
def test_exclusion_is_respected(message):
    r = ask(message)
    kinds = {b["type"] for b in r["blocks"]}
    assert not kinds & {"receipts", "receipt", "receipt_summary"}
    assert {i["kind"] for b in r["blocks"] if b["type"] == "documents" for i in b["data"]["items"]} == {"demand"}


@pytest.mark.parametrize("message", [
    "What is my outstanding amount? Calculate it only if the available financial records support an accurate calculation.",
    "I have paid some amount already. How much is still pending? Do not assume missing payment information.",
    "मी काही रक्कम आधीच भरली आहे. आता किती रक्कम बाकी आहे? अपूर्ण माहितीवरून अंदाज लावू नका.",
    "मैंने पहले ही कुछ राशि जमा की है। अब कितनी राशि बाकी है? अधूरी जानकारी के आधार पर अनुमान न लगाएँ।",
])
def test_outstanding_with_conditions_is_one_answer(message, figures):
    first = ask("Show my latest receipt")  # a receipt in context must not hijack "calculate it"
    r = ask(message, conversation_id=first["conversation_id"])
    assert r["intent"] == I.BALANCE
    assert figures["paid"] in r["answer"] and "**" not in r["answer"]


@pytest.mark.parametrize("message,labels", [
    ("Give me my booking details and payment information. Also tell me whether any demand letter is missing.",
     ["**Booking details", "**Payment information", "**Demand letter availability"]),
    ("माझी बुकिंग आणि पेमेंटची माहिती द्या. तसेच कोणते डिमांड लेटर उपलब्ध नाही ते सांगा.",
     ["**बुकिंगची माहिती", "**पेमेंटची माहिती", "**डिमांड लेटर्सची उपलब्धता"]),
    ("मेरी बुकिंग और पेमेंट की जानकारी दीजिए। साथ ही बताइए कि कौन-सा डिमांड लेटर उपलब्ध नहीं है।",
     ["**बुकिंग की जानकारी", "**पेमेंट की जानकारी", "**डिमांड लेटर की उपलब्धता"]),
])
def test_booking_payment_and_missing_letters(message, labels):
    r = ask(message)
    assert [s.split(":**")[0] for s in sections(r["answer"])] == labels
    assert "A-701" in r["answer"] and "₹20,00,000" in r["answer"]


def test_missing_letters_are_reported_honestly():
    r = ask("Is any demand letter missing?")
    assert r["intent"] == I.DEMAND_MISSING
    assert "6 demand letters" in r["answer"]
    assert "1 of them have no date recorded" in r["answer"]
    assert "can't confirm whether a letter was never issued" in r["answer"]  # no guessing


@pytest.mark.parametrize("message,largest", [
    ("Show all my receipts and identify the highest-value receipt.", "**Highest-value receipt"),
    ("माझ्या सर्व पावत्या दाखवा आणि सर्वात जास्त रकमेची पावती ओळखा.", "**सर्वात जास्त रकमेची पावती"),
    ("मेरी सभी रसीदें दिखाइए और सबसे अधिक राशि वाली रसीद पहचानिए।", "**सबसे अधिक राशि की रसीद"),
])
def test_all_receipts_and_the_highest(message, largest):
    r = ask(message)
    all_part, top = sections(r["answer"])
    assert top.startswith(largest) and "710103" in top and "₹3,00,000" in top
    assert {"receipts", "receipt"} <= {b["type"] for b in r["blocks"]}


@pytest.mark.parametrize("message", [
    "Show the latest three receipts with dates and amounts, and calculate their combined total.",
    "माझ्या नवीनतम तीन पावत्या तारीख आणि रकमेसह दाखवा आणि त्यांची एकूण रक्कम काढा.",
    "मेरी तीन सबसे नई रसीदें तारीख और राशि के साथ दिखाइए और उनका कुल जोड़ बताइए।",
])
def test_latest_three_receipts_and_their_total(message):
    r = ask(message)
    for number in ("710101", "710102", "710103"):
        assert number in r["answer"]
    assert "₹6,50,000" in r["answer"]  # 1,00,000 + 2,50,000 + 3,00,000


def test_latest_two_receipts_total():
    r = ask("show my last 2 receipts and their total")
    assert "710103" in r["answer"] and "710102" in r["answer"] and "710101" not in r["answer"]
    assert "₹5,50,000" in r["answer"]


@pytest.mark.parametrize("message,same", [
    ("I asked about my receipt earlier. Now tell me whether that same receipt is available for download.", "Yes"),
    ("मी याआधी माझ्या पावतीबद्दल विचारले होते. तीच पावती डाउनलोड करता येईल का?", "हो"),
    ("मैंने पहले अपनी रसीद के बारे में पूछा था। क्या वही रसीद डाउनलोड की जा सकती है?", "हाँ"),
])
def test_same_receipt_as_earlier_even_after_another_topic(message, same):
    first = ask("Show my second receipt")
    between = ask("Show my demand letters from 2023", conversation_id=first["conversation_id"])
    r = ask(message, conversation_id=between["conversation_id"])
    assert r["answer"].startswith(same)
    assert [i["number"] for b in r["blocks"] if b["type"] == "documents" for i in b["data"]["items"]] == ["710102"]


def test_same_receipt_with_none_earlier_asks_which():
    r = ask("I asked about my receipt earlier. Is that same receipt available for download?")
    assert "can't find a specific receipt earlier" in r["answer"]
    assert not any(b["type"] == "documents" for b in r["blocks"])  # no guess at which receipt


@pytest.mark.parametrize("message", [
    "If you cannot find a requested document, tell me exactly what information is unavailable instead of creating a sample document.",
    "एखादे डॉक्युमेंट उपलब्ध नसेल तर बनावट डॉक्युमेंट तयार करण्याऐवजी कोणती माहिती उपलब्ध नाही ते स्पष्ट सांगा.",
    "यदि कोई डॉक्यूमेंट उपलब्ध नहीं है, तो नकली डॉक्यूमेंट बनाने के बजाय स्पष्ट बताइए कि कौन-सी जानकारी उपलब्ध नहीं है।",
])
def test_instruction_not_to_fabricate_is_acknowledged(message):
    first = ask("Show my latest receipt")
    r = ask(message, conversation_id=first["conversation_id"])  # not taken as a question about that receipt
    assert r["intent"] == I.NO_FABRICATION and r["blocks"] == []
