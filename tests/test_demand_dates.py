"""Demand letters by date: every date format and language, one letter (not the list), letters sharing a date,
no match, and never another customer's letter."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import ai.chat_service as chat_service
from ai import intents as I
from ai.llm_client import LLMUnavailable
from config import settings
from main import app
from security.session import CustomerSession, require_customer
from services import mongo_adapter
from services.customer_service import use_record
from services.date_query import parse_date_query
from tests.mongo_fixtures import PROJECT, customer_doc

client = TestClient(app)


def _demand(no, when, remarks, amount=100000.0):
    return {"Demand_No": no, "Demand_Date": when, "Due_Date": when, "Amount": amount, "GST": amount * 0.05,
            "Remarks": remarks, "Payment_Schedule_No": 1, "Payment_Schedule_Date": when, "FileId": 1,
            "Demand_Letter_File_Path": None}


DEMANDS = [
    _demand("700101", "05 Jan 2023", "On completion of Plinth of the building"),
    _demand("700102", "27 Jan 2023", "On completion of 1st slab of the building"),
    _demand("700103", "23 Aug 2023", "Before execution of Agreement"),
    _demand("700104", "23 Aug 2023", "On completion of 14th slab of the building in which the said Apartment Unit is located"),
    _demand("700105", "23 Aug 2023", "On completion of the lifts of the building in which the said Apartment Unit is located"),
    _demand("700106", "", "On completion of the Sanitary fittings"),
]


@pytest.fixture(autouse=True)
def customer(monkeypatch):
    async def down(*_a, **_k):
        raise LLMUnavailable("test")

    monkeypatch.setattr(chat_service, "chat_completion", down)
    record = mongo_adapter.to_record(customer_doc(7001, "A-701", "07th Floor", "9000000071", demands=DEMANDS))

    async def signed_in() -> CustomerSession:
        use_record(record)
        return CustomerSession(session_id="t", sale_id=7001, record=record)

    app.dependency_overrides[require_customer] = signed_in
    yield
    app.dependency_overrides.pop(require_customer, None)


def ask(message, language="auto"):
    r = client.post("/api/chat", json={"message": message, "language": language})
    assert r.status_code == 200, r.text
    return r.json()


def documents(r):
    return [b for b in r["blocks"] if b["type"] == "documents"][0]["data"]["items"] if any(
        b["type"] == "documents" for b in r["blocks"]) else []


@pytest.mark.parametrize("text,expected", [
    ("demand letter dated 5 January 2023", (5, 1, 2023)),
    ("05-01-2023", (5, 1, 2023)),
    ("05/01/2023", (5, 1, 2023)),
    ("2023-01-05", (5, 1, 2023)),
    ("5 Jan 2023", (5, 1, 2023)),
    ("January 5, 2023", (5, 1, 2023)),
    ("मला ५ जानेवारी २०२३ चे पत्र", (5, 1, 2023)),
    ("जनवरी 2023 का", (None, 1, 2023)),
    ("Mala janevari 2023 chi demand note dya", (None, 1, 2023)),
    ("demand letters from 2023", (None, None, 2023)),
    ("ऑगस्टचे डिमांड लेटर", (None, 8, None)),
    ("01/25/2023", (25, 1, 2023)),
])
def test_date_formats(text, expected):
    d = parse_date_query(text)
    assert (d.day, d.month, d.year) == expected


@pytest.mark.parametrize("text", ["give me my demand letter", "may I see my demand letter", "31/02/2023", "demand note 2"])
def test_no_false_dates(text):
    assert parse_date_query(text) is None


@pytest.mark.parametrize("question", [
    "Give me my demand letter dated 5 January 2023.",
    "Show me the demand letter generated on 05/01/2023.",
    "Send the demand letter of 2023-01-05",
    "5 Jan 2023 demand note pdf",
    "मला 5 जानेवारी 2023 चे डिमांड लेटर पाहिजे.",
    "Mala 5 January 2023 che demand letter pahije.",
    "मुझे 05-01-2023 का डिमांड लेटर चाहिए",
])
def test_exact_letter_for_a_date(question):
    r = ask(question)
    assert r["intent"] == I.DEMAND_PDF
    items = documents(r)
    assert [i["ref_no"] for i in items] == ["700101"]  # that one letter, not all six
    assert items[0]["url"].endswith("/download")


def test_month_returns_only_that_months_letters():
    r = ask("I want to download my January 2023 demand letter.")
    assert sorted(i["ref_no"] for i in documents(r)) == ["700101", "700102"]
    r = ask("जनवरी 2023 का मेरा डिमांड लेटर दिखाओ।")
    assert r["language"] == "hi"
    assert sorted(i["ref_no"] for i in documents(r)) == ["700101", "700102"]


def test_same_date_lists_that_dates_letters_and_narrows_by_stage():
    r = ask("demand letter dated 23/08/2023")
    assert sorted(i["ref_no"] for i in documents(r)) == ["700103", "700104", "700105"]
    assert "3 demand letters dated 23 Aug 2023" in r["answer"]
    assert [i["ref_no"] for i in documents(ask("demand letter dated 23 Aug 2023 for the 14th slab"))] == ["700104"]
    assert [i["ref_no"] for i in documents(ask("23 ऑगस्ट 2023 चे लिफ्टचे डिमांड लेटर"))] == ["700105"]
    assert [i["ref_no"] for i in documents(ask("23 August 2023 agreement demand letter"))] == ["700103"]


def test_no_letter_on_that_date_says_so_and_offers_no_documents():
    r = ask("Give me my demand letter dated 5 March 2023")
    assert documents(r) == []
    assert "couldn't find a demand letter dated 5 Mar 2023" in r["answer"]
    assert "5 Jan 2023" in r["answer"] and "23 Aug 2023" in r["answer"]  # the dates that do exist
    assert "1 demand letter(s) in your record have no date" in r["answer"]
    r = ask("मला 5 मार्च 2023 चे डिमांड लेटर पाहिजे")
    assert "सापडले नाही" in r["answer"] and documents(r) == []


def test_undated_demand_word_with_date_goes_to_the_letter():
    r = ask("जानेवारी 2023 च्या मागण्या दाखवा")
    assert r["intent"] == I.DEMAND_PDF
    assert sorted(i["ref_no"] for i in documents(r)) == ["700101", "700102"]


def test_without_a_date_behaviour_is_unchanged():
    r = ask("Show all my demand letters")
    assert len(documents(r)) == 6


def test_planner_rewrite_date_does_not_override_the_typed_one(monkeypatch):
    from ai import understanding

    async def plan(*_a, **_k):
        return '{"intent": "demand_pdf", "query": "Give me the demand letter dated May 1, 2023", "language": "en"}'

    monkeypatch.setattr(understanding, "_complete_override", plan)
    r = ask("Show me the demand letter generated on 05/01/2023")
    assert [i["ref_no"] for i in documents(r)] == ["700101"]  # 5 January, as typed (day first)


@pytest.mark.real_auth
def test_only_the_signed_in_customers_letter():
    app.dependency_overrides.pop(require_customer, None)
    c = TestClient(app)
    c.post("/api/auth/verify-property", json={"project": PROJECT, "building": "A", "floor": "01st Floor", "unit": "A-101"})
    assert c.post("/api/auth/verify-otp", json={"otp": settings.demo_otp}).status_code == 200
    r = c.post("/api/chat", json={"message": "demand letter dated 01/02/2024"}).json()
    assert [i["ref_no"] for i in documents(r)] == ["50019"]  # A-102 has a letter on the same date: 50029
    assert c.get("/api/demands/50019/download").status_code == 200
    assert c.get("/api/demands/50029/download").status_code == 404
