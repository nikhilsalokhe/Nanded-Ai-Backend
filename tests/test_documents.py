"""Receipt and demand-note PDFs: chat intent, download blocks, and the rendered documents."""
import io
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader

import ai.chat_service as chat_service
from ai import intents as I
from ai.groq_client import LLMUnavailable
from main import app
from services import customer_service
from services.pdf_service import amount_in_words, demand_figures
from services.models import Demand

client = TestClient(app)
RECORD = customer_service.load_record()

DEMAND = {
    "demand_number": "1",
    "ref_no": "156241",
    "demand_date": "31-Dec-2024",
    "milestone": "After execution of the Agreement.",
    "agreement_date": "30 Dec 2024",
    "particulars": "Construction of Complex Installment - After execution of the Agreement.. (SAC Code - 995414)",
    "basic_cost": 2018532,
    "land_value_deduction": 672843,
    "cgst_rate": 3.75,
    "sgst_rate": 3.75,
    "part_payment": 432140,
    "previous_balance_unit": 0.30,
    "previous_balance_tax": 0.70,
    "payee_name": "NANDED CITY DEVELOPMENT & CONSTRUCTION CO LTD - PROJECT TEST",
    "bank_account": {
        "account_number": "000111222333",
        "ifsc_code": "TEST0000001",
        "account_type": "CURRENT",
        "bank_name_branch": "TEST BANK, PUNE",
        "beneficiary_name": "NANDED CITY DEVELOPMENT & CONSTRUCTION CO LTD PROJECT TEST",
    },
}


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    async def unavailable(*_a, **_k):
        raise LLMUnavailable("test")

    monkeypatch.setattr(chat_service, "chat_completion", unavailable)


@pytest.fixture
def with_demand(monkeypatch):
    monkeypatch.setattr(RECORD, "demands", [DEMAND])


def ask(message, language="auto"):
    r = client.post("/api/chat", json={"message": message, "language": language})
    assert r.status_code == 200, r.text
    return r.json()


def pdf_text(content: bytes) -> str:
    text = " ".join(page.extract_text() for page in PdfReader(io.BytesIO(content)).pages)
    return " ".join(text.split())  # wrapped lines -> single spaces


def items(body):
    docs = [b for b in body["blocks"] if b["type"] == "documents"]
    return docs[0]["data"]["items"] if docs else []


# --- intent ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "q,intent",
    [
        ("I want the pdf of my receipt", I.RECEIPT_PDF),
        ("Download receipt 318900", I.RECEIPT_PDF),
        ("Give me a copy of my latest receipt", I.RECEIPT_PDF),
        ("माझ्या पावतीची PDF द्या", I.RECEIPT_PDF),
        ("मेरी रसीद डाउनलोड करनी है", I.RECEIPT_PDF),
        ("Majhi pavti pdf pahije", I.RECEIPT_PDF),
        ("I want pdf of my demand", I.DEMAND_PDF),
        ("Send me my demand letter", I.DEMAND_PDF),
        ("डिमांड नोट PDF हवी आहे", I.DEMAND_PDF),
        ("Show my receipts", I.RECEIPTS),
        ("Can I download my agreement?", I.DOCUMENTS),
    ],
)
def test_pdf_intents(q, intent):
    assert I.detect_intent(q) == intent


# --- receipts ----------------------------------------------------------------------


def test_receipt_pdf_by_number():
    body = ask("Please give me the PDF of receipt 318900")
    assert body["intent"] == I.RECEIPT_PDF
    [item] = items(body)
    assert item["number"] == "318900"
    assert item["url"] == "/api/documents/receipts/318900.pdf"


def test_latest_receipt_pdf():
    [item] = items(ask("pdf of my latest receipt"))
    assert item["number"] == "318984"


def test_receipt_pdf_lists_all_when_unspecified():
    found = items(ask("I want pdf for my receipt"))
    assert len(found) == len(RECORD.receipts)
    assert found[0]["number"] == "318984"  # newest first


def test_unknown_receipt_number_lists_available():
    body = ask("pdf of receipt 999999")
    assert "999999" in body["answer"]
    assert len(items(body)) == len(RECORD.receipts)


def test_receipt_pdf_marathi():
    body = ask("माझ्या शेवटच्या पावतीची PDF द्या")
    assert body["language"] == "mr"
    assert items(body)[0]["number"] == "318984"


def test_receipt_pdf_download_matches_format():
    r = client.get("/api/documents/receipts/318900.pdf")
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/pdf"
    assert r.headers["content-disposition"] == 'inline; filename="Receipt-318900.pdf"'
    saved = client.get("/api/documents/receipts/318900.pdf?download=1")
    assert saved.headers["content-disposition"] == 'attachment; filename="Receipt-318900.pdf"'
    assert saved.content[:5] == b"%PDF-"
    text = pdf_text(r.content)
    for expected in (
        "PAYMENT RECEIPT",
        "Receipt No: 318900",
        "Demo Customer",
        "43, RHYTHM II (NRD-29)",
        "20 Jul 2026",
        "Receipt Amount : 1481900",
        "Payment Mode : NEFT",
        "Transfer Date : 20 Jul 2026",
        "UTR No : eSBTR",
        "Stamp Duty & Registration Charges Received",
        "This receipt is only for reference.",
    ):
        assert expected in text, expected
    assert len(PdfReader(io.BytesIO(r.content)).pages) == 1


@pytest.mark.parametrize("path", ["/api/documents/receipts/000000.pdf", "/api/documents/receipts/..%2Fmain.py"])
def test_receipt_pdf_not_found(path):
    assert client.get(path).status_code == 404


# --- demands -----------------------------------------------------------------------


def test_demo_record_sample_demand():
    body = ask("I want pdf of my demand note")
    assert body["intent"] == I.DEMAND_PDF
    [item] = items(body)
    assert item["url"] == "/api/documents/demands/900001.pdf"
    assert "sample (dummy) data" in body["answer"]
    text = pdf_text(client.get(item["url"]).content)
    for expected in (
        "DEMAND NOTE - 1", "RefNo : DN/ 900001", "Plot 43", "RHYTHM II (NRD-29)", "9,033,934.00",
        "Add - CGST @ 3.6 %", "325,221.62", "650,443.24", "9,684,377.24",
        "Ninety-six Lac Eighty-four Thousand Three Hundred Seventy-seven and Twenty-four Paise Only",
        "SAMPLE DATA - for demonstration only",
    ):
        assert expected in text, expected
    assert "Less : Value of land" not in text  # no land deduction on this entry


def test_demand_history_offers_download():
    body = ask("Show my demand history")
    assert body["intent"] == I.DEMANDS
    assert items(body)[0]["number"] == "1"


def test_no_demands(monkeypatch):
    monkeypatch.setattr(RECORD, "demands", [])
    body = ask("I want pdf of my demand note")
    assert body["intent"] == I.DEMAND_PDF
    assert "no demand notes" in body["answer"]
    assert items(body) == []
    assert client.get("/api/documents/demands/1.pdf").status_code == 404


def test_demand_figures_match_printed_note():
    f = demand_figures(Demand.model_validate(DEMAND))
    assert f["taxable"] == Decimal("1345689")
    assert f["cgst"] == f["sgst"] == Decimal("50463")
    assert f["tax"] == Decimal("100926")
    assert f["total_after_tax"] == Decimal("2119458")
    assert f["current_due"] == Decimal("1687318")
    assert f["total_payable"] == Decimal("1687319.00")


@pytest.mark.parametrize(
    "value,words",
    [
        (1687319, "Sixteen Lac Eighty-seven Thousand Three Hundred Nineteen Only"),
        (36778733, "Three Crore Sixty-seven Lac Seventy-eight Thousand Seven Hundred Thirty-three Only"),
        (100000, "One Lac Only"),
        (1770, "One Thousand Seven Hundred Seventy Only"),
    ],
)
def test_amount_in_words(value, words):
    assert amount_in_words(Decimal(value)) == words


def test_demand_pdf_chat_and_download(with_demand):
    [item] = items(ask("Send me my demand letter"))
    assert item["url"] == "/api/documents/demands/156241.pdf"
    assert item["amount_display"] == "₹16,87,319"

    r = client.get(item["url"])
    assert r.status_code == 200
    text = pdf_text(r.content)
    for expected in (
        "DEMAND NOTE - 1",
        "RefNo : DN/ 156241",
        "Payment towards your Apartment 43",
        "RHYTHM II (NRD-29)",
        "31-Dec-2024",
        "Payment Milestone : After execution of the Agreement.",
        "Dear Demo Customer",
        "agreement dated 30-December-2024",
        "2,018,532.00",
        "672,843.00",
        "1,345,689.00",
        "Add - CGST @ 3.75 %",
        "50,463.00",
        "100,926.00",
        "2,119,458.00",
        "432,140.00",
        "1,687,318.00",
        "Total Amount Payable",
        "1,687,319.00",
        "Sixteen Lac Eighty-seven Thousand Three Hundred Nineteen Only",
        "TEST0000001",
        "FIFTEEN days from",
        "31/12/2024",
        "clause no. 5.1",
        "For Nanded City Development And Construction Company Ltd.",
        "Encl: Architect Certificate",
    ):
        assert expected in text, expected


def test_demand_pdf_by_note_number(with_demand):
    [item] = items(ask("pdf of demand note 1"))
    assert item["number"] == "1"
