import json
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient

from config import settings
from main import app
from services import customer_service, payment_service, receipt_service
from services.formatting import format_date, format_inr

client = TestClient(app)
RECORD = customer_service.load_record()
RAW = json.loads(settings.data_file.read_text(encoding="utf-8"))

SCHEDULE_PENDING = pytest.mark.skipif(
    not RECORD.payment_schedules, reason="payment_schedules not yet added to customer_demo.json"
)
RECEIPTS_PENDING = pytest.mark.skipif(not RECORD.receipts, reason="receipts not yet added to customer_demo.json")

EXPECTED_BREAKUP = {
    "Agreement Value": "32264051",
    "GST on Agreement Value": "2323011.64",
    "Business Support Services": "1500",
    "GST on Business Support Services": "270",
    "Club Membership": "200000",
    "GST on Club Membership": "36000",
    "For Formation and registration of the Bungalow Owners Co-operative Society.": "5000",
    "For share money, application entrance fee of the Bungalow Owners Co- operative Society.": "600",
    "Infrastructure Cost": "200000",
    "GST on Infrastructure Cost": "36000",
    "One Time Maintenance": "400000",
    "GST on One Time Maintenance": "72000",
    "Registration Charges": "30000",
    "Stamp-duty": "1451900",
}


# --- customer -------------------------------------------------------------------

def test_demo_customer_loads():
    c = customer_service.get_customer_details()
    assert c["customer_name"] == "Demo Customer"
    assert c["project_name"] == "RHYTHM II (NRD-29)"
    assert c["building_name"] == "Rhythm II"
    assert c["unit_name"] == "43"
    assert c["booking_date"] == "12 Jun 2025"


def test_demo_summary_endpoint():
    r = client.get("/api/customer/profile")
    assert r.status_code == 200
    body = r.json()
    assert body["customer"]["unit_name"] == "43"
    assert body["receipt_count"] == len(RECORD.receipts)
    assert body["payment_schedule_count"] == len(RECORD.payment_schedules)
    assert body["demand_count"] == 1  # one SAMPLE demand note (dummy data)


def test_health_endpoint_does_not_leak_key():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["project"] == "Nanded City AI"
    assert set(body) == {"status", "project", "llm_configured", "llm_provider", "model", "free_model_only", "mongodb",
                         "demo_mode"}
    assert "mongodb://" not in r.text
    for key in (settings.groq_api_key, settings.openrouter_api_key):
        if key:
            assert key not in r.text


def test_sanitizer_removes_personal_data():
    dirty = {
        "customer": {
            "customer_name": "Real Person",
            "mobile": "9876543210",
            "email": "x@y.com",
            "password": "secret",
            "_id": "abc",
            "customer_id": "C-1",
            "project_name": "P",
        },
        "receipts": [{"receipt_number": "R1", "amount": 10, "narration": "paid by 9876543210 / a@b.in"}],
    }
    clean = customer_service.sanitize(dirty)
    assert set(clean["customer"]) == {"customer_name", "project_name"}
    assert "9876543210" not in json.dumps(clean)
    assert "a@b.in" not in json.dumps(clean)
    assert clean["receipts"][0]["receipt_number"] == "R1"


def test_no_personal_data_in_api_responses():
    text = client.get("/api/customer/profile").text + client.get("/api/customer/receipts").text
    for needle in ("password", "mobile", "email", "_id"):
        assert needle not in text.lower()


# --- formatting -----------------------------------------------------------------

@pytest.mark.parametrize(
    "value,expected",
    [(32264051, "₹3,22,64,051.00"), (Decimal("2323011.64"), "₹23,23,011.64"), (1770, "₹1,770.00"), (600, "₹600.00"),
     (Decimal("37020332.64"), "₹3,70,20,332.64"), (36778733, "₹3,67,78,733.00")],
)
def test_indian_currency_format(value, expected):
    assert format_inr(value) == expected


def test_multilingual_dates():
    assert format_date("2026-07-22", "en") == "22 Jul 2026"
    assert format_date("2026-07-22", "hi") == "22 जुलाई 2026"
    assert format_date("2026-07-22", "mr") == "22 जुलै 2026"
    assert format_date("", "en") is None


# --- booking breakup --------------------------------------------------------------

def test_booking_breakup_matches_json():
    items = {i.particular: str(i.amount) for i in RECORD.booking_amount_breakup}
    assert items == EXPECTED_BREAKUP
    raw = {i["particular"]: str(Decimal(str(i["amount"]))) for i in RAW["booking_amount_breakup"]}
    assert raw == EXPECTED_BREAKUP


def test_booking_breakup_component_sum():
    assert payment_service.get_booking_breakup_total() == Decimal("37020332.64")
    b = payment_service.get_booking_breakup()
    assert b["total_display"] == "₹3,70,20,332.64"
    assert b["total_label"] == "sum_of_listed_components"


# --- payment schedule -------------------------------------------------------------

def test_schedule_never_fabricates_due_dates():
    s = payment_service.get_payment_schedule()
    for entry, raw in zip(s["entries"], RAW["payment_schedules"]):
        if not str(raw.get("due_date") or "").strip():
            assert entry["due_date"] is None
        if not str(raw.get("demand_date") or "").strip():
            assert entry["demand_date"] is None


@SCHEDULE_PENDING
def test_fifteen_schedule_entries():
    assert payment_service.get_payment_schedule()["count"] == 15


@SCHEDULE_PENDING
def test_schedule_structure():
    s = payment_service.get_payment_schedule()
    assert s["installment_count"] == 6 and s["charge_count"] == 9
    installments = [e for e in s["entries"] if e["kind"] == "installment"]
    assert sum(int(e["percentage"].rstrip("%")) for e in installments) == 100
    assert installments[0]["title"] == "Booking/Application"
    assert installments[0]["amount_display"] == "₹90,33,934.00"
    assert installments[0]["gst_display"] == "₹6,50,443.24"
    assert all(e["percentage"] is None for e in s["entries"] if e["kind"] == "charge")
    # Blank schedule dates stay blank; nothing is inferred.
    assert installments[3]["schedule_date"] is None


@SCHEDULE_PENDING
def test_supplied_due_and_demand_dates_are_blank():
    assert payment_service.get_confirmed_due_dates() == []
    assert all(e["demand_date"] is None for e in payment_service.get_payment_schedule()["entries"])


# --- receipts ---------------------------------------------------------------------

def test_receipt_total_equals_sum_of_records():
    expected = sum((Decimal(str(r["amount"])) for r in RAW["receipts"]), Decimal("0"))
    assert receipt_service.get_receipt_total() == expected


@RECEIPTS_PENDING
def test_six_receipts():
    assert receipt_service.get_receipt_count() == 6


@RECEIPTS_PENDING
def test_receipt_total_value():
    assert receipt_service.get_receipt_total() == Decimal("36778733")
    assert receipt_service.get_receipt_summary()["total_display"] == "₹3,67,78,733.00"


@RECEIPTS_PENDING
def test_latest_receipt():
    latest = receipt_service.get_latest_receipt("en")
    assert latest["amount_display"] == "₹1,770.00"
    assert latest["receipt_date"] == "22 Jul 2026"


def test_import_script_strips_personal_data():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from sanitize_record import convert

    raw = {
        "_id": "x1", "SaleId": 1, "ProjectName": "P", "BuildingName": "B", "UnitName": "9",
        "CustomerName": "Real Name",
        "CustomerDetails": {
            "CustomerId": 7, "UnitId": 8, "CustomerName": "Real Name", "UserName": "u", "Password": "p@ss",
            "MobileNo": "9876543210", "Email": "a@b.com", "Booked_On": "1 Jan 2026",
            "booking_amount_breakup": [{"Id": 0, "Amount_Title": "Agreement Value", "Amount_Value": 10, "SaleId": 0}],
            "payment_schdules": [{"Schedule_Desc": "Agreement Value", "PaymentScheduleNo": 555, "Percent": 100,
                                  "Amount": 10, "Remarks": "On booking", "GST": 1, "Payment_Schedule_Date": "",
                                  "Due_Date": "", "Demand_Date": ""}],
            "receipts": [{"Receipt_No": "R1", "Receipt_Date": "1 Jan 2026", "Payment_Instrument": "Cheque",
                          "Cheque_no": "065452", "Bank_Name": "Bank", "Amount": 10, "Narration": "Advance"}],
        },
    }
    out = convert(raw)
    text = json.dumps(out)
    for secret in ("Real Name", "p@ss", "9876543210", "a@b.com", "065452", "555", "x1"):
        assert secret not in text
    assert out["customer"]["customer_name"] == "Demo Customer"
    assert out["payment_schedules"][0]["milestone"] == "On booking"
    assert out["receipts"][0]["receipt_number"] == "R1"
