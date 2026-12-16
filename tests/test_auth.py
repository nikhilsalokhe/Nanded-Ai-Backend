"""Login (property → OTP → session), validation, limits and customer isolation."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from config import settings
from main import app
from tests.mongo_fixtures import PROJECT, ROW_HOUSES

pytestmark = pytest.mark.real_auth

def set_setting(name, value):
    """Settings is a frozen dataclass shared by every module; patch the attribute in place."""
    old = getattr(settings, name)
    object.__setattr__(settings, name, value)
    _restore.append((name, old))


_restore: list = []


@pytest.fixture(autouse=True)
def _restore_settings():
    yield
    while _restore:
        name, old = _restore.pop()
        object.__setattr__(settings, name, old)


PROPERTY = {"project": PROJECT, "building": "A", "floor": "01st Floor", "unit": "A-101"}


def new_client() -> TestClient:
    return TestClient(app)


def sign_in(c: TestClient, **prop) -> dict:
    r = c.post("/api/auth/verify-property", json={**PROPERTY, **prop})
    assert r.status_code == 200, r.text
    r = c.post("/api/auth/verify-otp", json={"otp": settings.demo_otp})
    assert r.status_code == 200, r.text
    return r.json()


# --- dropdown values come from the collection -------------------------------------


def test_dropdowns_from_database():
    c = new_client()
    assert c.get("/api/auth/projects").json() == {"projects": [PROJECT, ROW_HOUSES]}
    assert c.get("/api/auth/buildings", params={"project": PROJECT}).json() == {"buildings": ["A"]}
    assert c.get("/api/auth/floors", params={"project": PROJECT, "building": "A"}).json() == {
        "floors": ["01st Floor", "02nd Floor"], "floor_required": True, "has_units_without_floor": False}
    assert c.get("/api/auth/units", params={"project": PROJECT, "building": "A", "floor": "02nd Floor"}).json() == {
        "units": ["A-201", "A-202"]}
    assert c.get("/api/auth/buildings", params={"project": "Nope"}).json() == {"buildings": []}


@pytest.mark.parametrize("bad", [{"project": "Other"}, {"building": "Z"}, {"floor": "09th Floor"}, {"unit": "A-999"},
                                 {"unit": "A-201"}])  # A-201 exists, but not on the 1st floor
def test_invalid_selection_rejected(bad):
    r = new_client().post("/api/auth/verify-property", json={**PROPERTY, **bad})
    assert r.status_code == 422


# --- OTP -----------------------------------------------------------------------


def test_verify_property_masks_contact_and_shows_demo_otp():
    r = new_client().post("/api/auth/verify-property", json=PROPERTY)
    body = r.json()
    assert body["status"] == "otp_sent"
    assert body["masked_mobile"].endswith("0001") and "9000000001" not in r.text
    assert body["masked_email"].startswith("u") and "user5001@" not in r.text
    assert body["demo_mode"] is True and body["demo_otp"] == settings.demo_otp
    assert "Alice" not in r.text  # the name is shown only after OTP verification
    assert "nc_login" in r.cookies
    assert "httponly" in r.headers["set-cookie"].lower()
    assert "samesite=lax" in r.headers["set-cookie"].lower()


def test_wrong_otp_then_correct(mongo):
    c = new_client()
    c.post("/api/auth/verify-property", json=PROPERTY)
    r = c.post("/api/auth/verify-otp", json={"otp": "0000"})
    assert r.status_code == 401 and "attempts left" in r.json()["detail"]
    assert c.get("/api/auth/me").status_code == 401
    r = c.post("/api/auth/verify-otp", json={"otp": settings.demo_otp})
    assert r.status_code == 200
    assert r.json()["customer"]["customer_name"] == "Alice Test"
    me = c.get("/api/auth/me").json()
    assert me["customer"]["unit_name"] == "A-101"
    # the OTP itself is never stored
    stored = list(mongo[settings.mongodb_database][settings.sessions_collection].find())
    assert settings.demo_otp not in str(stored)


def test_otp_attempt_limit():
    c = new_client()
    c.post("/api/auth/verify-property", json=PROPERTY)
    for _ in range(settings.otp_max_attempts - 1):
        assert c.post("/api/auth/verify-otp", json={"otp": "9999"}).status_code == 401
    assert c.post("/api/auth/verify-otp", json={"otp": "9999"}).status_code == 429
    # the challenge is gone: even the right code no longer works
    assert c.post("/api/auth/verify-otp", json={"otp": settings.demo_otp}).status_code == 401


def test_otp_without_challenge():
    assert new_client().post("/api/auth/verify-otp", json={"otp": settings.demo_otp}).status_code == 401


def test_resend_cooldown(monkeypatch):
    c = new_client()
    c.post("/api/auth/verify-property", json=PROPERTY)
    r = c.post("/api/auth/resend-otp")
    assert r.status_code == 429 and "seconds" in r.json()["detail"]
    set_setting("otp_resend_seconds", 0)
    assert c.post("/api/auth/resend-otp").status_code == 200


def test_demo_otp_refused_outside_demo_mode(monkeypatch):
    set_setting("demo_mode", False)
    r = new_client().post("/api/auth/verify-property", json=PROPERTY)
    assert r.status_code == 503
    assert settings.demo_otp not in r.text


def test_shared_unit_needs_extra_detail():
    c = new_client()
    prop = {"floor": "02nd Floor", "unit": "A-202"}
    r = c.post("/api/auth/verify-property", json={**PROPERTY, **prop})
    assert r.json()["status"] == "needs_verification"
    assert "nc_login" not in r.cookies
    assert c.post("/api/auth/verify-property", json={**PROPERTY, **prop, "mobile_last4": "1234"}).status_code == 401
    body = sign_in(c, **prop, mobile_last4="0005")
    assert body["customer"]["customer_name"] == "Eve Test"


def test_auth_rate_limit(monkeypatch):
    set_setting("auth_rate_limit_per_minute", 3)
    c = new_client()
    codes = [c.post("/api/auth/verify-property", json=PROPERTY).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]


# --- session --------------------------------------------------------------------


@pytest.mark.parametrize("path", ["/api/auth/me", "/api/customer/profile", "/api/customer/receipts",
                                  "/api/customer/payment-schedule", "/api/customer/booking-breakup",
                                  "/api/customer/documents", "/api/conversations", "/api/receipts/500101/download"])
def test_customer_endpoints_need_session(path):
    assert new_client().get(path).status_code == 401


def test_chat_needs_session():
    assert new_client().post("/api/chat", json={"message": "hi"}).status_code == 401


def test_forged_cookie_rejected():
    c = new_client()
    c.cookies.set("nc_session", "made-up-token")
    assert c.get("/api/auth/me").status_code == 401


def test_logout_ends_session():
    c = new_client()
    sign_in(c)
    assert c.get("/api/auth/me").status_code == 200
    token = c.cookies.get("nc_session")
    assert c.post("/api/auth/logout").status_code == 200
    assert c.get("/api/auth/me").status_code == 401
    c.cookies.set("nc_session", token)  # replaying the old token does not work either
    assert c.get("/api/auth/me").status_code == 401


def test_profile_has_no_private_fields():
    c = new_client()
    sign_in(c)
    text = c.get("/api/customer/profile").text + c.get("/api/customer/receipts").text + c.get("/api/auth/me").text
    for secret in ("secret-pass", "secret-user", "SECRET-CHQ", "9000000001", "user5001@example.com"):
        assert secret not in text


def test_data_comes_from_signed_in_customer():
    c = new_client()
    sign_in(c)
    receipts = c.get("/api/customer/receipts").json()["receipts"]
    assert {r["receipt_number"] for r in receipts} == {"500101", "500102", "500103"}
    answer = c.post("/api/chat", json={"message": "Show my latest receipt"}).json()
    assert answer["blocks"][0]["data"]["receipt_number"] == "500103"


# --- isolation between customers ---------------------------------------------------


def test_cannot_download_another_customers_receipt():
    alice, bob = new_client(), new_client()
    sign_in(alice)
    sign_in(bob, unit="A-102")
    assert alice.get("/api/receipts/500101/download").status_code == 200
    assert bob.get("/api/receipts/500101/download").status_code == 404
    assert bob.get("/api/receipts/500201/download").status_code == 200


def test_cannot_read_another_customers_conversation():
    alice, bob = new_client(), new_client()
    sign_in(alice)
    sign_in(bob, unit="A-102")
    conv = alice.post("/api/chat", json={"message": "Show my latest receipt"}).json()["conversation_id"]
    assert bob.get(f"/api/conversations/{conv}").status_code == 404
    assert bob.delete(f"/api/conversations/{conv}").status_code == 404
    assert bob.post("/api/chat", json={"message": "download it", "conversation_id": conv}).status_code == 404
    assert bob.get("/api/conversations").json() == {"conversations": []}
    assert alice.get(f"/api/conversations/{conv}").status_code == 200


def test_frontend_cannot_choose_customer():
    """Extra ids in the body or query are ignored; the session decides."""
    bob = new_client()
    sign_in(bob, unit="A-102")
    r = bob.post("/api/chat", json={"message": "Show my latest receipt", "sale_id": 5001, "customer_id": 5002})
    assert r.json()["blocks"][0]["data"]["receipt_number"] == "500203"
    assert bob.get("/api/customer/receipts", params={"sale_id": 5001}).json()["receipts"][0]["receipt_number"].startswith("5002")


def test_customer_collection_is_read_only(mongo):
    before = list(mongo[settings.mongodb_database][settings.mongodb_collection].find())
    c = new_client()
    sign_in(c)
    c.post("/api/chat", json={"message": "Show my receipts"})
    c.post("/api/auth/logout")
    after = list(mongo[settings.mongodb_database][settings.mongodb_collection].find())
    assert before == after
    from database import mongodb
    assert not hasattr(mongodb.customers(), "update_one")
    assert not hasattr(mongodb.customers(), "delete_many")


def test_health_reports_mongo_without_uri():
    r = new_client().get("/api/health")
    body = r.json()
    assert body["mongodb"]["connected"] is True
    assert body["mongodb"]["customer_records"] == 8
    assert settings.mongodb_uri not in r.text and "mongodb://" not in r.text


# --- projects without floors (e.g. RHYTHM row houses) ----------------------------------

ROW = {"project": ROW_HOUSES, "building": "Row Houses"}


def test_project_without_floors_skips_floor_step():
    c = new_client()
    assert c.get("/api/auth/buildings", params={"project": ROW_HOUSES}).json() == {"buildings": ["Row Houses"]}
    assert c.get("/api/auth/floors", params=ROW).json() == {
        "floors": [], "floor_required": False, "has_units_without_floor": True}
    # units are listed without a floor, in natural number order
    assert c.get("/api/auth/units", params=ROW).json() == {"units": ["1", "2", "10"]}
    assert c.get("/api/auth/units", params={**ROW, "floor": ""}).json() == {"units": ["1", "2", "10"]}


def test_sign_in_without_floor():
    c = new_client()
    r = c.post("/api/auth/verify-property", json={**ROW, "unit": "10"})  # no floor field at all
    assert r.status_code == 200 and r.json()["status"] == "otp_sent"
    assert c.post("/api/auth/verify-otp", json={"otp": settings.demo_otp}).json()["customer"]["customer_name"] == "Sita Test"
    me = c.get("/api/auth/me").json()["customer"]
    assert me["unit_name"] == "10" and me["floor_name"] == ""
    receipts = c.get("/api/customer/receipts").json()["receipts"]
    assert {x["receipt_number"] for x in receipts} == {"600201", "600202", "600203"}


def test_floor_rules_for_row_houses():
    c = new_client()
    # a floor that does not exist in that project is rejected
    assert c.post("/api/auth/verify-property", json={**ROW, "floor": "01st Floor", "unit": "2"}).status_code == 422
    # a floored project still needs its floor
    assert c.post("/api/auth/verify-property",
                  json={"project": PROJECT, "building": "A", "unit": "A-101"}).status_code == 422
    # unit from another project is rejected
    assert c.post("/api/auth/verify-property", json={**ROW, "unit": "A-101"}).status_code == 422


# --- sign in with project + typed unit number ---------------------------------------


def test_sign_in_with_project_and_unit_only():
    c = new_client()
    # Case, spaces and dashes in the typed unit number are ignored.
    r = c.post("/api/auth/verify-property", json={"project": PROJECT, "unit": " a 101 "})
    assert r.status_code == 200, r.text
    assert r.json()["property"]["unit"] == "A-101"
    assert c.post("/api/auth/verify-otp", json={"otp": settings.demo_otp}).status_code == 200


def test_unknown_typed_unit_rejected():
    r = new_client().post("/api/auth/verify-property", json={"project": PROJECT, "unit": "Z-999"})
    assert r.status_code == 404


def test_typed_shared_unit_needs_extra_detail():
    c = new_client()
    r = c.post("/api/auth/verify-property", json={"project": PROJECT, "unit": "A-202"})
    assert r.json()["status"] == "needs_verification"
    r = c.post("/api/auth/verify-property", json={"project": PROJECT, "unit": "A-202", "mobile_last4": "0005"})
    assert r.status_code == 200, r.text
