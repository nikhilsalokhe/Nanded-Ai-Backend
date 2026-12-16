"""Multi-step customer login: project → building → floor → unit → verify → OTP."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field

from config import settings
from security import otp, session
from security.session import CustomerSession, require_customer
from services import mongo_adapter, property_service

router = APIRouter(prefix="/api/auth", tags=["auth"])



def _name():  # a fresh Query per parameter (FastAPI must not share one between parameters)
    return Query(..., min_length=1, max_length=200)


@router.get("/projects")
def projects() -> dict:
    return {"projects": property_service.projects()}


@router.get("/buildings")
def buildings(project: str = _name()) -> dict:
    return {"buildings": property_service.buildings(project)}


@router.get("/floors")
def floors(project: str = _name(), building: str = _name()) -> dict:
    """`floors` lists the named floors. Projects without floors (e.g. row houses) return an empty list and
    `floor_required: false`: the unit list is then fetched without a floor."""
    names = property_service.floors(project, building)
    without = property_service.has_units_without_floor(project, building)
    return {"floors": names, "floor_required": bool(names) and not without, "has_units_without_floor": without}


@router.get("/units")
def units(project: str = _name(), building: str = _name(),
          floor: str = Query(property_service.NO_FLOOR, max_length=200)) -> dict:
    """Units on `floor`; omit `floor` (or send it empty) for units with no floor recorded."""
    return {"units": property_service.units(project, building, floor.strip())}


class PropertySelection(BaseModel):
    model_config = {"str_strip_whitespace": True}

    project: str = Field(min_length=1, max_length=200)
    # Omit building (and floor) to sign in with project + typed unit number only.
    building: Optional[str] = Field(default=None, min_length=1, max_length=200)
    floor: str = Field(default="", max_length=200)  # "" for projects without floors
    unit: str = Field(min_length=1, max_length=200)
    mobile_last4: Optional[str] = Field(default=None, pattern=r"^\d{4}$")


def _otp_sent(doc: dict, challenge: dict) -> dict:
    p = mongo_adapter.property_of(doc)
    body = {
        "status": "otp_sent",
        "masked_mobile": mongo_adapter.mask_mobile(mongo_adapter.mobile(doc)),
        "masked_email": mongo_adapter.mask_email(mongo_adapter.email(doc)),
        "property": {"project": p["project"], "building": p["building"], "floor": p["floor"], "unit": p["unit"]},
        "resend_in": session.resend_wait_seconds(challenge),
        "otp_length": 4,
        "demo_mode": settings.demo_mode,
    }
    if settings.demo_mode:
        body["demo_notice"] = "Demo mode: no SMS is sent. Use the demo verification code."
        body["demo_otp"] = settings.demo_otp
    return body


@router.post("/verify-property")
def verify_property(body: PropertySelection, response: Response) -> dict:
    # Validate the chain on the server: each value must exist under the one before it.
    if body.project not in property_service.projects():
        raise HTTPException(status_code=422, detail="Please select a valid project.")
    if body.building is None:
        # Project + typed unit number.
        matches = property_service.find_customers_by_unit(body.project, body.unit)
    else:
        if body.building not in property_service.buildings(body.project):
            raise HTTPException(status_code=422, detail="Please select a valid building.")
        if not property_service.floor_is_valid(body.project, body.building, body.floor):
            raise HTTPException(status_code=422, detail="Please select a valid floor.")
        if body.unit not in property_service.units(body.project, body.building, body.floor):
            raise HTTPException(status_code=422, detail="Please select a valid unit.")
        matches = property_service.find_customers(body.project, body.building, body.floor, body.unit)
    if not matches:
        raise HTTPException(status_code=404, detail="No customer account was found for this unit.")
    if len(matches) > 1:
        if not body.mobile_last4:
            # Several customers share this unit: never pick one arbitrarily.
            return {
                "status": "needs_verification",
                "field": "mobile_last4",
                "message": "More than one account is linked to this unit. "
                           "Please enter the last 4 digits of your registered mobile number.",
            }
        matches = [d for d in matches if mongo_adapter.mobile(d).endswith(body.mobile_last4)]
        if len(matches) != 1:
            raise HTTPException(status_code=401, detail="We could not verify the account with those details.")

    doc = matches[0]
    sale_id = mongo_adapter.sale_id(doc)
    if sale_id is None:
        raise HTTPException(status_code=404, detail="No customer account was found for this unit.")
    try:
        otp.provider().send(mongo_adapter.mobile(doc))
    except otp.OtpUnavailable:
        raise HTTPException(status_code=503, detail="OTP verification is not available right now.")
    challenge = session.start_challenge(response, sale_id)
    return _otp_sent(doc, challenge)


@router.post("/resend-otp")
def resend_otp(request: Request) -> dict:
    challenge = session.get_challenge(request)
    if challenge is None:
        raise HTTPException(status_code=401, detail="Your verification has expired. Please start again.")
    wait = session.resend_wait_seconds(challenge)
    if wait > 0:
        raise HTTPException(status_code=429, detail=f"Please wait {wait} seconds before requesting a new code.")
    doc = property_service.load_customer_doc(challenge["sale_id"])
    try:
        otp.provider().send(mongo_adapter.mobile(doc or {}))
    except otp.OtpUnavailable:
        raise HTTPException(status_code=503, detail="OTP verification is not available right now.")
    session.mark_resent(challenge)
    return {"status": "otp_sent", "resend_in": settings.otp_resend_seconds}


class OtpBody(BaseModel):
    otp: str = Field(min_length=1, max_length=8)


@router.post("/verify-otp")
def verify_otp(body: OtpBody, request: Request, response: Response) -> dict:
    challenge = session.get_challenge(request)
    if challenge is None:
        raise HTTPException(status_code=401, detail="Your verification has expired. Please start again.")
    if challenge.get("attempts", 0) >= settings.otp_max_attempts:
        session.end_challenge(response, challenge)
        raise HTTPException(status_code=429, detail="Too many incorrect attempts. Please start again.")

    doc = property_service.load_customer_doc(challenge["sale_id"])
    if doc is None:
        session.end_challenge(response, challenge)
        raise HTTPException(status_code=401, detail="Your verification has expired. Please start again.")
    try:
        ok = body.otp.isdigit() and otp.provider().verify(mongo_adapter.mobile(doc), body.otp)
    except otp.OtpUnavailable:
        raise HTTPException(status_code=503, detail="OTP verification is not available right now.")

    if not ok:
        used = session.record_failed_attempt(challenge)
        remaining = max(settings.otp_max_attempts - used, 0)
        if remaining == 0:
            session.end_challenge(response, challenge)
            raise HTTPException(status_code=429, detail="Too many incorrect attempts. Please start again.")
        raise HTTPException(
            status_code=401,
            detail=f"Incorrect code. {remaining} attempt{'s' if remaining != 1 else ''} left.",
        )

    session.end_challenge(response, challenge)
    session.create_session(response, challenge["sale_id"])
    return {"status": "signed_in", "customer": _profile_from_doc(doc)}


@router.post("/logout")
def logout(request: Request, response: Response) -> dict:
    session.end_session(request, response)
    return {"status": "signed_out"}


def _profile_from_doc(doc: dict) -> dict:
    p = mongo_adapter.property_of(doc)
    return {
        "customer_name": mongo_adapter.customer_name(doc),
        "project_name": p["project"],
        "building_name": p["building"],
        "floor_name": p["floor"],
        "unit_name": p["unit"],
        "masked_mobile": mongo_adapter.mask_mobile(mongo_adapter.mobile(doc)),
    }


@router.get("/me")
def me(customer: CustomerSession = Depends(require_customer)) -> dict:
    doc = property_service.load_customer_doc(customer.sale_id) or {}
    return {"customer": _profile_from_doc(doc), "demo_mode": settings.demo_mode}
