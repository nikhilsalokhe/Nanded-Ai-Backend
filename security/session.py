"""Login challenges and customer sessions.

Both are random tokens held in HTTP-only cookies. Only a SHA-256 hash of each token is stored
(collection NC_AI_Sessions), so a database read never reveals a usable token. The customer is always
taken from the server-side session, never from a request parameter.
"""
from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from fastapi import HTTPException, Request, Response

from config import settings
from database import mongodb
from services import property_service
from services.customer_service import use_record
from services.models import CustomerRecord

SESSION_COOKIE = "nc_session"
LOGIN_COOKIE = "nc_login"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _aware(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _set_cookie(response: Response, name: str, token: str, max_age: int) -> None:
    response.set_cookie(
        name, token, max_age=max_age, httponly=True, secure=settings.cookie_secure,
        samesite=settings.cookie_samesite, path="/",
    )


def _clear_cookie(response: Response, name: str) -> None:
    response.delete_cookie(name, path="/", secure=settings.cookie_secure, httponly=True,
                           samesite=settings.cookie_samesite)


# --- login challenge (between "verify property" and "verify OTP") -------------------------


def start_challenge(response: Response, sale_id: int) -> dict[str, Any]:
    token = secrets.token_urlsafe(32)
    now = _now()
    doc = {
        "kind": "login_challenge",
        "token_hash": _hash(token),
        "sale_id": sale_id,
        "attempts": 0,
        "otp_sent_at": now,
        "created_at": now,
        "expires_at": now + timedelta(minutes=settings.login_challenge_minutes),
    }
    mongodb.sessions().insert_one(doc)
    _set_cookie(response, LOGIN_COOKIE, token, settings.login_challenge_minutes * 60)
    return doc


def get_challenge(request: Request) -> Optional[dict[str, Any]]:
    token = request.cookies.get(LOGIN_COOKIE)
    if not token:
        return None
    doc = mongodb.sessions().find_one({"kind": "login_challenge", "token_hash": _hash(token)})
    if not doc or _aware(doc["expires_at"]) <= _now():
        return None
    return doc


def record_failed_attempt(challenge: dict[str, Any]) -> int:
    mongodb.sessions().update_one({"_id": challenge["_id"]}, {"$inc": {"attempts": 1}})
    return challenge.get("attempts", 0) + 1


def mark_resent(challenge: dict[str, Any]) -> None:
    mongodb.sessions().update_one({"_id": challenge["_id"]}, {"$set": {"otp_sent_at": _now()}})


def resend_wait_seconds(challenge: dict[str, Any]) -> int:
    elapsed = (_now() - _aware(challenge["otp_sent_at"])).total_seconds()
    return max(0, int(settings.otp_resend_seconds - elapsed + 0.999))


def end_challenge(response: Response, challenge: Optional[dict[str, Any]]) -> None:
    if challenge:
        mongodb.sessions().delete_one({"_id": challenge["_id"]})
    _clear_cookie(response, LOGIN_COOKIE)


# --- customer session ------------------------------------------------------------------


def create_session(response: Response, sale_id: int) -> None:
    token = secrets.token_urlsafe(32)
    now = _now()
    mongodb.sessions().insert_one({
        "kind": "customer_session",
        "token_hash": _hash(token),
        "sale_id": sale_id,
        "created_at": now,
        "expires_at": now + timedelta(hours=settings.session_hours),
    })
    _set_cookie(response, SESSION_COOKIE, token, settings.session_hours * 3600)


def end_session(request: Request, response: Response) -> None:
    token = request.cookies.get(SESSION_COOKIE)
    if token:
        mongodb.sessions().delete_one({"kind": "customer_session", "token_hash": _hash(token)})
    _clear_cookie(response, SESSION_COOKIE)


@dataclass
class CustomerSession:
    session_id: str
    sale_id: int
    record: CustomerRecord


def _session_doc(request: Request) -> Optional[dict[str, Any]]:
    token = request.cookies.get(SESSION_COOKIE)
    if not token:
        return None
    doc = mongodb.sessions().find_one({"kind": "customer_session", "token_hash": _hash(token)})
    if not doc or _aware(doc["expires_at"]) <= _now():
        return None
    return doc


async def require_customer(request: Request) -> CustomerSession:
    """FastAPI dependency: the signed-in customer, with their record made current for this request."""
    doc = _session_doc(request)
    if doc is None:
        raise HTTPException(status_code=401, detail="Please sign in to continue.")
    record = property_service.load_customer(doc["sale_id"])
    if record is None:  # the customer record no longer exists
        raise HTTPException(status_code=401, detail="Please sign in to continue.")
    use_record(record)
    return CustomerSession(session_id=str(doc["_id"]), sale_id=doc["sale_id"], record=record)
