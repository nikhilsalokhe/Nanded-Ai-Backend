"""Admin sessions for the question-review page.

The admin signs in with ADMIN_KEY (environment only, never sent to the browser). A random session token is kept
in an HTTP-only cookie and only its SHA-256 hash is stored, as for customer sessions. When ADMIN_KEY is empty the
admin area does not exist (404). Admins see question patterns only: never customer records or conversations.
"""
from __future__ import annotations

import hmac
import secrets
from datetime import timedelta

from fastapi import HTTPException, Request, Response

from config import settings
from database import mongodb
from security.session import _aware, _clear_cookie, _hash, _now, _set_cookie

ADMIN_COOKIE = "nc_admin"


def enabled() -> bool:
    return bool(settings.admin_key)


def _require_enabled() -> None:
    if not enabled():
        raise HTTPException(status_code=404, detail="Not found.")


def login(key: str, response: Response) -> None:
    _require_enabled()
    if not hmac.compare_digest(key.strip().encode(), settings.admin_key.encode()):
        raise HTTPException(status_code=401, detail="Wrong admin key.")
    token = secrets.token_urlsafe(32)
    now = _now()
    mongodb.sessions().insert_one({"kind": "admin_session", "token_hash": _hash(token), "created_at": now,
                                   "expires_at": now + timedelta(hours=settings.admin_session_hours)})
    _set_cookie(response, ADMIN_COOKIE, token, settings.admin_session_hours * 3600)


def logout(request: Request, response: Response) -> None:
    token = request.cookies.get(ADMIN_COOKIE)
    if token:
        mongodb.sessions().delete_one({"kind": "admin_session", "token_hash": _hash(token)})
    _clear_cookie(response, ADMIN_COOKIE)


def require_admin(request: Request) -> str:
    """FastAPI dependency: the request comes from a signed-in admin."""
    _require_enabled()
    token = request.cookies.get(ADMIN_COOKIE)
    doc = mongodb.sessions().find_one({"kind": "admin_session", "token_hash": _hash(token)}) if token else None
    if not doc or _aware(doc["expires_at"]) <= _now():
        raise HTTPException(status_code=401, detail="Please sign in as admin.")
    return "admin"
