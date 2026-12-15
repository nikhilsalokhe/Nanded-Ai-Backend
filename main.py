"""Nanded City AI — FastAPI backend. Customer data is read from MongoDB for the signed-in customer only."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import settings
from database import mongodb
from routers import admin, auth, chat, customer, receipts
from security import rate_limit

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("nanded")

@asynccontextmanager
async def lifespan(_: FastAPI):
    status = mongodb.ping()
    log.info("MongoDB connected: %s (%s records). LLM: %s / %s, configured: %s, free model only: %s. Demo mode: %s",
             status["connected"], status.get("customer_records"), settings.llm_provider, settings.llm_model,
             settings.llm_configured, settings.llm_free_model_only, settings.demo_mode)
    yield


app = FastAPI(title=settings.app_name, version="1.0.0", docs_url="/api/docs", openapi_url="/api/openapi.json", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.frontend_origins),
    allow_methods=["GET", "POST", "PATCH", "DELETE"],
    allow_headers=["Content-Type"],
    allow_credentials=True,
)

_RATE_LIMITED = {
    ("POST", "/api/chat"): ("chat", lambda: settings.rate_limit_per_minute,
                            "Too many messages. Please wait a moment and try again."),
    ("POST", "/api/auth/verify-property"): ("auth", lambda: settings.auth_rate_limit_per_minute,
                                            "Too many sign-in attempts. Please wait a minute and try again."),
    ("POST", "/api/auth/verify-otp"): ("auth", lambda: settings.auth_rate_limit_per_minute,
                                       "Too many sign-in attempts. Please wait a minute and try again."),
    ("POST", "/api/auth/resend-otp"): ("auth", lambda: settings.auth_rate_limit_per_minute,
                                       "Too many sign-in attempts. Please wait a minute and try again."),
    ("POST", "/api/admin/login"): ("auth", lambda: settings.auth_rate_limit_per_minute,
                                   "Too many sign-in attempts. Please wait a minute and try again."),
}


@app.middleware("http")
async def rate_limits(request: Request, call_next):
    rule = _RATE_LIMITED.get((request.method, request.url.path))
    if rule is None and request.method == "PATCH" and request.url.path.startswith("/api/conversations/"):
        rule = _RATE_LIMITED[("POST", "/api/chat")]
    if rule:
        bucket, limit, message = rule
        if not rate_limit.allow(f"{bucket}:{rate_limit.client_ip(request)}", limit()):
            return JSONResponse(status_code=429, content={"detail": message})
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    return response


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    too_long = any(e.get("type") == "string_too_long" and {"message", "content"} & set(e.get("loc", ()))
                   for e in exc.errors())
    detail = (
        f"Message is too long. Please keep it under {settings.max_message_length} characters."
        if too_long
        else "Invalid request."
    )
    return JSONResponse(status_code=422, content={"detail": detail})


@app.exception_handler(Exception)
async def unhandled_error(_: Request, exc: Exception):
    log.error("Unhandled error: %s", type(exc).__name__)
    return JSONResponse(status_code=500, content={"detail": "Something went wrong. Please try again."})


app.include_router(customer.router)
app.include_router(auth.router)
app.include_router(chat.router)
app.include_router(receipts.router)
app.include_router(admin.router)
