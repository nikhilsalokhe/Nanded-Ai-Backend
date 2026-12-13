"""Nanded City AI — FastAPI backend (demo environment, single sanitized record, no database)."""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from collections import defaultdict, deque

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import settings
from routers import chat, customer, documents
from services.customer_service import load_record

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("nanded")

@asynccontextmanager
async def lifespan(_: FastAPI):
    record = load_record()
    log.info(
        "Demo record loaded: %d breakup items, %d schedule entries, %d receipts. LLM configured: %s (model %s)",
        len(record.booking_amount_breakup),
        len(record.payment_schedules),
        len(record.receipts),
        settings.llm_configured,
        settings.groq_model,
    )
    yield


app = FastAPI(title=settings.app_name, version="1.0.0", docs_url="/api/docs", openapi_url="/api/openapi.json", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.frontend_origins),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

_hits: dict[str, deque[float]] = defaultdict(deque)


@app.middleware("http")
async def rate_limit_chat(request: Request, call_next):
    if request.url.path == "/api/chat" and request.method == "POST":
        ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        window = _hits[ip]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= settings.rate_limit_per_minute:
            return JSONResponse(
                status_code=429, content={"detail": "Too many messages. Please wait a moment and try again."}
            )
        window.append(now)
    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def validation_error(_: Request, exc: RequestValidationError):
    too_long = any(e.get("type") == "string_too_long" and "message" in e.get("loc", ()) for e in exc.errors())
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
app.include_router(chat.router)
app.include_router(documents.router)
