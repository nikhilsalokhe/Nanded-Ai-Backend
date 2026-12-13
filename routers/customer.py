from __future__ import annotations

from fastapi import APIRouter, Query

from config import settings
from services import customer_service, payment_service, receipt_service

router = APIRouter(prefix="/api", tags=["customer"])

Lang = Query("en", pattern="^(en|mr|hi)$")


@router.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "project": settings.app_name,
        "llm_configured": settings.llm_configured,
        "model": settings.groq_model,
    }


@router.get("/demo-summary")
def demo_summary() -> dict:
    return customer_service.get_demo_summary()


@router.get("/booking-breakup")
def booking_breakup() -> dict:
    return payment_service.get_booking_breakup()


@router.get("/payment-schedule")
def payment_schedule(lang: str = Lang) -> dict:
    return payment_service.get_payment_schedule(lang)


@router.get("/receipts")
def receipts(lang: str = Lang) -> dict:
    return {"receipts": receipt_service.get_receipts(lang), "summary": receipt_service.get_receipt_summary(lang)}
