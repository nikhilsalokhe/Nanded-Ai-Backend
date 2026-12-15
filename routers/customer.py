from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from config import settings
from database import mongodb
from security.session import CustomerSession, require_customer
from services import customer_service, document_service, payment_service, receipt_service

router = APIRouter(prefix="/api", tags=["customer"])

Lang = Query("en", pattern="^(en|mr|hi)$")


@router.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "project": settings.app_name,
        "llm_configured": settings.llm_configured,
        "llm_provider": settings.llm_provider,
        "model": settings.llm_model,
        "free_model_only": settings.llm_free_model_only,
        "mongodb": mongodb.ping(),
        "demo_mode": settings.demo_mode,
    }


# Every endpoint below takes the customer from the session (require_customer), never from the request.


@router.get("/customer/profile")
def profile(lang: str = Lang, _: CustomerSession = Depends(require_customer)) -> dict:
    summary = customer_service.get_demo_summary()
    summary["customer"] = customer_service.get_customer_details(lang)
    summary.pop("environment", None)
    return summary


@router.get("/customer/booking-breakup")
def booking_breakup(_: CustomerSession = Depends(require_customer)) -> dict:
    return payment_service.get_booking_breakup()


@router.get("/customer/payment-schedule")
def payment_schedule(lang: str = Lang, _: CustomerSession = Depends(require_customer)) -> dict:
    return payment_service.get_payment_schedule(lang)


@router.get("/customer/receipts")
def receipts(lang: str = Lang, _: CustomerSession = Depends(require_customer)) -> dict:
    items = receipt_service.get_receipts(lang)
    for item in items:
        if item.get("receipt_number"):
            item["download_url"] = f"/api/receipts/{item['receipt_number']}/download"
    return {"receipts": items, "summary": receipt_service.get_receipt_summary(lang)}


@router.get("/customer/documents")
def documents(lang: str = Lang, _: CustomerSession = Depends(require_customer)) -> dict:
    record = customer_service.load_record()
    receipts_ = [document_service.receipt_download(r, lang) for r in record.receipts if r.receipt_number]
    demands = [document_service.demand_download(d, i, lang) for i, d in enumerate(document_service.get_demand_notes())]
    others = [{"title": d.get("title"), "downloadable": False} for d in record.customer_documents]
    return {"receipts": receipts_, "demands": demands, "other_documents": others}
