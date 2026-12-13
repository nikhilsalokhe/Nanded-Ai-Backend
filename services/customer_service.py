"""Loads the single sanitized demo record and exposes read-only accessors.

The file is sanitized again on load (defence in depth): any key that looks like
personal contact data, a credential or an internal identifier is dropped before
the record is used anywhere — including before it can reach the LLM.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

from config import settings
from services.formatting import format_date
from services.models import CustomerRecord

DEMO_CUSTOMER_NAME = "Demo Customer"

_SENSITIVE_KEY = re.compile(
    r"(mobile|phone|contact_no|contact_number|whatsapp|e_?mail|password|passwd|pwd|otp|token|secret|"
    r"api_?key|aadha?a?r|^pan$|pan_?(no|number)|address|^_id$|^id$|_id$|^\$oid$|uuid|guid)",
    re.IGNORECASE,
)
_EMAIL_VALUE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE_VALUE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)")


def sanitize(value: Any) -> Any:
    """Recursively remove sensitive keys and mask e-mail / mobile-number-looking values."""
    if isinstance(value, dict):
        return {k: sanitize(v) for k, v in value.items() if not _SENSITIVE_KEY.search(str(k))}
    if isinstance(value, list):
        return [sanitize(v) for v in value]
    if isinstance(value, str):
        masked = _EMAIL_VALUE.sub("[removed]", value)
        return _PHONE_VALUE.sub("[removed]", masked)
    return value


@lru_cache(maxsize=1)
def load_record() -> CustomerRecord:
    with open(settings.data_file, encoding="utf-8") as fh:
        raw = json.load(fh)
    clean = sanitize(raw)
    record = CustomerRecord.model_validate(clean)
    # The demo must never display a real customer name.
    record.customer.customer_name = DEMO_CUSTOMER_NAME
    return record


def get_customer_details(lang: str = "en") -> dict[str, Any]:
    c = load_record().customer
    return {
        "customer_name": c.customer_name,
        "project_name": c.project_name,
        "building_name": c.building_name,
        "unit_name": c.unit_name,
        "booking_date": format_date(c.booking_date, lang),
        "booking_date_raw": c.booking_date,
    }


def get_available_documents() -> list[dict[str, Any]]:
    return list(load_record().customer_documents)


def get_demands() -> list[dict[str, Any]]:
    return list(load_record().demands)


def get_maintenance_records() -> list[dict[str, Any]]:
    return list(load_record().maintenance_records)


def get_support_tickets() -> list[dict[str, Any]]:
    return list(load_record().support_tickets)


def get_data_notes() -> list[str]:
    return list(load_record().data_notes)


def get_demo_summary() -> dict[str, Any]:
    record = load_record()
    return {
        "customer": get_customer_details("en"),
        "receipt_count": len(record.receipts),
        "payment_schedule_count": len(record.payment_schedules),
        "demand_count": len(record.demands),
        "document_count": len(record.customer_documents),
        "maintenance_count": len(record.maintenance_records),
        "support_ticket_count": len(record.support_tickets),
        "environment": "demo",
    }
