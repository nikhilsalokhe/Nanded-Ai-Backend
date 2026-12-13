"""Deterministic receipt functions. Totals are sums of receipt records, never balances."""
from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

from services.customer_service import load_record
from services.formatting import format_date, format_inr, parse_date
from services.models import Receipt


def _serialize(r: Receipt, lang: str) -> dict[str, Any]:
    return {
        "receipt_number": r.receipt_number,
        "receipt_date": format_date(r.receipt_date, lang),
        "payment_mode": r.payment_mode,
        "bank_name": r.bank_name,
        "amount": str(r.amount),
        "amount_display": format_inr(r.amount),
        "narration": r.narration,
    }


def _sort_key(item: tuple[int, Receipt]) -> tuple[date, int]:
    index, r = item
    return (parse_date(r.receipt_date) or date.min, index)


def get_receipts(lang: str = "en") -> list[dict[str, Any]]:
    """Receipts, newest first (by receipt date, then record order)."""
    ordered = sorted(enumerate(load_record().receipts), key=_sort_key, reverse=True)
    return [_serialize(r, lang) for _, r in ordered]


def get_receipt_count() -> int:
    return len(load_record().receipts)


def get_latest_receipt(lang: str = "en") -> dict[str, Any] | None:
    receipts = get_receipts(lang)
    return receipts[0] if receipts else None


def get_receipt_total() -> Decimal:
    return sum((r.amount for r in load_record().receipts), Decimal("0"))


def get_receipt_summary(lang: str = "en") -> dict[str, Any]:
    total = get_receipt_total()
    return {
        "count": get_receipt_count(),
        "total": str(total),
        "total_display": format_inr(total),
        "latest": get_latest_receipt(lang),
        "total_label": "sum_of_receipt_records",
    }
