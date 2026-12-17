"""Deterministic booking-breakup and payment-schedule functions.

Nothing here infers due dates, overdue status, next payment dates or balances.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Any, Optional

from services.customer_service import load_record
from services.formatting import format_date, format_inr, format_percentage


def get_booking_breakup_total() -> Decimal:
    """Sum of the listed booking-breakup components (NOT an outstanding balance)."""
    return sum((item.amount for item in load_record().booking_amount_breakup), Decimal("0"))


def get_booking_breakup() -> dict[str, Any]:
    items = load_record().booking_amount_breakup
    total = get_booking_breakup_total()
    return {
        "items": [
            {"particular": i.particular, "amount": str(i.amount), "amount_display": format_inr(i.amount)}
            for i in items
        ],
        "count": len(items),
        "total": str(total),
        "total_display": format_inr(total),
        "total_label": "sum_of_listed_components",
    }


def get_payment_schedule(lang: str = "en") -> dict[str, Any]:
    entries = load_record().payment_schedules
    rows = []
    for index, e in enumerate(entries, start=1):
        rows.append(
            {
                "index": index,
                "kind": "installment" if e.is_installment else "charge",
                "title": e.milestone or e.description or None,
                "description": e.description,
                "milestone": e.milestone,
                "percentage": format_percentage(e.percentage),
                "amount": str(e.amount) if e.amount is not None else None,
                "amount_display": format_inr(e.amount) if e.amount is not None else None,
                "gst": str(e.gst) if e.gst is not None else None,
                "gst_display": format_inr(e.gst) if e.gst is not None else None,
                "schedule_date": format_date(e.schedule_date, lang),
                "due_date": format_date(e.due_date, lang),
                "demand_date": format_date(e.demand_date, lang),
            }
        )
    return {
        "entries": rows,
        "count": len(rows),
        "installment_count": sum(1 for r in rows if r["kind"] == "installment"),
        "charge_count": sum(1 for r in rows if r["kind"] == "charge"),
        "has_confirmed_due_dates": any(r["due_date"] for r in rows),
        "totals": schedule_gst_totals(),
    }


def schedule_gst_totals() -> dict[str, dict[str, Optional[str]]]:
    """Amount, GST and amount + GST for the installments, the other charges and the whole schedule, as recorded.
    An entry with no GST recorded adds nothing (shown as recorded, never estimated)."""
    entries = load_record().payment_schedules
    zero = Decimal("0")

    def group(items: list) -> dict[str, Optional[str]]:
        amount = sum((e.amount or zero for e in items), zero)
        gst = sum((e.gst or zero for e in items), zero)
        return {"amount_display": format_inr(amount), "gst": str(gst), "gst_display": format_inr(gst),
                "total_display": format_inr(amount + gst), "count": str(len(items))}

    return {"installments": group([e for e in entries if e.is_installment]),
            "charges": group([e for e in entries if not e.is_installment]),
            "all": group(entries)}


def get_confirmed_due_dates() -> list[str]:
    """Only due dates explicitly present in the record. Never derived from schedule dates."""
    return [e.due_date for e in load_record().payment_schedules if e.due_date]
