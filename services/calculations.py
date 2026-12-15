"""Deterministic calculations over the demo record. All arithmetic uses Decimal."""
from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Iterable

from services.customer_service import load_record
from services.formatting import format_inr
from services.models import ScheduleEntry

ZERO = Decimal("0")


def _sum(values: Iterable[Decimal | None]) -> Decimal:
    return sum((v for v in values if v is not None), ZERO)


def is_gst_item(particular: str) -> bool:
    return particular.strip().lower().startswith("gst")


def schedule_line_total(e: ScheduleEntry) -> Decimal:
    return (e.amount or ZERO) + (e.gst or ZERO)


def schedule_totals() -> dict[str, Decimal]:
    entries = load_record().payment_schedules
    inst = [e for e in entries if e.is_installment]
    other = [e for e in entries if not e.is_installment]
    return {
        "installment_amount": _sum(e.amount for e in inst),
        "installment_gst": _sum(e.gst for e in inst),
        "installment_percentage": _sum(e.percentage for e in inst),
        "other_amount": _sum(e.amount for e in other),
        "other_gst": _sum(e.gst for e in other),
        "total_payable": _sum(schedule_line_total(e) for e in entries),
    }


def breakup_totals() -> dict[str, Decimal]:
    items = load_record().booking_amount_breakup
    gst = _sum(i.amount for i in items if is_gst_item(i.particular))
    total = _sum(i.amount for i in items)
    return {"total": total, "gst": gst, "excluding_gst": total - gst}


def receipts_total() -> Decimal:
    return _sum(r.amount for r in load_record().receipts)


def percent(part: Decimal, whole: Decimal) -> Decimal | None:
    if not whole:
        return None
    return (part / whole * 100).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def indicative_outstanding() -> dict[str, Any]:
    """Total payable (per payment schedule, incl. GST) minus total of receipt records.

    Indicative only: it is not a reconciled ledger balance. Receipt-to-charge allocation,
    TDS treatment, interest and unissued demands are not in the record.
    """
    sched = schedule_totals()
    breakup = breakup_totals()
    received = receipts_total()
    # Prefer the schedule as "payable"; fall back to the breakup when there is no schedule.
    payable = sched["total_payable"] if load_record().payment_schedules else breakup["total"]
    difference = payable - received
    paid_pct = percent(received, payable)
    return {
        "payable": payable,
        "received": received,
        "difference": difference,
        "paid_percent": paid_pct,
        "schedule_matches_breakup": sched["total_payable"] == breakup["total"],
        "breakup_total": breakup["total"],
        "display": {
            "payable": format_inr(payable),
            "received": format_inr(received),
            "difference": format_inr(abs(difference)),
            "paid_percent": f"{paid_pct}%" if paid_pct is not None else None,
        },
    }


def booking_amount() -> dict[str, Any]:
    """The customer's booking amount (total flat price incl. GST and charges).

    Source of truth: Final_Booking_Amount from the customer record. It is cross-checked against the sum of the
    booking-breakup components (they are equal in every inspected record). When the field is missing, the
    breakup sum is used and labelled as such; when both are missing, the amount is reported as unavailable.
    """
    record = load_record()
    recorded = record.customer.final_booking_amount
    items = record.booking_amount_breakup
    breakup_total = _sum(i.amount for i in items) if items else None
    agreement = next((i.amount for i in items if i.particular.strip().lower() == "agreement value"), None)
    if recorded is not None:
        value, source = recorded, "record"
    elif breakup_total:
        value, source = breakup_total, "breakup_sum"
    else:
        value, source = None, "unavailable"
    matches = None if recorded is None or breakup_total is None else abs(recorded - breakup_total) < Decimal("1")
    gst = _sum(i.amount for i in items if is_gst_item(i.particular)) if items else None
    return {
        "value": value,
        "source": source,
        "breakup_total": breakup_total,
        "matches_breakup": matches,
        "agreement_value": agreement,
        "gst": gst,
        "display": {
            "value": format_inr(value) if value is not None else None,
            "breakup_total": format_inr(breakup_total) if breakup_total is not None else None,
            "agreement_value": format_inr(agreement) if agreement is not None else None,
            "gst": format_inr(gst) if gst is not None else None,
        },
    }
