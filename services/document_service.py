"""Finds the receipt or demand a customer asks for and renders it as a PDF."""
from __future__ import annotations

import logging
import re
from typing import Any, Optional

from pydantic import ValidationError

from services.customer_service import load_record
from services.formatting import format_date, format_inr
from services.models import Demand, Receipt
from services.pdf_service import demand_figures, render_demand_pdf, render_receipt_pdf

log = logging.getLogger("nanded.documents")

SAFE_KEY = re.compile(r"^[A-Za-z0-9_-]{1,40}$")


def _safe(value: Optional[str]) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "-", value or "").strip("-")


# --- receipts ------------------------------------------------------------------------


def get_receipt(number: str) -> Optional[Receipt]:
    return next((r for r in load_record().receipts if r.receipt_number == number), None)


def receipt_pdf(number: str) -> Optional[tuple[str, bytes]]:
    receipt = get_receipt(number)
    if receipt is None:
        return None
    return f"Receipt_{_safe(receipt.receipt_number)}.pdf", render_receipt_pdf(receipt, load_record().customer)


def receipt_download(r: Receipt, lang: str) -> dict[str, Any]:
    return {
        "kind": "receipt",
        "number": r.receipt_number,
        "date": format_date(r.receipt_date, lang),
        "amount_display": format_inr(r.amount),
        "description": r.narration,
        "url": f"/api/receipts/{_safe(r.receipt_number)}/download",
        "filename": f"Receipt_{_safe(r.receipt_number)}.pdf",
        "demonstration_copy": True,
    }


# --- demands -------------------------------------------------------------------------


def get_demand_notes() -> list[Demand]:
    """Demand entries that carry enough data to print. Incomplete entries are skipped (and logged)."""
    notes = []
    for i, raw in enumerate(load_record().demands):
        try:
            notes.append(Demand.model_validate(raw))
        except ValidationError:
            log.warning("Demand entry %d is incomplete and cannot be printed", i)
    return notes


def demand_key(d: Demand, index: int) -> str:
    return _safe(d.ref_no) or _safe(d.demand_number) or str(index + 1)


def get_demand(key: str) -> Optional[Demand]:
    for i, d in enumerate(get_demand_notes()):
        if key in {demand_key(d, i), _safe(d.ref_no), _safe(d.demand_number)}:
            return d
    return None


def demand_pdf(key: str) -> Optional[tuple[str, bytes]]:
    demand = get_demand(key)
    if demand is None:
        return None
    pdf = render_demand_pdf(demand, load_record().customer)
    return f"Demand_Note_{_safe(key)}.pdf", pdf


def demand_download(d: Demand, index: int, lang: str) -> dict[str, Any]:
    key = demand_key(d, index)
    return {
        "kind": "demand",
        "number": d.demand_number or str(index + 1),
        "ref_no": d.ref_no,
        "date": format_date(d.demand_date, lang),
        "amount_display": format_inr(demand_figures(d)["total_payable"]),
        "description": d.milestone,
        "url": f"/api/demands/{key}/download",
        "filename": f"Demand_Note_{key}.pdf",
        "demonstration_copy": d.demonstration_copy,
        "sample": d.sample_data,
    }
