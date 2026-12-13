"""Convert a raw CRM customer export into the sanitized demo record.

Usage:
    python scripts/sanitize_record.py <raw_export.json> [output.json] [--booking-date "12 Jun 2026"]

Only an explicit allow-list of fields is copied. Everything else is dropped, including
names, usernames, passwords, mobile numbers, e-mails, cheque numbers and all internal IDs
(_id, SaleId, CustomerId, UnitId, PaymentScheduleNo, ...). The customer is always written
as "Demo Customer". Keep the raw export OUTSIDE this project and delete it after use.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "data" / "customer_demo.json"
AGREEMENT_DESC = "agreement value"


def _s(value: Any) -> str:
    return "" if value is None else str(value).strip()


def convert(raw: dict[str, Any], booking_date: str | None = None) -> dict[str, Any]:
    details = raw.get("CustomerDetails") or {}

    customer = {
        "customer_name": "Demo Customer",
        "project_name": _s(raw.get("ProjectName")),
        "building_name": _s(raw.get("BuildingName")),
        "unit_name": _s(raw.get("UnitName") or details.get("Unit_Name")),
        "booking_date": booking_date or _s(details.get("Booked_On")),
    }

    breakup = [
        {"particular": _s(item.get("Amount_Title")), "amount": item.get("Amount_Value")}
        for item in details.get("booking_amount_breakup") or []
    ]

    schedules = []
    for s in details.get("payment_schdules") or details.get("payment_schedules") or []:
        is_installment = _s(s.get("Schedule_Desc")).lower() == AGREEMENT_DESC
        entry: dict[str, Any] = {
            "entry_type": "installment" if is_installment else "charge",
            "description": _s(s.get("Schedule_Desc")) if is_installment else _s(s.get("Remarks")),
            "amount": s.get("Amount"),
            "gst": s.get("GST"),
            "schedule_date": _s(s.get("Payment_Schedule_Date")),
            "due_date": _s(s.get("Due_Date")),
            "demand_date": _s(s.get("Demand_Date")),
        }
        if is_installment:
            entry["milestone"] = _s(s.get("Remarks"))
            entry["percentage"] = s.get("Percent")
        schedules.append(entry)

    receipts = [
        {
            "receipt_number": _s(r.get("Receipt_No")),
            "receipt_date": _s(r.get("Receipt_Date")),
            "payment_mode": _s(r.get("Payment_Instrument")),
            "bank_name": _s(r.get("Bank_Name")),
            "amount": r.get("Amount"),
            "narration": _s(r.get("Narration")),
        }
        for r in details.get("receipts") or []
    ]

    return {
        "customer": customer,
        "booking_amount_breakup": breakup,
        "payment_schedules": schedules,
        "demands": [],  # demand contents are never copied; the supplied list is empty
        "receipts": receipts,
        "customer_documents": [],
        "maintenance_records": [],
        "support_tickets": [],
        "data_notes": [
            "Sanitized single-customer demonstration record. Customer name, login credentials, contact "
            "details, cheque numbers and internal identifiers have been removed.",
            "Payment schedule dates are populated inconsistently in the source record. Due Date and Demand "
            "Date fields are blank, so no confirmed due date is available.",
            "Receipt totals are the sum of receipt records only and are not a reconciled outstanding balance.",
        ],
        "_source_counts": {
            "demands": len(details.get("Demands") or []),
            "customer_documents": len(details.get("customer_documents") or []),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("raw")
    parser.add_argument("output", nargs="?", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--booking-date", default=None, help="override Booked_On, e.g. '12 Jun 2026'")
    args = parser.parse_args()

    raw = json.loads(Path(args.raw).read_text(encoding="utf-8"))
    record = convert(raw, args.booking_date)
    counts = record.pop("_source_counts")
    if counts["demands"] or counts["customer_documents"]:
        print("Warning: source has demands/documents; they were NOT copied. Review them manually.", file=sys.stderr)
    Path(args.output).write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {args.output}: {len(record['booking_amount_breakup'])} breakup items, "
        f"{len(record['payment_schedules'])} schedule entries, {len(record['receipts'])} receipts"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
