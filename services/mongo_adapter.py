"""Convert one customer document from MongoDB into the app's CustomerRecord.

The document structure was inspected in NC_sample_Data.NC_sample_Data_collection:

    ProjectName, BuildingName, WingName, FloorName, UnitName, CustomerName, SaleId (top level;
    ProjectId / BuildingId / FloorId are 0 in every record, so names are the keys)
    CustomerDetails:
        CustomerId, CustomerName, Unit_Name, Booked_On, Final_Booking_Amount, MobileNo, Email,
        UserName, Password (never read), SaleId, UnitId
        booking_amount_breakup[]  Amount_Title, Amount_Value
        payment_schdules[]        Schedule_Desc ("Agreement Value" | "Other Charges"), Remarks, Amount, GST,
                                  Percent (0 = not provided), Payment_Schedule_Date, Due_Date, Demand_Date
        Demands[]                 Demand_No, Amount, GST, Demand_Date, Due_Date, Remarks, Payment_Schedule_Date,
                                  Demand_Letter_File_Path (null in every record)
        receipts[]                Receipt_No, Receipt_Date, Payment_Instrument, Cheque_no (duplicate check),
                                  Cheque_date, Bank_Name, Amount, TDS_Amt, Narration
        customer_documents[]      DocTitle, FileId (no file content or path)

Every field is optional here: a missing or null value becomes "not available", never a guess.
"""
from __future__ import annotations

from typing import Any, Optional

from services.formatting import parse_date
from services.models import CustomerRecord

AGREEMENT_DESC = "agreement value"

# Fields that must never leave the data layer.
PRIVATE_FIELDS = ("Password", "UserName", "Cheque_no")
# Projection used for every customer read: the password is never loaded.
CUSTOMER_PROJECTION = {"CustomerDetails.Password": 0, "CustomerDetails.UserName": 0}


def _s(value: Any) -> str:
    return "" if value is None else " ".join(str(value).split())


def _details(doc: dict[str, Any]) -> dict[str, Any]:
    d = doc.get("CustomerDetails")
    return d if isinstance(d, dict) else {}


def _list(value: Any) -> list[dict[str, Any]]:
    return [x for x in value if isinstance(x, dict)] if isinstance(value, list) else []


def sale_id(doc: dict[str, Any]) -> Optional[int]:
    value = doc.get("SaleId", _details(doc).get("SaleId"))
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def property_of(doc: dict[str, Any]) -> dict[str, str]:
    d = _details(doc)
    return {
        "project": _s(doc.get("ProjectName")),
        "building": _s(doc.get("BuildingName")),
        "wing": _s(doc.get("WingName")),
        "floor": _s(doc.get("FloorName")),
        "unit": _s(doc.get("UnitName") or d.get("Unit_Name")),
    }


def customer_name(doc: dict[str, Any]) -> str:
    return _s(_details(doc).get("CustomerName") or doc.get("CustomerName")) or "Customer"


def mobile(doc: dict[str, Any]) -> str:
    return "".join(ch for ch in _s(_details(doc).get("MobileNo")) if ch.isdigit())


def email(doc: dict[str, Any]) -> str:
    return _s(_details(doc).get("Email"))


def mask_mobile(number: str) -> Optional[str]:
    return f"{'•' * 6}{number[-4:]}" if len(number) >= 4 else None


def mask_email(address: str) -> Optional[str]:
    if "@" not in address:
        return None
    user, _, domain = address.partition("@")
    return f"{user[:1]}•••••@{domain}"  # fixed length: the mask does not reveal the name's length


def _schedules(d: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for s in _list(d.get("payment_schdules") or d.get("payment_schedules")):
        installment = _s(s.get("Schedule_Desc")).lower() == AGREEMENT_DESC
        percent = s.get("Percent")
        entry: dict[str, Any] = {
            "entry_type": "installment" if installment else "charge",
            "description": _s(s.get("Schedule_Desc")) if installment else _s(s.get("Remarks")),
            "amount": s.get("Amount"),
            "gst": s.get("GST"),
            "schedule_date": _s(s.get("Payment_Schedule_Date")),
            "due_date": _s(s.get("Due_Date")),
            "demand_date": _s(s.get("Demand_Date")),
        }
        if installment:
            entry["milestone"] = _s(s.get("Remarks"))
            # Percent is 0 throughout the source data, which means "not provided", not 0 %.
            entry["percentage"] = percent if isinstance(percent, (int, float)) and percent > 0 else None
        out.append(entry)
    return out


def _demands(d: dict[str, Any]) -> list[dict[str, Any]]:
    raw = [x for x in _list(d.get("Demands")) if x.get("Amount") is not None]
    ordered = sorted(enumerate(raw), key=lambda p: (parse_date(_s(p[1].get("Demand_Date"))) or parse_date("1900-01-01"), p[0]))
    out = []
    for position, (_, x) in enumerate(ordered, start=1):
        out.append({
            "demand_number": str(position),
            "ref_no": _s(x.get("Demand_No")),
            "demand_date": _s(x.get("Demand_Date")),
            "due_date": _s(x.get("Due_Date")),
            "milestone": _s(x.get("Remarks")),
            "particulars": f"Installment - {_s(x.get('Remarks'))}" if _s(x.get("Remarks")) else "Installment",
            "basic_cost": x.get("Amount"),
            "tax_amount": x.get("GST"),
            "schedule_no": x.get("Payment_Schedule_No"),  # several letters for one installment = revisions
            # Not present in the source: left out of the document rather than filled with template defaults.
            "interest_clause": None,
            "enclosure": None,
            "file_path": x.get("Demand_Letter_File_Path"),
            "demonstration_copy": True,
        })
    return out


def to_record(doc: dict[str, Any]) -> CustomerRecord:
    d = _details(doc)
    prop = property_of(doc)
    raw = {
        "customer": {
            "customer_name": customer_name(doc),
            "project_name": prop["project"],
            "building_name": prop["building"],
            "wing_name": prop["wing"],
            "floor_name": prop["floor"],
            "unit_name": prop["unit"],
            "booking_date": _s(d.get("Booked_On")),
            "final_booking_amount": d.get("Final_Booking_Amount"),
        },
        "booking_amount_breakup": [
            {"particular": _s(b.get("Amount_Title")), "amount": b.get("Amount_Value")}
            for b in _list(d.get("booking_amount_breakup"))
            if b.get("Amount_Value") is not None
        ],
        "payment_schedules": _schedules(d),
        "demands": _demands(d),
        "excluded_receipts": sum(1 for r in _list(d.get("receipts")) if r.get("Amount") is None),
        "excluded_demands": sum(1 for x in _list(d.get("Demands")) if x.get("Amount") is None),
        "receipts": [
            {
                "receipt_number": _s(r.get("Receipt_No")),
                "receipt_date": _s(r.get("Receipt_Date")),
                "payment_mode": _s(r.get("Payment_Instrument")),
                "bank_name": _s(r.get("Bank_Name")),
                "amount": r.get("Amount"),
                "narration": _s(r.get("Narration")),
                "transfer_date": _s(r.get("Cheque_date")),
                "tds_amount": r.get("TDS_Amt"),
                "cheque_number": _s(r.get("Cheque_no")),
                # No status field exists in the source today; read one if it ever appears.
                "status": _s(r.get("Status") or r.get("Receipt_Status") or r.get("Transaction_Status")),
            }
            for r in _list(d.get("receipts"))
            if r.get("Amount") is not None
        ],
        "customer_documents": [
            {"title": _s(x.get("DocTitle")), "file_id": x.get("FileId"), "downloadable": False}
            for x in _list(d.get("customer_documents"))
            if _s(x.get("DocTitle"))
        ],
        "maintenance_records": [],
        "support_tickets": [],
        "data_notes": [
            "Record read from the customer database. Due dates are shown as stored; they are not a reconciled "
            "account statement.",
            "Receipt totals are the sum of receipt records only and are not a reconciled outstanding balance.",
            "Receipt and demand PDFs are generated from these records as demonstration copies; "
            "no official document files are stored.",
        ],
    }
    return CustomerRecord.model_validate(raw)
