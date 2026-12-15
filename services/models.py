"""Pydantic models describing the sanitized demo record. Unknown fields are ignored."""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any, Optional

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator


def _to_decimal(value: Any) -> Optional[Decimal]:
    if value is None:
        return None
    if isinstance(value, (int, Decimal)):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(str(value))
    text = re.sub(r"[₹,\s]|Rs\.?|INR", "", str(value), flags=re.IGNORECASE)
    text = text.rstrip("%")
    if not text:
        return None
    try:
        return Decimal(text)
    except InvalidOperation:
        return None


def _blank_to_none(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


class _Base(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class CustomerInfo(_Base):
    customer_name: str = "Demo Customer"
    project_name: Optional[str] = None
    building_name: Optional[str] = None
    wing_name: Optional[str] = None
    floor_name: Optional[str] = None
    unit_name: Optional[str] = Field(default=None, validation_alias=AliasChoices("unit_name", "unit", "unit_no"))
    booking_date: Optional[str] = None
    # Final_Booking_Amount in the customer collection: the total booking amount (flat price incl. GST and charges).
    final_booking_amount: Optional[Decimal] = Field(
        default=None, validation_alias=AliasChoices("final_booking_amount", "Final_Booking_Amount", "booking_amount")
    )

    @field_validator("project_name", "building_name", "wing_name", "floor_name", "unit_name", "booking_date", mode="before")
    @classmethod
    def _strip(cls, v: Any) -> Optional[str]:
        return _blank_to_none(v)

    @field_validator("final_booking_amount", mode="before")
    @classmethod
    def _amount(cls, v: Any) -> Optional[Decimal]:
        result = _to_decimal(v)
        return result if result is not None and result > 0 else None  # 0 / blank = not recorded


class BreakupItem(_Base):
    particular: str = Field(validation_alias=AliasChoices("particular", "particulars", "description", "name"))
    amount: Decimal

    @field_validator("amount", mode="before")
    @classmethod
    def _amount(cls, v: Any) -> Decimal:
        result = _to_decimal(v)
        if result is None:
            raise ValueError("amount is required")
        return result


class ScheduleEntry(_Base):
    entry_type: Optional[str] = Field(default=None, validation_alias=AliasChoices("entry_type", "type"))
    description: Optional[str] = Field(
        default=None, validation_alias=AliasChoices("description", "charge_description", "particular", "particulars")
    )
    milestone: Optional[str] = Field(
        default=None, validation_alias=AliasChoices("milestone", "payment_milestone", "stage")
    )
    percentage: Optional[Decimal] = Field(
        default=None, validation_alias=AliasChoices("percentage", "installment_percentage", "percent")
    )
    amount: Optional[Decimal] = None
    gst: Optional[Decimal] = Field(default=None, validation_alias=AliasChoices("gst", "gst_amount", "tax"))
    schedule_date: Optional[str] = None
    due_date: Optional[str] = None
    demand_date: Optional[str] = None

    @field_validator("percentage", "amount", "gst", mode="before")
    @classmethod
    def _decimal(cls, v: Any) -> Optional[Decimal]:
        return _to_decimal(v)

    @field_validator("entry_type", "description", "milestone", "schedule_date", "due_date", "demand_date", mode="before")
    @classmethod
    def _strip(cls, v: Any) -> Optional[str]:
        return _blank_to_none(v)

    @property
    def is_installment(self) -> bool:
        if self.entry_type:
            return self.entry_type.lower() in {"installment", "instalment", "agreement_installment", "agreement"}
        return self.percentage is not None


class Receipt(_Base):
    receipt_number: Optional[str] = Field(
        default=None, validation_alias=AliasChoices("receipt_number", "receipt_no", "receipt_num")
    )
    receipt_date: Optional[str] = None
    payment_mode: Optional[str] = Field(default=None, validation_alias=AliasChoices("payment_mode", "mode"))
    bank_name: Optional[str] = Field(default=None, validation_alias=AliasChoices("bank_name", "bank"))
    amount: Decimal
    narration: Optional[str] = Field(default=None, validation_alias=AliasChoices("narration", "remarks"))
    transfer_date: Optional[str] = None
    utr_number: Optional[str] = Field(default=None, validation_alias=AliasChoices("utr_number", "utr_no", "utr"))
    tds_amount: Optional[Decimal] = None
    cheque_number: Optional[str] = None
    status: Optional[str] = None  # transaction status, when the source records one (it does not today)

    @field_validator("amount", mode="before")
    @classmethod
    def _amount(cls, v: Any) -> Decimal:
        result = _to_decimal(v)
        if result is None:
            raise ValueError("amount is required")
        return result

    @field_validator("tds_amount", mode="before")
    @classmethod
    def _tds(cls, v: Any) -> Optional[Decimal]:
        return _to_decimal(v)

    @field_validator(
        "receipt_number", "receipt_date", "payment_mode", "bank_name", "narration", "transfer_date", "utr_number",
        mode="before",
    )
    @classmethod
    def _strip(cls, v: Any) -> Optional[str]:
        return _blank_to_none(v)


class BankAccount(_Base):
    """Collection account printed on a demand note (per project)."""

    account_number: Optional[str] = None
    ifsc_code: Optional[str] = Field(default=None, validation_alias=AliasChoices("ifsc_code", "ifsc"))
    account_type: Optional[str] = None
    bank_name_branch: Optional[str] = Field(
        default=None, validation_alias=AliasChoices("bank_name_branch", "bank_name", "bank")
    )
    beneficiary_name: Optional[str] = None

    @field_validator("account_number", "ifsc_code", "account_type", "bank_name_branch", "beneficiary_name", mode="before")
    @classmethod
    def _strip(cls, v: Any) -> Optional[str]:
        return _blank_to_none(v)


class Demand(_Base):
    """One demand note. Amounts are taken from the record as issued; missing totals are derived in Python."""

    demand_number: Optional[str] = Field(default=None, validation_alias=AliasChoices("demand_number", "demand_no"))
    ref_no: Optional[str] = Field(default=None, validation_alias=AliasChoices("ref_no", "reference_no", "refno"))
    demand_date: Optional[str] = None
    milestone: Optional[str] = Field(default=None, validation_alias=AliasChoices("milestone", "payment_milestone"))
    agreement_date: Optional[str] = None
    unit_type: str = "Apartment"
    unit_label: Optional[str] = None  # e.g. "B-903"; defaults to the record's unit name
    project_label: Optional[str] = None  # e.g. "ANTARA (NRD-14A)"; defaults to the record's project name
    particulars: Optional[str] = Field(default=None, validation_alias=AliasChoices("particulars", "description"))
    basic_cost: Decimal
    land_value_deduction: Optional[Decimal] = None
    land_value_note: str = "Less : Value of land as per Notification No. 11/2017 Central Tax(Rate) dated 28.06.17"
    taxable_value: Optional[Decimal] = None
    cgst_rate: Optional[Decimal] = None
    sgst_rate: Optional[Decimal] = None
    cgst_amount: Optional[Decimal] = None
    sgst_amount: Optional[Decimal] = None
    tax_amount: Optional[Decimal] = None
    total_after_tax: Optional[Decimal] = None
    part_payment: Optional[Decimal] = None
    current_due: Optional[Decimal] = None
    previous_balance_unit: Optional[Decimal] = Field(
        default=None, validation_alias=AliasChoices("previous_balance_unit", "previous_balance_apartment")
    )
    previous_balance_tax: Optional[Decimal] = None
    total_payable: Optional[Decimal] = None
    payee_name: Optional[str] = None  # "Cheque/DD drawn should be in favor of ..."
    bank_account: Optional[BankAccount] = None
    payment_within_days: int = 15
    interest_clause: Optional[str] = "5.1"
    enclosure: Optional[str] = "Architect Certificate"
    sample_data: bool = False  # dummy entry for demonstration; the PDF is watermarked "SAMPLE"
    demonstration_copy: bool = False  # generated from record data (no official file); the PDF says so
    due_date: Optional[str] = None

    @field_validator(
        "basic_cost", "land_value_deduction", "taxable_value", "cgst_rate", "sgst_rate", "cgst_amount",
        "sgst_amount", "tax_amount", "total_after_tax", "part_payment", "current_due", "previous_balance_unit",
        "previous_balance_tax", "total_payable", mode="before",
    )
    @classmethod
    def _decimal(cls, v: Any) -> Optional[Decimal]:
        return _to_decimal(v)

    @field_validator(
        "demand_number", "ref_no", "demand_date", "milestone", "agreement_date", "unit_label", "project_label",
        "particulars", "payee_name", "interest_clause", "enclosure", "due_date", mode="before",
    )
    @classmethod
    def _strip(cls, v: Any) -> Optional[str]:
        return _blank_to_none(v)


class CustomerRecord(_Base):
    customer: CustomerInfo
    booking_amount_breakup: list[BreakupItem] = []
    payment_schedules: list[ScheduleEntry] = []
    demands: list[dict[str, Any]] = []
    receipts: list[Receipt] = []
    excluded_receipts: int = 0  # source entries without an amount: left out, never counted as zero
    excluded_demands: int = 0
    customer_documents: list[dict[str, Any]] = []
    maintenance_records: list[dict[str, Any]] = []
    support_tickets: list[dict[str, Any]] = []
    data_notes: list[str] = []
