"""Financial calculation engine: every figure the assistant states about money comes from here.

Each function reads only the signed-in customer's record (``load_record()``, which is scoped to the session), does
its arithmetic in ``Decimal``, and returns a ``Calculation``: the result, the amounts it was built from, the formula,
the source records, and a status:

- ``verified``    every input is in the record and the record says enough to trust the result;
- ``partial``     the arithmetic is exact, but an input could not be fully verified (say so with the answer);
- ``unavailable`` an accurate result is impossible from the record; ``value`` is None and nothing is guessed.

What the source data does and does not hold (checked across all 140 customers):

- Final_Booking_Amount equals the booking-breakup total and the payment-schedule total (Amount + GST) for every
  customer, so the total payable is cross-checked from three places.
- Receipts have no status field (cancelled / reversed / bounced cannot be told apart) and are not allocated to
  installments; there is no customer ledger (adjustments, interest, refunds, credits). Receipt totals are therefore
  "partial" and paid / unpaid installments cannot be determined. The outstanding amount is therefore counted on
  installments only (agreement-value installments + GST − all receipts, never below zero) and is "partial": it is
  not a ledger balance, and other charges (stamp duty, registration, maintenance …) are not part of it.
- No GST rate is recorded, only GST amounts. A rate is used only when the customer gives one, or shown as the rate
  implied by two recorded amounts.

Nothing here writes to the database. Missing values are never treated as zero.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Iterable, Optional

from services.customer_service import load_record
from services.date_query import DateQuery
from services.formatting import parse_date
from services.models import Receipt

log = logging.getLogger("nanded_city.calculations")

ZERO = Decimal("0")
CENT = Decimal("0.01")
VERIFIED, PARTIAL, UNAVAILABLE = "verified", "partial", "unavailable"
_RANK = {VERIFIED: 0, PARTIAL: 1, UNAVAILABLE: 2}
# Statuses that mean a receipt did not credit money to the account (if the source ever records a status).
_VOID_STATUS = ("cancel", "revers", "bounce", "dishonour", "dishonor", "void", "reject", "refund", "fail")


@dataclass
class Line:
    """One amount used in a calculation. ``op`` is how it enters the formula (+, −, ÷, ×, =)."""
    key: str  # what it is, e.g. "receipt", "payable"; the renderer turns it into words
    amount: Optional[Decimal]
    op: Optional[str] = None
    ref: Optional[str] = None  # receipt number, demand number, component name ...
    date: Optional[str] = None
    unit: str = "inr"  # inr | percent | count


@dataclass
class Calculation:
    name: str
    status: str
    value: Optional[Decimal]
    unit: str = "inr"
    lines: list[Line] = field(default_factory=list)
    formula: str = ""  # key of the formula; the renderer words it
    sources: dict[str, int] = field(default_factory=dict)  # record type -> how many records were used
    warnings: list[str] = field(default_factory=list)  # keys of missing-data / assumption notes
    period: Optional[DateQuery] = None
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status != UNAVAILABLE and self.value is not None


def _q(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def _sum(values: Iterable[Decimal]) -> Decimal:
    return sum(values, ZERO)


def _worst(*statuses: str) -> str:
    return max(statuses, key=lambda s: _RANK[s])


def _logged(calc: Calculation) -> Calculation:
    """Debug metadata only: which calculation, its status and record counts — no names, numbers or amounts."""
    log.info("calculation=%s status=%s sources=%s warnings=%s", calc.name, calc.status, calc.sources, calc.warnings)
    return calc


def _in_period(value: Optional[str], period: Optional[DateQuery]) -> bool:
    return period is None or period.matches(parse_date(value))


# --- receipts ------------------------------------------------------------------------------------------------


def _receipt_key(r: Receipt) -> tuple:
    return (r.receipt_date or "", r.amount, (r.cheque_number or "").strip(), (r.payment_mode or "").lower())


def valid_receipts(period: Optional[DateQuery] = None, source: Optional[list[Receipt]] = None
                   ) -> tuple[list[Receipt], list[str], dict[str, Any]]:
    """The receipts that count as payments, with notes on what could not be verified.

    - an exact repeat of a receipt number is counted once;
    - a receipt whose recorded status says cancelled / reversed / bounced is left out;
    - receipts with the same date, amount, instrument and cheque number are kept (they may be separate payments)
      but flagged for the customer to check;
    - without a status field, the total is "based on the available receipt records without status verification".
    """
    record = load_record()
    warnings: list[str] = []
    info: dict[str, Any] = {"duplicates": [], "voided": [], "possible_duplicates": [], "undated": 0}
    seen: set[str] = set()
    kept: list[Receipt] = []
    for r in (record.receipts if source is None else source):
        if r.receipt_number and r.receipt_number in seen:
            info["duplicates"].append(r.receipt_number)
            continue
        if r.receipt_number:
            seen.add(r.receipt_number)
        if r.status and any(w in r.status.lower() for w in _VOID_STATUS):
            info["voided"].append(r.receipt_number)
            continue
        kept.append(r)
    keys: dict[tuple, list[str]] = {}
    for r in kept:
        if (r.cheque_number or "").strip():
            keys.setdefault(_receipt_key(r), []).append(r.receipt_number or "")
    info["possible_duplicates"] = [nums for nums in keys.values() if len(nums) > 1]
    if period is not None:
        info["undated"] = sum(1 for r in kept if parse_date(r.receipt_date) is None)
        kept = [r for r in kept if _in_period(r.receipt_date, period)]
    if not record.receipts or any(not r.status for r in record.receipts):
        warnings.append("receipt_status_unverified")
    if info["duplicates"]:
        warnings.append("duplicate_receipts_removed")
    if info["voided"]:
        warnings.append("voided_receipts_excluded")
    if info["possible_duplicates"]:
        warnings.append("possible_duplicate_receipts")
    if record.excluded_receipts:
        warnings.append("receipts_without_amount")
    if period is not None and info["undated"]:
        warnings.append("undated_receipts_not_in_period")
    return kept, warnings, info


def calculate_total_receipts(period: Optional[DateQuery] = None, receipts: Optional[list[Receipt]] = None,
                             name: str = "total_receipts") -> Calculation:
    """Total Paid = sum of the valid receipt amounts (optionally within a period, or for given receipts)."""
    receipts, warnings, info = valid_receipts(period, receipts)
    record = load_record()
    if not record.receipts:
        return _logged(Calculation(name, UNAVAILABLE, None, warnings=["no_receipts"], period=period))
    if not receipts:
        return _logged(Calculation(name, VERIFIED if period else UNAVAILABLE, ZERO if period else None,
                                   warnings=warnings + (["no_receipts_in_period"] if period else []), period=period,
                                   sources={"receipts": 0}))
    lines = [Line("receipt", r.amount, "+" if i else None, r.receipt_number, r.receipt_date) for i, r in enumerate(receipts)]
    total = _sum(r.amount for r in receipts)
    lines.append(Line("total", total, "="))
    status = PARTIAL if any(w in warnings for w in ("receipt_status_unverified", "possible_duplicate_receipts",
                                                     "receipts_without_amount")) else VERIFIED
    return _logged(Calculation(name, status, total, lines=lines, formula="sum_receipts",
                               sources={"receipts": len(receipts)}, warnings=warnings, period=period, extra=info))


# --- booking / payable ---------------------------------------------------------------------------------------


def _is_gst(title: str) -> bool:
    return title.strip().lower().startswith("gst")


def _is_parent_total(title: str) -> bool:
    t = title.strip().lower()
    return t.startswith("total") or t.endswith(" total") or t in {"grand total", "net total", "booking amount"}


def calculate_booking_total() -> Calculation:
    """Total Booking Amount: the authoritative Final_Booking_Amount, cross-checked with the breakup components.

    The breakup rows are individual components (GST rows are separate, not included in the others); a row that is
    itself a total is left out so nothing is counted twice. Without Final_Booking_Amount the breakup sum is used
    only when it has components and no total rows to reconcile.
    """
    record = load_record()
    recorded = record.customer.final_booking_amount
    items = [i for i in record.booking_amount_breakup if not _is_parent_total(i.particular)]
    parents = len(record.booking_amount_breakup) - len(items)
    breakup = _sum(i.amount for i in items) if items else None
    gst = _sum(i.amount for i in items if _is_gst(i.particular)) if items else None
    lines = [Line("component", i.amount, "+" if n else None, i.particular.strip()) for n, i in enumerate(items)]
    warnings: list[str] = []
    if parents:
        warnings.append("breakup_total_rows_skipped")
    if recorded is not None:
        value = recorded
        if breakup is None:
            status, warnings = VERIFIED, warnings + ["breakup_unavailable"]
        elif abs(recorded - breakup) < Decimal("1"):
            status = VERIFIED
        else:
            status, warnings = PARTIAL, warnings + ["breakup_mismatch"]
        if breakup is not None:
            lines.append(Line("breakup_total", breakup, "="))
        lines.append(Line("booking_amount", recorded, None if breakup is None else "≡", "Final_Booking_Amount"))
        formula = "booking_recorded"
    elif breakup is not None and not parents:
        value, status, formula = breakup, PARTIAL, "booking_breakup_sum"
        warnings.append("booking_amount_not_recorded")
        lines.append(Line("total", breakup, "="))
    else:
        return _logged(Calculation("booking_total", UNAVAILABLE, None, warnings=["booking_amount_unavailable"]))
    extra = {"gst": gst, "excluding_gst": (breakup - gst) if breakup is not None and gst is not None else None,
             "breakup_total": breakup, "components": len(items)}
    return _logged(Calculation("booking_total", status, value, lines=lines, formula=formula,
                               sources={"booking_breakup": len(items), "booking_amount": int(recorded is not None)},
                               warnings=warnings, extra=extra))


def calculate_total_payable() -> Calculation:
    """Verified Total Payable: the booking amount when it agrees with the payment-schedule total (Amount + GST)."""
    booking = calculate_booking_total()
    schedule = load_record().payment_schedules
    sched_total = _sum((e.amount or ZERO) + (e.gst or ZERO) for e in schedule) if schedule else None
    lines = [Line("booking_amount", booking.value)] if booking.value is not None else []
    warnings = list(booking.warnings)
    if sched_total is not None:
        lines.append(Line("schedule_total", sched_total, "≡"))
    if booking.value is None:
        if sched_total is None:
            return _logged(Calculation("total_payable", UNAVAILABLE, None, warnings=["payable_unavailable"]))
        return _logged(Calculation("total_payable", PARTIAL, sched_total, lines=lines, formula="payable",
                                   sources={"payment_schedule": len(schedule)}, warnings=warnings + ["booking_amount_not_recorded"]))
    status = booking.status
    if sched_total is None:
        status, warnings = _worst(status, PARTIAL), warnings + ["schedule_unavailable"]
    elif abs(sched_total - booking.value) >= Decimal("1"):
        status, warnings = PARTIAL, warnings + ["schedule_mismatch"]
    return _logged(Calculation("total_payable", status, booking.value, lines=lines, formula="payable",
                               sources={**booking.sources, "payment_schedule": len(schedule)}, warnings=warnings))


# --- outstanding / percentage --------------------------------------------------------------------------------


def ledger_available() -> bool:
    """Whether the record can show the payments actually credited: a status on every receipt and allocation of
    receipts to charges. The source collection has neither today."""
    # Receipt statuses alone are not enough: without allocation and ledger entries (adjustments, interest, refunds)
    # the credited total cannot be reconciled against the payable amount. No such data exists in the source.
    return False


def calculate_outstanding_balance() -> Calculation:
    """Outstanding on installments = Installments (Amount + GST) − all recorded receipts, never below zero.

    Only the agreement-value installments of the payment schedule count; other charges (stamp duty, registration,
    maintenance, club membership …) are left out. Receipts are not allocated to installments, so every receipt is
    subtracted; when they add up to more than the installments, nothing is outstanding on installments (₹0) and the
    excess is reported. "partial": receipts have no status and no allocation, so this is not a ledger balance.
    Without installments or receipt records: unavailable (a missing figure is never taken as zero)."""
    entries = load_record().payment_schedules
    inst = [e for e in entries if e.is_installment]
    paid = calculate_total_receipts()
    warnings = ["other_charges_excluded"] + [w for w in paid.warnings if w != "no_receipts"]
    if not ledger_available():
        warnings.append("no_payment_allocation")
    amount, gst = _sum(e.amount or ZERO for e in inst), _sum(e.gst or ZERO for e in inst)
    installments = amount + gst
    lines = [Line("installment_amount", amount), Line("installment_gst", gst, "+")] if inst else []
    sources = {"payment_schedule": len(inst), **paid.sources}
    extra: dict[str, Any] = {"installments": installments if inst else None, "installment_count": len(inst),
                             "installment_amount": amount, "installment_gst": gst, "paid": paid, "excess": None}
    if not inst or not paid.ok:
        if paid.value is not None:
            lines.append(Line("recorded_receipts", paid.value))
        missing = (["no_installments"] if not inst else []) + (["no_receipts"] if not paid.ok else [])
        return _logged(Calculation("outstanding_balance", UNAVAILABLE, None, lines=lines,
                                   formula="outstanding_installments", sources=sources,
                                   warnings=list(dict.fromkeys(missing + warnings)), extra=extra))
    if any(e.amount is None for e in inst):
        warnings.append("schedule_entries_without_amount")
    difference = installments - paid.value
    value = max(difference, ZERO)
    if difference < 0:
        extra["excess"] = -difference
        warnings.append("receipts_exceed_installments")
    lines += [Line("recorded_receipts", paid.value, "−"), Line("outstanding", value, "=")]
    return _logged(Calculation("outstanding_balance", PARTIAL, value, lines=lines, formula="outstanding_installments",
                               sources=sources, warnings=list(dict.fromkeys(warnings)), extra=extra))


def calculate_next_due() -> Calculation:
    """Next payment: the first installment (in schedule order) that the recorded receipts do not fully cover.

    Receipts are not allocated to installments, so their total is applied to the installments in order (amount +
    GST each); other charges are left out, as for the outstanding amount. The due date is the one recorded on that
    installment — never derived from another date — and nothing is called overdue. "partial" while receipts are
    unverified; when receipts cover every installment, value is zero and extra["entry"] is None."""
    entries = load_record().payment_schedules
    inst = [e for e in entries if e.is_installment]
    if not inst:
        return _logged(Calculation("next_due", UNAVAILABLE, None, warnings=["no_installments"]))
    paid = calculate_total_receipts()
    paid_value = paid.value if paid.ok else ZERO
    warnings = ["other_charges_excluded"] + [w for w in paid.warnings if w != "no_receipts"]
    if not paid.ok:
        warnings.append("no_receipts_counted_as_unpaid")
    if not ledger_available():
        warnings.append("no_payment_allocation")
    cumulative = ZERO
    for number, e in enumerate(inst, 1):
        total = (e.amount or ZERO) + (e.gst or ZERO)
        cumulative += total
        if cumulative > paid_value:
            remaining = min(cumulative - paid_value, total)
            if not e.due_date:
                warnings.append("next_due_date_not_recorded")
            lines = [Line("installments_through", cumulative), Line("recorded_receipts", paid_value, "−"),
                     Line("remaining_on_installment", remaining, "=")]
            return _logged(Calculation("next_due", PARTIAL, remaining, lines=lines, formula="next_due",
                                       sources={"payment_schedule": number, **paid.sources},
                                       warnings=list(dict.fromkeys(warnings)),
                                       extra={"entry": e, "number": number, "count": len(inst), "installment": total,
                                              "paid": paid_value, "covered": number - 1}))
    lines = [Line("installments_through", cumulative), Line("recorded_receipts", paid_value, "−")]
    return _logged(Calculation("next_due", PARTIAL, ZERO, lines=lines, formula="next_due",
                               sources={"payment_schedule": len(inst), **paid.sources},
                               warnings=list(dict.fromkeys(warnings)),
                               extra={"entry": None, "number": None, "count": len(inst), "installment": None,
                                      "paid": paid_value, "covered": len(inst)}))


def calculate_paid_percentage() -> Calculation:
    """Percentage Paid = Paid / Total Payable × 100 (Remaining = 100 − Paid). Partial while receipts are unverified."""
    payable = calculate_total_payable()
    paid = calculate_total_receipts()
    if payable.value is None or not payable.value or not paid.ok:
        return _logged(Calculation("paid_percentage", UNAVAILABLE, None, unit="percent",
                                   warnings=list(dict.fromkeys(payable.warnings + paid.warnings + ["percentage_inputs_missing"]))))
    pct = _q(paid.value / payable.value * 100)
    lines = [Line("recorded_receipts", paid.value), Line("payable", payable.value, "÷"),
             Line("paid_percent", pct, "=", unit="percent"), Line("remaining_percent", _q(100 - pct), unit="percent")]
    status = _worst(payable.status, paid.status)
    return _logged(Calculation("paid_percentage", status, pct, unit="percent", lines=lines, formula="paid_percent",
                               sources={**payable.sources, **paid.sources},
                               warnings=list(dict.fromkeys(payable.warnings + paid.warnings)),
                               extra={"paid": paid.value, "payable": payable.value}))


# --- demands -------------------------------------------------------------------------------------------------


@dataclass
class DemandRow:
    number: str
    date: Optional[str]
    amount: Decimal
    gst: Optional[Decimal]
    milestone: Optional[str]
    schedule_no: Any

    @property
    def total(self) -> Decimal:
        return self.amount + (self.gst or ZERO)


def _demand_rows() -> tuple[list[DemandRow], list[str]]:
    """Each demand once: a repeated demand number is counted once, and when several letters were raised for the
    same schedule installment and milestone only the latest (the revision) is kept."""
    warnings: list[str] = []
    rows: list[DemandRow] = []
    seen: set[str] = set()
    for raw in load_record().demands:
        number = str(raw.get("ref_no") or raw.get("demand_number") or "")
        if number and number in seen:
            warnings.append("duplicate_demands_removed")
            continue
        seen.add(number)
        try:
            amount = Decimal(str(raw.get("basic_cost")))
        except Exception:  # noqa: BLE001 - an unreadable amount is left out and disclosed, never zeroed
            warnings.append("demands_without_amount")
            continue
        gst = raw.get("tax_amount")
        rows.append(DemandRow(number, raw.get("demand_date"), amount,
                              Decimal(str(gst)) if gst is not None else None, raw.get("milestone"), raw.get("schedule_no")))
    by_schedule: dict[Any, DemandRow] = {}
    singles: list[DemandRow] = []
    for row in rows:
        if row.schedule_no in (None, "", 0):
            singles.append(row)
            continue
        key = (row.schedule_no, " ".join(str(row.milestone or "").lower().split()))
        current = by_schedule.get(key)
        if current is None:
            by_schedule[key] = row
        else:
            warnings.append("revised_demands_latest_only")
            newer = (parse_date(row.date) or date.min) >= (parse_date(current.date) or date.min)
            by_schedule[key] = row if newer else current
    latest = {id(r) for r in by_schedule.values()}
    kept = [r for r in rows if r in singles or id(r) in latest]
    if load_record().excluded_demands:
        warnings.append("demands_without_amount")
    if any(r.gst is None for r in kept):
        warnings.append("demand_gst_missing")
    return kept, list(dict.fromkeys(warnings))


def calculate_demand_total(period: Optional[DateQuery] = None, latest: bool = False) -> Calculation:
    """Demanded amount (Amount + GST per letter): one letter, the latest letter, or the sum over a period / all."""
    rows, warnings = _demand_rows()
    if not load_record().demands:
        return _logged(Calculation("demand_total", UNAVAILABLE, None, warnings=["no_demands"], period=period))
    if latest:
        dated = [r for r in rows if parse_date(r.date)]
        if not dated:
            return _logged(Calculation("demand_total", UNAVAILABLE, None, warnings=warnings + ["no_dated_demands"]))
        rows = [max(dated, key=lambda r: parse_date(r.date))]
    elif period is not None:
        undated = sum(1 for r in rows if parse_date(r.date) is None)
        rows = [r for r in rows if _in_period(r.date, period)]
        if undated:
            warnings.append("undated_demands_not_in_period")
    if not rows:
        return _logged(Calculation("demand_total", VERIFIED, ZERO, warnings=warnings + ["no_demands_in_period"],
                                   period=period, sources={"demands": 0}))
    lines: list[Line] = []
    for n, r in enumerate(rows):
        lines.append(Line("demand_amount", r.amount, "+" if n else None, r.number, r.date))
        if r.gst is not None:
            lines.append(Line("demand_gst", r.gst, "+", r.number, r.date))
    total = _sum(r.total for r in rows)
    lines.append(Line("total", total, "="))
    status = PARTIAL if any(w in warnings for w in ("demand_gst_missing", "demands_without_amount")) else VERIFIED
    if period is not None and "undated_demands_not_in_period" in warnings:
        status = PARTIAL
    return _logged(Calculation("demand_total", status, total, lines=lines, formula="sum_demands",
                               sources={"demands": len(rows)}, warnings=warnings, period=period,
                               extra={"count": len(rows), "single": len(rows) == 1,
                                      "rows": rows, "amount": _sum(r.amount for r in rows),
                                      "gst": _sum(r.gst or ZERO for r in rows)}))


# --- payment schedule ----------------------------------------------------------------------------------------


def calculate_payment_schedule(period: Optional[DateQuery] = None) -> Calculation:
    """Total scheduled (Amount + GST), installment and charge counts, and — for a period — the amount whose due
    date falls in it. Blank due dates are never assumed; paid / unpaid installments need allocation data, which
    the record does not have."""
    entries = load_record().payment_schedules
    if not entries:
        return _logged(Calculation("payment_schedule", UNAVAILABLE, None, warnings=["no_schedule"], period=period))
    warnings = ["installment_payment_status_unavailable"]
    inst = [e for e in entries if e.is_installment]
    chosen = entries
    if period is not None:
        blank = [e for e in entries if parse_date(e.due_date) is None]
        chosen = [e for e in entries if parse_date(e.due_date) is not None and _in_period(e.due_date, period)]
        if blank:
            warnings.append("blank_due_dates_not_in_period")
    lines = []
    for n, e in enumerate(chosen):
        lines.append(Line("schedule_entry", (e.amount or ZERO) + (e.gst or ZERO), "+" if n else None,
                          (e.milestone or e.description or "").strip() or None, e.due_date))
    total = _sum((e.amount or ZERO) + (e.gst or ZERO) for e in chosen)
    lines.append(Line("total", total, "="))
    missing_amount = sum(1 for e in chosen if e.amount is None)
    if missing_amount:
        warnings.append("schedule_entries_without_amount")
    status = PARTIAL if (period is not None and "blank_due_dates_not_in_period" in warnings) or missing_amount else VERIFIED
    return _logged(Calculation("payment_schedule", status, total, lines=lines, formula="sum_schedule",
                               sources={"payment_schedule": len(chosen)}, warnings=warnings, period=period,
                               extra={"entries": len(entries), "installments": len(inst),
                                      "charges": len(entries) - len(inst), "matched": len(chosen),
                                      "with_due_date": sum(1 for e in entries if parse_date(e.due_date))}))


# --- GST, percentages, comparisons ---------------------------------------------------------------------------


def calculate_gst(taxable: Optional[Decimal], rate: Optional[Decimal], base_key: str = "taxable",
                  tax_inclusive: bool = False) -> Calculation:
    """GST = Taxable × Rate / 100. The rate must be given (it is never assumed); a tax-inclusive base is refused so
    tax is not applied twice."""
    if taxable is None:
        return _logged(Calculation("gst", UNAVAILABLE, None, warnings=["taxable_amount_unavailable"]))
    if rate is None:
        return _logged(Calculation("gst", UNAVAILABLE, None, warnings=["gst_rate_not_recorded"],
                                   lines=[Line(base_key, taxable)]))
    if tax_inclusive:
        return _logged(Calculation("gst", UNAVAILABLE, None, warnings=["base_includes_gst"], lines=[Line(base_key, taxable)]))
    value = _q(taxable * rate / 100)
    lines = [Line(base_key, taxable), Line("rate", rate, "×", unit="percent"), Line("gst", value, "=")]
    return _logged(Calculation("gst", VERIFIED, value, lines=lines, formula="gst", warnings=["rate_given_by_customer"]))


def recorded_gst() -> Calculation:
    """GST as recorded in the booking breakup ("GST on X" rows), with the rate each pair implies."""
    items = load_record().booking_amount_breakup
    by_name = {i.particular.strip().lower(): i for i in items}
    lines, implied = [], {}
    for n, i in enumerate(i for i in items if _is_gst(i.particular)):
        lines.append(Line("gst_component", i.amount, "+" if n else None, i.particular.strip()))
        base = by_name.get(i.particular.strip().lower().removeprefix("gst on").strip())
        if base is not None and base.amount:
            implied[base.particular.strip()] = _q(i.amount / base.amount * 100)
    if not lines:
        return _logged(Calculation("recorded_gst", UNAVAILABLE, None, warnings=["gst_not_recorded"]))
    total = _sum(i.amount for i in items if _is_gst(i.particular))
    lines.append(Line("total", total, "="))
    return _logged(Calculation("recorded_gst", VERIFIED, total, lines=lines, formula="sum_gst",
                               sources={"booking_breakup": len(lines) - 1}, warnings=["gst_rate_not_recorded"],
                               extra={"implied_rates": implied}))


def calculate_percentage_of(base: Calculation, rate: Decimal) -> Calculation:
    """Rate % of a verified amount (e.g. 10% of the booking amount)."""
    if not base.ok:
        return _logged(Calculation("percentage_of", UNAVAILABLE, None, warnings=base.warnings or ["base_unavailable"]))
    value = _q(base.value * rate / 100)
    lines = [Line(base.name, base.value), Line("rate", rate, "×", unit="percent"), Line("result", value, "=")]
    return _logged(Calculation("percentage_of", base.status, value, lines=lines, formula="percentage_of",
                               sources=base.sources, warnings=base.warnings, extra={"base": base.name}))


def compare_financial_amounts(a: Calculation, b: Calculation) -> Calculation:
    """Difference (A − B) and B as a share of A. The difference is a comparison of two figures, not a balance."""
    if not a.ok or not b.ok:
        return _logged(Calculation("comparison", UNAVAILABLE, None,
                                   warnings=list(dict.fromkeys(a.warnings + b.warnings + ["comparison_inputs_missing"])),
                                   extra={"a": a, "b": b}))
    diff = a.value - b.value
    share = _q(b.value / a.value * 100) if a.value else None
    lines = [Line(a.name, a.value), Line(b.name, b.value, "−"), Line("difference", diff, "=")]
    if share is not None:
        lines.append(Line("share", share, unit="percent"))
    warnings = list(dict.fromkeys(a.warnings + b.warnings + ["difference_not_a_balance"]))
    return _logged(Calculation("comparison", _worst(a.status, b.status), diff, lines=lines, formula="compare",
                               sources={**a.sources, **b.sources}, warnings=warnings,
                               extra={"a": a, "b": b, "share": share}))


def calculate_latest_receipts(n: int) -> Calculation:
    """The total of the n most recent receipts."""
    receipts, warnings, info = valid_receipts()
    ordered = sorted(enumerate(receipts), key=lambda p: (parse_date(p[1].receipt_date) or date.min, p[0]), reverse=True)
    chosen = [r for _, r in ordered[:n]]
    calc = calculate_total_receipts(receipts=chosen, name="latest_receipts")
    calc.warnings = list(dict.fromkeys(calc.warnings + warnings))
    calc.extra.update(info, requested=n)
    return calc
