"""PDF documents for the customer: payment receipt and demand note.

Both layouts follow the company's own documents (sample "payment_receipt.pdf" and
demand note "474008.pdf"). Every value printed comes from the record; the only
arithmetic is the deterministic fill-in of totals a demand entry leaves blank.
"""
from __future__ import annotations

import io
from datetime import date
from functools import lru_cache
from pathlib import Path
from decimal import ROUND_HALF_UP, Decimal
from typing import Optional

from reportlab.lib.colors import HexColor, black
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.platypus import Paragraph
from xml.sax.saxutils import escape

from services.formatting import parse_date
from services.models import CustomerInfo, Demand, Receipt

COMPANY_NAME = "Nanded City Development And Construction Company Ltd."
PAGE_W, PAGE_H = A4
# Company logo (rendered from the frontend's nanded-city-logo.svg, transparent background).
LOGO_PATH = Path(__file__).resolve().parent.parent / "assets" / "nanded_city_logo.png"


@lru_cache(maxsize=1)
def _logo() -> Optional[ImageReader]:
    return ImageReader(str(LOGO_PATH)) if LOGO_PATH.is_file() else None

# --- formatting helpers ----------------------------------------------------------

_ONES = [
    "", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve",
    "Thirteen", "Fourteen", "Fifteen", "Sixteen", "Seventeen", "Eighteen", "Nineteen",
]
_TENS = ["", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty", "Ninety"]
_DAYS_WORDS = {7: "SEVEN", 10: "TEN", 15: "FIFTEEN", 21: "TWENTY-ONE", 30: "THIRTY", 45: "FORTY-FIVE", 60: "SIXTY"}


def _two_digits(n: int, hyphen: bool) -> str:
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    if not ones:
        return _TENS[tens]
    return f"{_TENS[tens]}{'-' if hyphen else ' '}{_ONES[ones].lower() if hyphen else _ONES[ones]}"


def amount_in_words(value: Decimal) -> str:
    """Indian-system words as printed on demand notes, e.g. 1687319 ->
    'Sixteen Lac Eighty-seven Thousand Three Hundred Nineteen Only'."""
    rupees = int(Decimal(value).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    if rupees == 0:
        return "Zero Only"
    parts: list[str] = []
    crore, rest = divmod(rupees, 10_000_000)
    lac, rest = divmod(rest, 100_000)
    thousand, rest = divmod(rest, 1000)
    hundred, rest = divmod(rest, 100)
    if crore:
        parts.append(f"{amount_in_words(Decimal(crore)).removesuffix(' Only')} Crore")
    if lac:
        parts.append(f"{_two_digits(lac, True)} Lac")
    if thousand:
        parts.append(f"{_two_digits(thousand, True)} Thousand")
    if hundred:
        parts.append(f"{_ONES[hundred]} Hundred")
    if rest:
        parts.append(_two_digits(rest, True))
    return " ".join(parts) + " Only"


def amount_in_words_with_paise(value: Decimal) -> str:
    """As amount_in_words, adding paise when the amount has them: '... Seventy-seven and Twenty-four Paise Only'."""
    amount = Decimal(value).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    rupees, paise = int(amount), int((amount - int(amount)) * 100)
    if not paise:
        return amount_in_words(Decimal(rupees))
    head = amount_in_words(Decimal(rupees)).removesuffix(" Only") if rupees else "Zero"
    return f"{head} and {_two_digits(paise, True)} Paise Only"


def _money(value: Optional[Decimal]) -> str:
    """Demand-note style: 2,018,532.00"""
    return f"{Decimal(value or 0):,.2f}"


def _receipt_amount(value: Decimal) -> str:
    """Receipt style: 484200 (paise only when present)."""
    q = Decimal(value).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return f"{q:.0f}" if q == q.to_integral_value() else f"{q:.2f}"


def _date(value: Optional[str], fmt: str) -> str:
    parsed: Optional[date] = parse_date(value)
    if parsed is None:
        return value or ""
    return parsed.strftime(fmt)


def _rate(value: Optional[Decimal]) -> str:
    return f"{Decimal(value).normalize():f}" if value is not None else ""


def _whole(value: Decimal) -> Decimal:
    return value.quantize(Decimal("1"), rounding=ROUND_HALF_UP)


# --- demand figures ----------------------------------------------------------------


def demand_figures(d: Demand) -> dict[str, Optional[Decimal]]:
    """Use the figures stored on the demand; derive only those left blank."""
    zero = Decimal("0")
    land = d.land_value_deduction
    taxable = d.taxable_value if d.taxable_value is not None else d.basic_cost - (land or zero)
    cgst = d.cgst_amount
    if cgst is None and d.cgst_rate is not None:
        cgst = _whole(taxable * d.cgst_rate / 100)
    sgst = d.sgst_amount
    if sgst is None and d.sgst_rate is not None:
        sgst = _whole(taxable * d.sgst_rate / 100)
    tax = d.tax_amount if d.tax_amount is not None else (cgst or zero) + (sgst or zero)
    total_after_tax = d.total_after_tax if d.total_after_tax is not None else d.basic_cost + tax
    part = d.part_payment or zero
    current_due = d.current_due if d.current_due is not None else total_after_tax - part
    prev_unit = d.previous_balance_unit or zero
    prev_tax = d.previous_balance_tax or zero
    total_payable = d.total_payable if d.total_payable is not None else current_due + prev_unit + prev_tax
    return {
        "basic_cost": d.basic_cost,
        "land": land,
        "taxable": taxable,
        "cgst": cgst,
        "sgst": sgst,
        "tax": tax,
        "total_after_tax": total_after_tax,
        "part_payment": part,
        "current_due": current_due,
        "prev_unit": prev_unit,
        "prev_tax": prev_tax,
        "total_payable": total_payable,
    }


# --- demand note -------------------------------------------------------------------

_BODY = ParagraphStyle("body", fontName="Helvetica", fontSize=8, leading=9.4, alignment=TA_JUSTIFY)
_CELL = ParagraphStyle("cell", fontName="Helvetica", fontSize=8, leading=9.2)


def _para(c: Canvas, html: str, x: float, top: float, width: float, style: ParagraphStyle = _BODY) -> float:
    """Draw a wrapped paragraph whose first line starts at `top` (distance from page top). Returns its bottom."""
    p = Paragraph(html, style)
    _, h = p.wrap(width, PAGE_H)
    p.drawOn(c, x, PAGE_H - top - h)
    return top + h


def _text(c: Canvas, x: float, top: float, text: str, font: str = "Helvetica", size: float = 8, right: bool = False,
          center: bool = False) -> None:
    c.setFont(font, size)
    y = PAGE_H - top
    if right:
        c.drawRightString(x, y, text)
    elif center:
        c.drawCentredString(x, y, text)
    else:
        c.drawString(x, y, text)


def _hline(c: Canvas, x1: float, x2: float, top: float, width: float = 0.6) -> None:
    c.setLineWidth(width)
    c.line(x1, PAGE_H - top, x2, PAGE_H - top)


def _vline(c: Canvas, x: float, top1: float, top2: float, width: float = 0.6) -> None:
    c.setLineWidth(width)
    c.line(x, PAGE_H - top1, x, PAGE_H - top2)


def render_demand_pdf(d: Demand, customer: CustomerInfo, customer_address: Optional[str] = None) -> bytes:
    f = demand_figures(d)
    buf = io.BytesIO()
    c = Canvas(buf, pagesize=A4)
    title = f"DEMAND NOTE - {d.demand_number}" if d.demand_number else "DEMAND NOTE"
    c.setTitle(title)
    c.setAuthor(COMPANY_NAME)
    c.setFillColor(black)

    L, R = 50.0, 562.0  # text margins
    TL, TR, COL = 42.0, 562.0, 488.0  # table left/right and amount-column divider
    unit = f"{d.unit_type} {d.unit_label or customer.unit_name or ''}".strip()
    project = d.project_label or customer.project_name or ""
    subject_property = f"{unit}  in  {project}".strip()
    demand_date = _date(d.demand_date, "%d-%b-%Y")

    _text(c, PAGE_W / 2 + 12, 31, title, "Helvetica-Bold", 9.5, center=True)
    if d.ref_no:
        _text(c, L, 52, "RefNo : DN/ ", "Helvetica", 8)
        _text(c, L + stringWidth("RefNo : DN/ ", "Helvetica", 8), 52, d.ref_no, "Helvetica", 8.5)
    y = 70.0
    _text(c, L, y, customer.customer_name)
    y += 15
    if customer_address:
        y = _para(c, escape(customer_address), L, y - 7, 360, _CELL) + 13
    else:
        y += 4

    _para(c, f"<b>Subject</b> : Payment towards your {escape(subject_property)}".replace("  ", "&nbsp; "),
          L, y - 7, R - L - 90, _CELL)
    _text(c, R, y - 1.5, demand_date, right=True)
    y += 21
    if d.milestone:
        _text(c, L, y, f"Payment Milestone : {d.milestone}")
        y += 18
    _text(c, L, y, f"Dear {customer.customer_name}")
    y += 11

    agreement = _date(d.agreement_date, "%d-%B-%Y")
    intro = (
        f"This refers to the agreement{f' dated {agreement}' if agreement else ''} executed between us for the "
        "purchase of the above mentioned property. We are pleased to inform you that on completion of the above "
        f"mentioned milestone your payment is due for {subject_property.replace('  ', ' ')}. "
        f"{f'The {d.enclosure} is attached herewith. ' if d.enclosure else ''}"
        "As per payment terms of the agreement the below mentioned amount has become due from you. "
        "You are requested to make payments as per the statement below:"
    )
    y = _para(c, escape(intro), L, y, R - L) + 18

    # ---- statement table ----
    top = y
    _text(c, L, top + 13.5, "Particulars")
    _text(c, TR - 6, top + 13.5, "Amount", right=True)
    hdr = top + 20.5
    _hline(c, TL, TR, hdr)
    particulars = d.particulars or f"Construction of Complex Installment - {d.milestone or ''}"
    row_bottom = _para(c, f"{escape(particulars)} Basic Cost", L, hdr + 7, 340, _CELL)
    _text(c, TR - 6, hdr + 13.5, _money(f["basic_cost"]), right=True)

    IL, IAMT = 71.0, 466.0  # inner box left edge, inner amount right edge
    inner_top = max(row_bottom + 4, hdr + 30)
    iy = inner_top + 9.5
    has_tax_breakup = f["land"] is not None or f["cgst"] is not None or f["sgst"] is not None
    if not has_tax_breakup:  # the record gives only a GST amount: no taxable-value box
        inner_top = iy = inner_bottom = max(row_bottom + 4, hdr + 22) - 3.5
    if has_tax_breakup and f["land"] is not None:
        note_bottom = _para(c, escape(d.land_value_note), IL + 7, iy - 7.3, 245, _CELL)
        _text(c, IAMT, iy, _money(f["land"]), right=True)
        iy = note_bottom + 9.5
    if has_tax_breakup:
        _text(c, IL + 7, iy, "Taxable Value For GST")
        _text(c, IAMT, iy, _money(f["taxable"]), right=True)
    if f["cgst"] is not None:
        iy += 15
        _text(c, IL + 7, iy, f"Add - CGST @ {_rate(d.cgst_rate)} %".replace("@  %", "@"))
        _text(c, IAMT, iy, _money(f["cgst"]), right=True)
    if f["sgst"] is not None:
        iy += 12.3
        _text(c, IL + 7, iy, f"Add - SGST @ {_rate(d.sgst_rate)} %".replace("@  %", "@"))
        _text(c, IAMT, iy, _money(f["sgst"]), right=True)
    if has_tax_breakup:
        inner_bottom = iy + 3.5
        _hline(c, IL, COL, inner_top)
        _vline(c, IL, inner_top, inner_bottom)
        _hline(c, IL, COL, inner_bottom)

    y = inner_bottom + 12.5
    _text(c, IL + 7, y, "Tax Amount : GST")
    _text(c, TR - 6, y, _money(f["tax"]), right=True)
    y += 17
    _text(c, L, y, "Total Amount After Tax", "Helvetica-Bold")
    _text(c, TR - 6, y, _money(f["total_after_tax"]), "Helvetica-Bold", right=True)
    if d.part_payment is not None:
        y += 11
        _text(c, IL + 4, y, "Less: Part Payment")
        _text(c, TR - 6, y, _money(f["part_payment"]), right=True)
    y += 5
    _hline(c, TL, TR, y)
    y += 25 if d.part_payment is not None else 15
    for label, key in (
        ("Current Due", "current_due"),
        (f"Previous Balance ({d.unit_type})", "prev_unit"),
        ("Previous Balance (Service Tax / VAT / GST)", "prev_tax"),
    ):
        if key == "prev_unit" and d.previous_balance_unit is None:
            continue
        if key == "prev_tax" and d.previous_balance_tax is None:
            continue
        _text(c, L, y, label, "Helvetica-Bold")
        _text(c, TR - 6, y, _money(f[key]), right=True)
        y += 13.8
    y -= 5.5
    _hline(c, TL, TR, y, 0.9)
    y += 13.5
    _text(c, L, y, "Total Amount Payable", "Helvetica-Bold")
    _text(c, TR - 6, y, _money(f["total_payable"]), "Helvetica-Bold", right=True)
    bottom = y + 9.5
    c.setLineWidth(0.6)
    c.rect(TL, PAGE_H - bottom, TR - TL, bottom - top)
    _vline(c, COL, top, bottom)
    _hline(c, COL, TR, bottom, 1.6)  # heavier rule under the payable amount, as on the printed note

    # ---- payment instructions ----
    payable = _money(f["total_payable"])
    payee = d.payee_name or (d.bank_account.beneficiary_name if d.bank_account else None)
    request = (
        f"We request you to pay Rs. {payable} (Rupees {escape(amount_in_words_with_paise(f['total_payable'] or Decimal(0)))}) "
        "by cheque/DD/NEFT/RTGS."
        + (f" Cheque/DD drawn should be in favor of <b>{escape(payee)}</b>." if payee else "")
    )
    y = _para(c, request, L, bottom + 9, R - L)

    bank = d.bank_account
    if bank:
        y += 2
        c.setFont("Helvetica-Bold", 8)
        heading = "Bank account details :"
        _text(c, L, y + 7, heading, "Helvetica-Bold")
        _hline(c, L, L + stringWidth(heading, "Helvetica-Bold", 8), y + 8.3, 0.5)
        y += 9
        for label, value in (
            ("Account Number", bank.account_number),
            ("IFSC Code", bank.ifsc_code),
            ("Type of Account", bank.account_type),
            ("Bank Name and Branch", bank.bank_name_branch),
            ("Beneficiary Name", bank.beneficiary_name),
        ):
            if not value:
                continue
            _para(c, escape(label), 60, y + 1, 160, _CELL)
            y = _para(c, f"<b>:</b> {escape(value)}", 223, y + 1, R - 223, _CELL) + 1.6

    days = d.payment_within_days
    days_words = _DAYS_WORDS.get(days, str(days))
    from_date = _date(d.demand_date, "%d/%m/%Y")
    due = _date(d.due_date, "%d/%m/%Y")
    deadline = (f"in any case on or before {due}." if due
                else f"in any case within {days_words} days{f' from {from_date}' if from_date else ''}.")
    closing = (
        "We once again solicit your co-operation by asking for making immediate payment of the above amount, "
        f"{deadline}"
        "Any further delay will attract <b>delayed payments interest as agreed upon in the above said agreement"
        + (f" as per clause no. {escape(d.interest_clause)}" if d.interest_clause else "")
        + "</b>"
    )
    y = _para(c, closing, L, y + 1, R - L) + 15
    _text(c, L, y, "Please take note of the above and do the needful.")
    y += 15.5
    _text(c, L, y, "Thanking you.")
    y += 31
    _text(c, L, y, f"For {COMPANY_NAME}", "Helvetica-Bold")
    if d.enclosure:
        y += 9.5
        _text(c, L, y, f"Encl: {d.enclosure}", size=6)

    if d.sample_data:
        _watermark(c, "SAMPLE", "SAMPLE DATA - for demonstration only. Not a valid demand note.")
    elif d.demonstration_copy:
        _watermark(c, "DEMONSTRATION COPY", "DEMONSTRATION COPY - generated from your account records. "
                   "Not an official demand letter; contact the CRM office for the original.", size=58)
    c.showPage()
    c.save()
    return buf.getvalue()


def _watermark(c: Canvas, mark: str, footer: str, size: float = 96) -> None:
    c.saveState()
    c.setFillColor(HexColor("#c0392b"))
    c.setFillAlpha(0.12)
    c.setFont("Helvetica-Bold", size)
    c.translate(PAGE_W / 2, PAGE_H / 2)
    c.rotate(35)
    c.drawCentredString(0, -30, mark)
    c.restoreState()
    c.setFillColor(HexColor("#c0392b"))
    c.setFont("Helvetica-Bold", 7.5)
    c.drawCentredString(PAGE_W / 2, 22, footer)
    c.setFillColor(black)


# --- payment receipt ---------------------------------------------------------------

_GREY_TEXT = HexColor("#a6a6a6")
_GREY_LINE = HexColor("#d9d9d9")
_CARD_LINE = HexColor("#c4c4c4")
_FOOTER_GREY = HexColor("#8c8c8c")


def _person_icon(c: Canvas, cx: float, cy: float, r: float) -> None:
    """Filled circle with a cut-out head and shoulders (the account icon on the receipt)."""
    c.setFillColor(HexColor("#555555"))
    c.circle(cx, cy, r, stroke=0, fill=1)
    c.setFillColor(HexColor("#ffffff"))
    c.circle(cx, cy + r * 0.22, r * 0.36, stroke=0, fill=1)
    p = c.beginPath()
    p.moveTo(cx - r * 0.62, cy - r * 0.55)
    p.curveTo(cx - r * 0.45, cy - r * 0.18, cx + r * 0.45, cy - r * 0.18, cx + r * 0.62, cy - r * 0.55)
    p.curveTo(cx + r * 0.4, cy - r * 0.8, cx - r * 0.4, cy - r * 0.8, cx - r * 0.62, cy - r * 0.55)
    c.drawPath(p, stroke=0, fill=1)


def _spaced(c: Canvas, x: float, baseline: float, text: str, font: str, size: float, spacing: float, color) -> None:
    t = c.beginText(x, PAGE_H - baseline)
    t.setFont(font, size)
    t.setCharSpace(spacing)
    t.setFillColor(color)
    t.textOut(text)
    t.setCharSpace(0)
    c.drawText(t)


def _fit(text: str, font: str, size: float, width: float) -> float:
    """Shrink the font size so a single line fits in `width`."""
    natural = stringWidth(text, font, size)
    return size if natural <= width else size * width / natural


def render_receipt_pdf(r: Receipt, customer: CustomerInfo) -> bytes:
    buf = io.BytesIO()
    c = Canvas(buf, pagesize=A4)
    c.setTitle(f"Payment Receipt {r.receipt_number or ''}".strip())
    c.setAuthor(COMPANY_NAME)

    card_l, card_r, card_top = 74.4, 521.5, 58.0
    x, text_r = 150.0, 515.5

    # Company logo, centred in the empty band at the top of the card (above the demonstration label).
    logo = _logo()
    if logo:
        iw, ih = logo.getSize()
        w = 250.0
        h = w * ih / iw
        c.drawImage(logo, (PAGE_W - w) / 2, PAGE_H - 179.0 - h / 2, w, h, mask="auto")

    # Letter-spaced title, spread over the same width as on the original.
    title, size = "PAYMENT RECEIPT", 15.5
    spacing = (249.0 - stringWidth(title, "Helvetica", size)) / (len(title) - 1)
    _spaced(c, 174.7, 369.5, title, "Helvetica", size, spacing, HexColor("#1a1a1a"))

    c.setStrokeColor(_GREY_LINE)
    c.setLineWidth(1.7)
    c.line(92.5, PAGE_H - 391.4, 503.4, PAGE_H - 391.4)

    _spaced(c, x, 427.0, f"Receipt No: {r.receipt_number or '—'}", "Helvetica-Bold", 15.5, 1.8, _GREY_TEXT)

    _person_icon(c, 122.8, PAGE_H - 440.0, 9.7)
    name_size = _fit(customer.customer_name, "Helvetica-Bold", 22.5, text_r - 160.5)
    c.setFillColor(black)
    c.setFont("Helvetica-Bold", name_size)
    c.drawString(160.5, PAGE_H - 452.0, customer.customer_name)

    unit_line = ", ".join(v for v in (customer.unit_name, customer.project_name) if v)
    c.setFillColor(_FOOTER_GREY)
    c.setFont("Helvetica", _fit(unit_line, "Helvetica", 12.5, text_r - x))
    c.drawString(x, PAGE_H - 468.5, unit_line)

    c.setFillColor(black)
    c.setFont("Helvetica-Bold", 13.2)
    c.drawString(x, PAGE_H - 501.7, _date(r.receipt_date, "%d %b %Y"))

    label = "Receipt Amount : "
    c.setFillColor(HexColor("#333333"))
    c.setFont("Times-Bold", 15.2)
    c.drawString(x, PAGE_H - 527.8, label)
    c.setFillColor(black)
    c.setFont("Helvetica-Bold", 17.5)
    c.drawString(x + stringWidth(label, "Times-Bold", 15.2) + 2, PAGE_H - 527.8, _receipt_amount(r.amount))

    # Grey detail lines (Helvetica 16.5, wrapped inside the card).
    size, leading = 16.4, 14.9
    c.setFillColor(_GREY_TEXT)

    mode_label = "Payment Mode : "
    c.setFont("Helvetica", size)
    c.drawString(x, PAGE_H - 555.3, mode_label)
    c.setFont("Helvetica-Bold", size)
    c.drawString(x + stringWidth(mode_label, "Helvetica", size), PAGE_H - 555.3, r.payment_mode or "—")

    def lines(baseline: float, text: str) -> float:
        c.setFont("Helvetica", size)
        last = baseline
        for i, part in enumerate(simpleSplit(text, "Helvetica", size, text_r - x)):
            last = baseline + i * leading
            c.drawString(x, PAGE_H - last, part)
        return last

    # Only lines the record supports: no substitutes for missing values.
    details = []
    if r.transfer_date:
        details.append(f"Transfer Date : {_date(r.transfer_date, '%d %b %Y')}")
    if r.utr_number:
        details.append(f"UTR No : {r.utr_number}")
    elif r.bank_name:
        details.append(f"Bank : {r.bank_name}")
    if r.tds_amount:
        details.append(f"TDS Amount : {_receipt_amount(r.tds_amount)}")
    last, baseline = 555.3, 583.8
    for text in details:
        last = lines(baseline, text)
        baseline = last + 28.5
    if r.narration:
        last = lines(last + 21.3 if details else baseline, f"Narration : {r.narration}")

    rule = last + 8.5
    c.setStrokeColor(_GREY_LINE)
    c.setLineWidth(1.7)
    c.line(92.5, PAGE_H - rule, 503.4, PAGE_H - rule)

    c.setFillColor(_FOOTER_GREY)
    c.setFont("Helvetica", 15.2)
    baseline = rule + 32
    for i, part in enumerate(simpleSplit(
        "This receipt is only for reference. Contact the office for original receipt.", "Helvetica", 15.2, 372
    )):
        last = baseline + i * leading
        c.drawString(113.2, PAGE_H - last, part)

    # Card outline (the logo sits in the band above the title).
    card_bottom = last + 50
    c.setStrokeColor(_CARD_LINE)
    c.setLineWidth(1)
    c.roundRect(card_l, PAGE_H - card_bottom, card_r - card_l, card_bottom - card_top, 29, stroke=1, fill=0)

    # Generated from the receipt record (no official file is stored), so it is labelled as such.
    c.setFillColor(HexColor("#c0392b"))
    c.setFont("Helvetica-Bold", 11)
    c.drawCentredString(PAGE_W / 2, PAGE_H - 318, "DEMONSTRATION COPY")
    c.setFont("Helvetica", 7.5)
    c.drawCentredString(PAGE_W / 2, PAGE_H - 331, "Generated from your account records. Not an official tax receipt.")
    c.drawCentredString(PAGE_W / 2, PAGE_H - card_bottom - 18,
                        "DEMONSTRATION COPY - contact the CRM office for the official receipt.")
    c.setFillColor(black)

    c.showPage()
    c.save()
    return buf.getvalue()
