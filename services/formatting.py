"""Indian currency and multilingual date formatting. Values are never altered, only formatted."""
from __future__ import annotations

from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal

MONTHS = {
    "en": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
    "mr": ["जानेवारी", "फेब्रुवारी", "मार्च", "एप्रिल", "मे", "जून", "जुलै", "ऑगस्ट", "सप्टेंबर", "ऑक्टोबर", "नोव्हेंबर", "डिसेंबर"],
    "hi": ["जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर"],
}

_DATE_FORMATS = (
    "%Y-%m-%d",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M:%S.%f",
    "%Y-%m-%dT%H:%M:%SZ",
    "%Y-%m-%dT%H:%M:%S.%fZ",
    "%d-%m-%Y",
    "%d/%m/%Y",
    "%d.%m.%Y",
    "%d %b %Y",
    "%d %B %Y",
    "%d-%b-%Y",
    "%d-%b-%y",
)


def _group_indian(integer_digits: str) -> str:
    if len(integer_digits) <= 3:
        return integer_digits
    head, tail = integer_digits[:-3], integer_digits[-3:]
    parts = []
    while len(head) > 2:
        parts.insert(0, head[-2:])
        head = head[:-2]
    if head:
        parts.insert(0, head)
    return ",".join(parts) + "," + tail


def format_inr(value: Decimal | int | float | None) -> str:
    """Format an amount in Indian grouping, e.g. 32264051 -> ₹3,22,64,051; paise shown only if non-zero."""
    if value is None:
        return "—"
    amount = Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    sign = "-" if amount < 0 else ""
    amount = abs(amount)
    integer_part, _, fraction = f"{amount:.2f}".partition(".")
    text = _group_indian(integer_part)
    if fraction != "00":
        text += "." + fraction
    return f"{sign}₹{text}"


def parse_date(value: str | None) -> date | None:
    if not value or not str(value).strip():
        return None
    raw = str(value).strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(raw, fmt).date()
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00")).date()
    except ValueError:
        return None


def format_date(value: str | None, lang: str = "en") -> str | None:
    """Format a record date for display. Unparseable values are returned unchanged, blanks as None."""
    if value is None or not str(value).strip():
        return None
    parsed = parse_date(value)
    if parsed is None:
        return str(value).strip()
    months = MONTHS.get(lang, MONTHS["en"])
    return f"{parsed.day} {months[parsed.month - 1]} {parsed.year}"


def format_percentage(value: Decimal | None) -> str | None:
    if value is None:
        return None
    text = f"{Decimal(str(value)).normalize():f}"
    return f"{text}%"
