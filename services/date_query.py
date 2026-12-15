"""Dates the customer mentions in a question: "5 January 2023", "05-01-2023", "05/01/2023", "2023-01-05",
"5 Jan 2023", "January 5, 2023", "January 2023", "2023", in English, Marathi ("५ जानेवारी २०२३"), Hindi
("जनवरी 2023") and Romanized Marathi/Hindi ("5 January 2023 che", "janevari 2023").

Numeric dates are read the Indian way, day first (05/01/2023 = 5 January 2023). Only when the first number cannot
be a month day pair that way (e.g. 01/25/2023) is it read month first.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Optional

from services.formatting import MONTHS

_DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# month number -> spellings (lower case). Ambiguous short words ("may", "मे", "march") need a day or year next to them.
_MONTH_WORDS: dict[int, tuple[str, ...]] = {
    1: ("january", "jan", "janevari", "januari", "janvari", "जानेवारी", "जानेवारि", "जानेवरी", "जनवरी"),
    2: ("february", "feb", "febuary", "februari", "phebruvari", "febravari", "फेब्रुवारी", "फेब्रुवरी", "फेब्रुवारि",
        "फ़रवरी", "फरवरी"),
    3: ("march", "mar", "मार्च"),
    4: ("april", "apr", "epril", "एप्रिल", "अप्रैल", "अप्रिल"),
    5: ("may", "me", "मे", "मई"),
    6: ("june", "jun", "जून"),
    7: ("july", "jul", "julai", "julay", "जुलै", "जुलाई"),
    8: ("august", "aug", "ogast", "agast", "ऑगस्ट", "ओगस्ट", "अगस्त", "ऑगस्त"),
    9: ("september", "sep", "sept", "saptembar", "सप्टेंबर", "सप्टेम्बर", "सितंबर", "सितम्बर"),
    10: ("october", "oct", "oktobar", "ऑक्टोबर", "ओक्टोबर", "अक्टोबर", "अक्टूबर", "ऑक्टोबर"),
    11: ("november", "nov", "novembar", "नोव्हेंबर", "नोवेंबर", "नोव्हेम्बर", "नवंबर", "नवम्बर"),
    12: ("december", "dec", "disembar", "डिसेंबर", "डिसेम्बर", "दिसंबर", "दिसम्बर"),
}
_STANDALONE_UNSAFE = {"may", "me", "मे", "mar", "march", "jun", "sep", "dec"}  # need a day or a year beside them
_WORD_TO_MONTH = {w: m for m, words in _MONTH_WORDS.items() for w in words}
_MONTH_ALT = "|".join(sorted((re.escape(w) for w in _WORD_TO_MONTH), key=len, reverse=True))
_B = r"(?<![A-Za-zऀ-ॿ])"  # word start (works for Devanagari, where \b does not)
_E = r"(?![A-Za-zऀ-ॿ])"   # word end; a Marathi/Hindi suffix ("जानेवारीचे") is handled by _SUFFIX
_SUFFIX = r"(?:च[ाीें]|च्या|ला|त|मध्ये|मधील|में|का|की|के)?"
_ORD = r"(?:st|nd|rd|th|ला|ली|वा|वी|वे|री|रा|था|थी)?"
_MON = rf"{_B}(?P<mon>{_MONTH_ALT}){_SUFFIX}{_E}\.?"
_YR = r"(?P<year>(?:19|20)\d{2})"

_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ymd", re.compile(r"(?<!\d)(?P<year>(?:19|20)\d{2})[-/.](?P<month>\d{1,2})[-/.](?P<day>\d{1,2})(?!\d)")),
    ("dmy", re.compile(r"(?<!\d)(?P<day>\d{1,2})[-/.](?P<month>\d{1,2})[-/.](?P<year>\d{4}|\d{2})(?!\d)")),
    ("d_mon_y", re.compile(rf"(?<!\d)(?P<day>\d{{1,2}}){_ORD}\s*(?:of\s+|तारीख\s+|तारखेला\s+)?{_MON}[\s,]*{_YR}?(?!\d)", re.I)),
    ("mon_d_y", re.compile(rf"{_MON}\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?,?\s+{_YR}(?!\d)", re.I)),
    ("mon_y", re.compile(rf"{_MON}[\s,]*{_YR}(?!\d)", re.I)),
    ("y_mon", re.compile(rf"(?<!\d){_YR}\s+{_MON}", re.I)),
    ("mon", re.compile(_MON, re.I)),
    ("y", re.compile(rf"(?<![\d/.-]){_YR}(?![\d/.-])")),
]


@dataclass(frozen=True)
class DateQuery:
    """A day, a month or a year the customer asked about. Missing parts are None."""
    day: Optional[int]
    month: Optional[int]
    year: Optional[int]
    span: tuple[int, int] = (0, 0)  # where it was found in the (digit-normalised) text

    @property
    def kind(self) -> str:
        if self.day and self.month:
            return "day"
        return "month" if self.month else "year"

    def matches(self, d: Optional[date]) -> bool:
        if d is None:
            return False
        return ((self.year is None or d.year == self.year) and (self.month is None or d.month == self.month)
                and (self.day is None or d.day == self.day))

    def describe(self, lang: str = "en") -> str:
        months = MONTHS.get(lang, MONTHS["en"])
        parts = []
        if self.day:
            parts.append(str(self.day))
        if self.month:
            parts.append(months[self.month - 1] if self.day else _full_month(self.month, lang))
        if self.year:
            parts.append(str(self.year))
        return " ".join(parts)


def _full_month(m: int, lang: str) -> str:
    if lang == "en":
        return ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
                "November", "December"][m - 1]
    return MONTHS.get(lang, MONTHS["en"])[m - 1]


def _valid(day: Optional[int], month: Optional[int], year: Optional[int]) -> bool:
    try:
        date(year or 2000, month or 1, day or 1)  # 2000 is a leap year, so 29 Feb without a year is allowed
        return True
    except ValueError:
        return False


def parse_date_query(text: str) -> Optional[DateQuery]:
    """The most specific date in the text, or None. A full date wins over a month, a month over a year."""
    if not text:
        return None
    t = text.translate(_DEVA_DIGITS)
    for kind, pattern in _PATTERNS:
        for m in pattern.finditer(t):
            g = m.groupdict()
            mon_word = (g.get("mon") or "").lower()
            month = _WORD_TO_MONTH.get(mon_word) if mon_word else (int(g["month"]) if g.get("month") else None)
            day = int(g["day"]) if g.get("day") else None
            year = int(g["year"]) if g.get("year") else None
            if year is not None and year < 100:
                year += 2000
            if kind == "dmy" and month and month > 12 and day and day <= 12:
                day, month = month, day  # 01/25/2023: month first
            if kind == "mon" and mon_word in _STANDALONE_UNSAFE:
                continue  # "give me ...", "may I": not a month without a day or year beside it
            if kind == "d_mon_y" and mon_word in ("me", "मे") and year is None:
                continue
            if month is not None and not 1 <= month <= 12:
                continue
            if not _valid(day, month, year):
                continue
            return DateQuery(day, month, year, m.span())
    return None
