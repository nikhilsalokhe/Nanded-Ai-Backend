"""Focused, deterministic query answering.

Turns a specific question ("What is my stamp duty?", "3rd installment amount", "How much did I
pay by cheque in July?", "largest receipt", "total GST") into a filtered lookup or a calculation
over the record, and returns only what was asked. Returns None when the question is a general,
section-level request so the section answers in ``responses.py`` handle it.
"""
from __future__ import annotations

import re
from datetime import date
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Callable, Optional

from services import calculations as calc
from services.customer_service import get_customer_details, load_record
from services.formatting import MONTHS, format_date, format_inr, format_percentage, ordinal, parse_date
from services.models import BreakupItem, Receipt, ScheduleEntry

Answer = tuple[str, list[dict[str, Any]]]
_DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def _t(lang: str, en: str, mr: str, hi: str) -> str:
    return {"en": en, "mr": mr, "hi": hi}.get(lang, en)


def _rx(*parts: str) -> re.Pattern[str]:
    return re.compile("|".join(parts), re.IGNORECASE)


def _facts(title: str, rows: list[dict[str, Any]], note: str | None = None,
           ref: dict[str, Any] | None = None) -> dict[str, Any]:
    """A facts card. `ref` names the record(s) shown, so a follow-up ("download it") can refer back to them."""
    data: dict[str, Any] = {"title": title, "rows": rows, "note": note}
    if ref:
        data["ref"] = ref
    return {"type": "facts", "data": data}


def _receipt_ref(receipts: list[Receipt]) -> dict[str, Any]:
    return {"entity_type": "receipt_list", "items": [r.receipt_number for r in receipts if r.receipt_number]}


def _row(label: str, value: str, emphasis: bool = False, op: str | None = None) -> dict[str, Any]:
    return {"label": label, "value": value, "emphasis": emphasis, "op": op}


# --- vocabulary --------------------------------------------------------------------

AMOUNT_WORDS = _rx(
    r"\bhow much\b", r"\bamount\b", r"\bcost\b", r"\bvalue\b", r"\bprice\b", r"\bcharges?\b", r"\bfees?\b",
    r"\bkiti\b", r"\bkitn[aie]\b", r"\brakkam\b", r"\brashi\b", "₹", "रक्कम", "राशि", "किती", "कितना", "कितनी",
    "कितने", "रुपये", "मूल्य", "शुल्क",
)
DATE_WORDS = _rx(r"\bwhen\b", r"\bdate\b", r"\bkadhi\b", r"\bkab\b", r"\btarikh\b", "कधी", "कब", "तारीख", "तिथि", "दिनांक")
COUNT_WORDS = _rx(r"\bhow many\b", r"\bnumber of\b", r"\bcount\b", r"\bkiti\b(?!.*\b(rakkam|amount|paise)\b)", r"\bkitn[ie]\b", "किती पावत्या", "कितनी")
SUM_WORDS = _rx(
    r"\bhow much\b", r"\btotal\b", r"\bsum\b", r"\boverall\b", r"\bkiti (paise|rakkam)\b", r"\bkitna\b",
    r"\bekun\b", r"\bkul\b", "एकूण", "कुल", "किती रक्कम", "कितना", "कितने रुपये", "बेरीज", "योग",
)
AVERAGE_WORDS = _rx(r"\baverage\b", r"\bavg\b", r"\bsarasari\b", r"\bausat\b", "सरासरी", "औसत")
PERCENT_WORDS = _rx(r"\bpercent(age)?\b", "%", r"\btakke\b", r"\bpratishat\b", "टक्के", "प्रतिशत")
RECEIPT_WORDS = _rx(
    r"\breceipts?\b", r"\bpa+va?ti\b", r"\bpavatya\b", r"\bras(ee|i)d\b", "पावती", "पावत्या", "रसीद", "रसीदें", "रसीदों",
)
PAID_WORDS = _rx(
    r"\bpaid\b", r"\bpay\b", r"\bpayments? (made|done)\b", r"\breceived\b", r"\bbharl", r"\bbhara\b",
    r"\bchukaya\b", r"\bjama\b", r"\bdiya\b", r"\bpayments\b(?!\s+schedule)", r"\badjusted\b", "भरले", "भरली", "भरलेल", "भुगतान", "जमा", "चुकाया", "दिया",
)
INSTALLMENT_WORDS = _rx(
    r"\binstall?ments?\b", r"\binstalments?\b", r"\bmilestones?\b", r"\bhapt[ae]\b", r"\bkish?t\b",
    r"\bstage\b", "हप्ता", "हप्ते", "हप्त्या", "किस्त", "टप्पा", "चरण",
)
GENERAL_WORDS = _rx(r"\ball\b", r"\bdetails\b", r"\bbreak-?\s?up\b", r"\bshow (me )?(my )?(the )?(full|complete|entire)\b", r"\blist\b", "सर्व", "सभी", "पूर्ण", "पूरा")

ORDINALS: list[tuple[int, re.Pattern[str]]] = [
    (1, _rx(r"\bfirst\b", r"\b1st\b", r"\bpahil[aie]\b", r"\bpehl[aie]\b", "पहिला", "पहिल्या", "पहिली", "पहला", "पहली")),
    (2, _rx(r"\bsecond\b", r"\b2nd\b", r"\bdusr[aie]\b", r"\bdoosr[aie]\b", "दुसरा", "दुसऱ्या", "दुसरी", "दूसरा", "दूसरी")),
    (3, _rx(r"\bthird\b", r"\b3rd\b", r"\btisr[aie]\b", r"\bteesr[aie]\b", "तिसरा", "तिसऱ्या", "तिसरी", "तीसरा", "तीसरी")),
    (4, _rx(r"\bfourth\b", r"\b4th\b", r"\bchauth[aie]\b", "चौथा", "चौथ्या", "चौथी")),
    (5, _rx(r"\bfifth\b", r"\b5th\b", r"\bpachv[aie]\b", r"\bpanchv[aie]n?\b", "पाचवा", "पाचव्या", "पाचवी", "पांचवा", "पांचवीं", "पाँचवीं", "पांचवी")),
    (6, _rx(r"\bsixth\b", r"\b6th\b", r"\bsahav[aie]\b", r"\bchhath[aie]\b", "सहावा", "सहाव्या", "सहावी", "छठा", "छठी")),
    (-1, _rx(r"\blast\b", r"\bfinal\b", r"\bshevatch[aie]\b", r"\baa?khri\b", "शेवटचा", "शेवटच्या", "आखिरी", "अंतिम")),
]
_INSTALLMENT_NUMBER = re.compile(r"(?:install?ment|instalment|milestone|hapta|kist)\s*(?:no\.?|number|#)?\s*(\d{1,2})\b", re.I)

MILESTONES: list[tuple[re.Pattern[str], re.Pattern[str]]] = [
    # (pattern in the question, pattern in the record's milestone text)
    (_rx(r"\bon booking\b", r"\bat booking\b", r"\bbooking (installment|instalment|stage|milestone)\b", r"\bapplication\b", "बुकिंगच्या वेळी", "बुकिंग के समय"), _rx(r"booking|application")),
    (_rx(r"\bbefore (the )?(execution|agreement)\b", "करारापूर्वी", "करार करण्यापूर्वी", "एग्रीमेंट से पहले"), _rx(r"before execution")),
    (_rx(r"\bafter (the )?(execution|agreement)\b", "करारानंतर", "एग्रीमेंट के बाद"), _rx(r"after execution")),
    (_rx(r"\bpicket\b", r"\bfenc(e|ing)\b", r"\bgate\b", "कुंपण", "गेट", "बाड़"), _rx(r"picket|fence|gate")),
    (_rx(r"\bwater\b", r"\bdrainage\b", "पाणी", "ड्रेनेज", "पानी"), _rx(r"water|drainage")),
    (_rx(r"\bpossession\b", r"\bhand(ing)? ?over\b", r"\btaba\b", r"\bkabza\b", "ताबा", "कब्जा", "पझेशन", "पज़ेशन", "हैंडओवर"), _rx(r"possession")),
]

# Breakup items: question aliases → predicate on the record's particular text.
@dataclass(frozen=True)
class ItemAlias:
    key: str
    question: re.Pattern[str]
    record: re.Pattern[str]


ITEMS: list[ItemAlias] = [
    ItemAlias("agreement", _rx(r"\bagreement (value|amount|cost|price)\b", r"\bbasic (cost|price)\b", "करार मूल्य", "कराराची रक्कम", "एग्रीमेंट वैल्यू", "एग्रीमेंट मूल्य"), _rx(r"^agreement value$")),
    ItemAlias("stamp", _rx(r"\bstamp[\s-]?duty\b", r"\bstamp\b", "मुद्रांक", "स्टॅम्प", "स्टाम्प"), _rx(r"stamp")),
    ItemAlias("registration", _rx(r"\bregistration (charges?|fees?)\b", r"(?<!society )\bregistration\b(?! of (the )?society)", "नोंदणी शुल्क", "रजिस्ट्रेशन शुल्क", "रजिस्ट्रेशन चार्ज", "रजिस्ट्री"), _rx(r"^registration charges")),
    ItemAlias("club", _rx(r"\bclub\b", "क्लब"), _rx(r"club")),
    ItemAlias("infra", _rx(r"\binfra(structure)?\b", "इन्फ्रा", "पायाभूत"), _rx(r"infrastructure")),
    ItemAlias("otm", _rx(r"\bone[\s-]?time maintenance\b", r"\botm\b", r"\bmaintenance (charges?|amount|cost|fees?|deposit)\b", "एकवेळ मेंटेनन्स", "वन टाइम मेंटेनेंस", "मेंटेनन्स शुल्क", "मेंटेनेंस शुल्क"), _rx(r"one time maintenance")),
    ItemAlias("bss", _rx(r"\bbusiness support\b", r"\bbss\b", "बिझनेस सपोर्ट", "बिजनेस सपोर्ट"), _rx(r"business support")),
    ItemAlias("society_formation", _rx(r"\bsociety (formation|registration)\b", r"\bformation\b", "सोसायटी स्थापना", "सोसायटी नोंदणी", "सोसाइटी गठन"), _rx(r"formation")),
    ItemAlias("society_share", _rx(r"\bshare money\b", r"\bentrance fee\b", r"\bsociety share\b", "शेअर", "प्रवेश शुल्क", "शेयर"), _rx(r"share money")),
]
_SOCIETY_ALL = _rx(r"\bsociety (charges?|fees?|amount)\b", "सोसायटी शुल्क", "सोसाइटी शुल्क")
_GST = _rx(r"\bgst\b", r"\btax(es)?\b", "जीएसटी")
_TOTAL_GST = _rx(r"\b(total|all|overall|sum of|combined)( the)? (gst|tax)", r"\b(gst|tax) (total|overall|in total)\b", r"\bhow much (gst|tax)\b", "एकूण जीएसटी", "कुल जीएसटी", "एकूण कर", "कुल कर",
                 r"\bgst (kiti|kitna|kitni)\b", r"\b(kiti|kitna|kitni) gst\b", "जीएसटी किती", "किती जीएसटी",
                 "जीएसटी कितना", "कितना जीएसटी", "जीएसटी कितनी")
_EXCL_GST = _rx(r"\b(without|excluding|excl\.?|before|minus) (gst|tax)\b", "जीएसटी शिवाय", "जीएसटी वगळून", "जीएसटी के बिना", "जीएसटी छोड़कर")
_NO_GST_LIST = _rx(
    r"\bwhich\b.*\b(no|without|not|zero)\b.*\b(gst|tax)\b", r"\b(no|zero) (gst|tax)\b", r"\b(gst|tax)[- ]?(free|exempt)\b",
    r"\bnot (charged|levied)\b.*\bgst\b", "जीएसटी नाही", "जीएसटी नहीं", "जीएसटी लागत नाही", "जीएसटी नहीं लगता",
)
_OTHER_CHARGES = _rx(r"\bother charges\b", r"\bextra charges\b", r"\badditional charges\b", "इतर शुल्क", "अन्य शुल्क")
_TOTAL_COST = _rx(r"\btotal (cost|price|booking amount|amount payable|payable|consideration|value)\b", r"\bgrand total\b", r"\boverall cost\b", r"\bproperty cost\b", "एकूण किंमत", "एकूण रक्कम", "कुल कीमत", "कुल राशि", "कुल लागत")

# Receipts
MODE_FILTERS: list[tuple[str, re.Pattern[str], Callable[[Receipt], bool]]] = [
    ("cheque", _rx(r"\bche(que|ck)s?\b", "चेक", "धनादेश"), lambda r: (r.payment_mode or "").lower() == "cheque"),
    ("online", _rx(r"\bneft\b", r"\brtgs\b", r"\bimps\b", r"\bupi\b", r"\bonline\b", r"\bbank transfer\b", "ऑनलाइन", "एनईएफटी"), lambda r: (r.payment_mode or "").lower() in {"neft", "rtgs", "imps", "upi", "online"}),
    ("tds", _rx(r"\btds\b", r"\bjv\b", r"\badjust(ment|ed)\b", "टीडीएस", "समायोजन"), lambda r: "tds" in f"{r.bank_name} {r.narration}".lower()),
]
BANK_FILTERS: list[tuple[re.Pattern[str], str]] = [
    (_rx(r"\bicici\b", "आयसीआयसीआय", "आईसीआईसीआई"), "icici"),
    (_rx(r"\be-?sbtr\b", r"\bgras\b"), "esbtr"),
]
SUPERLATIVES: list[tuple[str, re.Pattern[str]]] = [
    ("largest", _rx(r"\b(largest|biggest|highest|maximum|max|max\.)\b", r"\bsabse bad[aei]\b", "सर्वात मोठी", "सर्वात जास्त", "सबसे बड़ी", "सबसे ज़्यादा", "सबसे ज्यादा", "सबसे अधिक", "अधिकतम", "कमाल")),
    ("smallest", _rx(r"\b(smallest|lowest|minimum|min|least)\b", r"\bsabse chhot[aei]\b", "सर्वात लहान", "सर्वात कमी", "सबसे छोटी", "सबसे कम")),
    ("first", _rx(r"\b(first|oldest|earliest)\b", r"\bpahil[aie]\b", r"\bpehl[aie]\b", "पहिली", "पहिले", "पहिला", "पहली", "पहला",
                  "सर्वात जुनी", "सबसे पुरानी")),
    ("latest", _rx(r"\b(latest|last|recent|newest|most recent)\b", r"\bshevat(chi|achi)?\b", r"\baa?khi?ri\b", "शेवटची", "नवीनतम", "आखिरी", "सबसे नई", "ताज़ा", "ताजा")),
]
# "the latest three receipts", "last 3 receipts", "नवीनतम तीन पावत्या", "तीन सबसे नई रसीदें"
_COUNT_NUMBERS = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "don": 2, "teen": 3, "tin": 3, "char": 4, "chaar": 4, "pach": 5, "paanch": 5, "panch": 5,
    "दोन": 2, "दो": 2, "तीन": 3, "चार": 4, "पाच": 5, "पांच": 5, "पाँच": 5, "सहा": 6, "छह": 6, "दहा": 10, "दस": 10,
}
_COUNT_N = re.compile(
    r"(?<![\w\u0900-\u097F])(\d{1,2}|" + "|".join(sorted(_COUNT_NUMBERS, key=len, reverse=True)) + r")(?![\w\u0900-\u097F])",
    re.IGNORECASE,
)


def _top_count(q: str) -> Optional[int]:
    for m in _COUNT_N.finditer(q):
        word = m.group(1).lower()
        n = int(word) if word.isdigit() else _COUNT_NUMBERS.get(word)
        if n and 2 <= n <= 20:
            return n
    return None


_EN_MONTHS_FULL = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]


def _deva_word(word: str) -> str:
    return rf"(?<![\u0900-\u097F]){word}(?![\u0900-\u097F])"


def _month_pattern(i: int) -> re.Pattern[str]:
    full, abbr = _EN_MONTHS_FULL[i], MONTHS["en"][i].lower()
    if full == "may":  # avoid the English modal verb "may"
        en = r"\b(in|of|during) may\b|\bmay\s+20\d{2}\b"
    else:
        en = rf"\b({full}|{abbr}|sept)\b" if abbr == "sep" else rf"\b({full}|{abbr})\b"
    return _rx(en, _deva_word(MONTHS["mr"][i]), _deva_word(MONTHS["hi"][i]))


MONTH_PATTERNS: list[tuple[int, re.Pattern[str]]] = [(i + 1, _month_pattern(i)) for i in range(12)]


def _month_from_token(token: str) -> int | None:
    t = token.lower()
    if t.isdigit():
        return int(t)
    for i in range(12):
        if t in (_EN_MONTHS_FULL[i], MONTHS["en"][i].lower(), MONTHS["mr"][i], MONTHS["hi"][i]) or (t == "sept" and i == 8):
            return i + 1
    return None


_YEAR = re.compile(r"\b(20\d{2})\b")
_DAY_MONTH = re.compile(r"(?<!\d)(\d{1,2})(?:st|nd|rd|th)?[\s/.-]+([a-zA-Z\u0900-\u097F]+|\d{1,2})(?:[\s/.-]+(20\d{2}))?(?![\d])")


# --- helpers ------------------------------------------------------------------------

def _norm(text: str) -> str:
    return text.translate(_DEVA_DIGITS).strip()


def _gst_companion(item: BreakupItem, items: list[BreakupItem]) -> BreakupItem | None:
    target = f"gst on {item.particular}".lower()
    return next((i for i in items if i.particular.lower() == target), None)


_GST_BEFORE = re.compile(r"(gst|tax|जीएसटी)\s*(on|of|for|in)?\s*(the\s+|my\s+)?$", re.I)
_GST_AFTER = re.compile(r"^\s*(gst|tax|जीएसटी|(ka|ki|chi|cha|वरील|पर|का|की|ची|चा)\s+(gst|जीएसटी))", re.I)


def _asks_gst_for(alias: ItemAlias, q: str) -> bool:
    for m in alias.question.finditer(q):
        if _GST_BEFORE.search(q[max(0, m.start() - 20):m.start()]) or _GST_AFTER.search(q[m.end():m.end() + 15]):
            return True
    return False


def _matched_items(q: str) -> list[ItemAlias]:
    found = [a for a in ITEMS if a.question.search(q)]
    if _SOCIETY_ALL.search(q):
        found += [a for a in ITEMS if a.key.startswith("society") and a not in found]
    return found


def _record_items(alias: ItemAlias) -> list[BreakupItem]:
    return [i for i in load_record().booking_amount_breakup if alias.record.search(i.particular) and not calc.is_gst_item(i.particular)]


def _schedule_label(e: ScheduleEntry) -> str:
    return e.milestone or e.description or "—"


def _entry_rows(e: ScheduleEntry, lang: str) -> list[dict[str, Any]]:
    rows = []
    if e.percentage is not None:
        rows.append(_row(_t(lang, "Installment percentage", "हप्त्याची टक्केवारी", "किस्त प्रतिशत"), format_percentage(e.percentage)))
    rows.append(_row(_t(lang, "Amount", "रक्कम", "राशि"), format_inr(e.amount)))
    rows.append(_row("GST", format_inr(e.gst), op="+"))
    rows.append(_row(_t(lang, "Amount incl. GST", "GST सह रक्कम", "GST सहित राशि"), format_inr(calc.schedule_line_total(e)), emphasis=True, op="="))
    na = _t(lang, "Not available", "उपलब्ध नाही", "उपलब्ध नहीं")
    rows.append(_row(_t(lang, "Schedule date", "शेड्यूल तारीख", "शेड्यूल तिथि"), format_date(e.schedule_date, lang) or na))
    rows.append(_row(_t(lang, "Due date", "देय तारीख", "देय तिथि"), format_date(e.due_date, lang) or na))
    return rows


def _entry_answer(e: ScheduleEntry, position: int | None, lang: str) -> Answer:
    label = _schedule_label(e)
    total = format_inr(calc.schedule_line_total(e))
    pct = f" ({format_percentage(e.percentage)})" if e.percentage is not None else ""
    pos = f" #{position}" if position else ""
    text = _t(
        lang,
        f"Installment{pos} — {label}{pct}: {format_inr(e.amount)} + GST {format_inr(e.gst)} = {total}.",
        (f"{ordinal(position, 'mr')} हप्ता" if position else "हप्ता")
        + f" — {label}{pct}: {format_inr(e.amount)} + जीएसटी {format_inr(e.gst)} = {total}.",
        (f"{ordinal(position, 'hi')} किस्त" if position else "किस्त")
        + f" — {label}{pct}: {format_inr(e.amount)} + जीएसटी {format_inr(e.gst)} = {total}।",
    ) if e.is_installment else _t(
        lang,
        f"{label}: {format_inr(e.amount)} + GST {format_inr(e.gst)} = {total}.",
        f"{label}: {format_inr(e.amount)} + GST {format_inr(e.gst)} = {total}.",
        f"{label}: {format_inr(e.amount)} + GST {format_inr(e.gst)} = {total}।",
    )
    if not e.due_date:
        text += " " + _t(lang, "A confirmed due date is not available in the record.",
                         "निश्चित देय तारीख रेकॉर्डमध्ये उपलब्ध नाही.", "पुष्टि की गई देय तिथि रिकॉर्ड में उपलब्ध नहीं है।")
    ref = {"entity_type": "installment", "entity_id": position} if e.is_installment and position else None
    return text, [_facts(label, _entry_rows(e, lang), ref=ref)]


# --- property ------------------------------------------------------------------------

_UNIT_Q = _rx(r"\bunit( number| no\.?)?\b", r"\bflat (number|no\.?)\b", r"\bplot (number|no\.?)\b", "युनिट", "यूनिट", "फ्लॅट नंबर", "फ्लैट नंबर", "प्लॉट नंबर")
_BUILDING_Q = _rx(r"\bbuilding\b", "इमारत", "बिल्डिंग")
_BOOKING_DATE_Q = _rx(r"\bbooking date\b", r"\bwhen (did|was) (i|it|my \w+) (book|booked)\b", r"\bbooked on\b", r"\bdate of booking\b", "बुकिंग तारीख", "बुकिंग कधी", "बुकिंगची तारीख", "बुकिंग की तारीख", "बुकिंग तिथि", "बुकिंग कब")
_PROJECT_Q = _rx(r"\bproject\b", "प्रकल्प", "प्रोजेक्ट", "परियोजना")


def _property_field(q: str, lang: str) -> Answer | None:
    c = get_customer_details(lang)
    asked = [k for k, p in (("unit", _UNIT_Q), ("building", _BUILDING_Q), ("booking_date", _BOOKING_DATE_Q)) if p.search(q)]
    if len(asked) != 1 or _PROJECT_Q.search(q) or GENERAL_WORDS.search(q):
        return None
    key = asked[0]
    if key == "unit":
        text = _t(lang, f"Your unit is {c['unit_name']}.", f"तुमचा फ्लॅट (युनिट) क्रमांक {c['unit_name']} आहे.", f"आपका यूनिट {c['unit_name']} है।")
        rows = [_row(_t(lang, "Unit", "फ्लॅट क्रमांक", "यूनिट"), c["unit_name"] or "—", emphasis=True)]
    elif key == "building":
        text = _t(lang, f"Your building is {c['building_name']}.", f"तुमची इमारत {c['building_name']} आहे.", f"आपकी बिल्डिंग {c['building_name']} है।")
        rows = [_row(_t(lang, "Building", "इमारत", "बिल्डिंग"), c["building_name"] or "—", emphasis=True)]
    else:
        d = c["booking_date"]
        if not d:
            return None
        text = _t(lang, f"Your booking date is {d}.", f"तुमची बुकिंग तारीख {d} आहे.", f"आपकी बुकिंग की तारीख {d} है।")
        rows = [_row(_t(lang, "Booking date", "बुकिंग तारीख", "बुकिंग तिथि"), d, emphasis=True)]
    return text, [_facts(_t(lang, "Property", "प्रॉपर्टी", "प्रॉपर्टी"), rows)]


# --- breakup ------------------------------------------------------------------------

def _breakup_aggregate(q: str, lang: str) -> Answer | None:
    t = calc.breakup_totals()
    note = _t(lang, "Calculated from the listed booking-breakup components.",
              "बुकिंग तपशीलातील घटकांवरून गणना केली आहे.", "बुकिंग ब्रेकअप के सूचीबद्ध घटकों से गणना की गई है।")
    items = load_record().booking_amount_breakup
    if (_TOTAL_GST.search(q) or (_GST.search(q) and SUM_WORDS.search(q))) and not _EXCL_GST.search(q) and not _matched_items(q):
        gst_items = [i for i in items if calc.is_gst_item(i.particular)]
        rows = [_row(i.particular, format_inr(i.amount), op="+" if n else None) for n, i in enumerate(gst_items)]
        rows.append(_row(_t(lang, "Total GST", "एकूण GST", "कुल GST"), format_inr(t["gst"]), emphasis=True, op="="))
        text = _t(lang, f"Your total GST across the booking breakup is {format_inr(t['gst'])} ({len(gst_items)} GST components).",
                  f"बुकिंग तपशीलातील एकूण GST {format_inr(t['gst'])} आहे ({len(gst_items)} GST घटक).",
                  f"बुकिंग ब्रेकअप में कुल GST {format_inr(t['gst'])} है ({len(gst_items)} GST घटक)।")
        return text, [_facts(_t(lang, "Total GST", "एकूण GST", "कुल GST"), rows, note)]
    if _NO_GST_LIST.search(q) and not _matched_items(q):
        no_gst = [i for i in items if not calc.is_gst_item(i.particular) and not _gst_companion(i, items)]
        with_gst = [i for i in items if not calc.is_gst_item(i.particular) and _gst_companion(i, items)]
        rows = [_row(i.particular, format_inr(i.amount)) for i in no_gst]
        names = ", ".join(i.particular for i in no_gst)
        text = _t(lang, f"{len(no_gst)} of your {len(no_gst) + len(with_gst)} charges have no GST listed: {names}.",
                  f"तुमच्या {len(no_gst) + len(with_gst)} पैकी {len(no_gst)} शुल्कांवर GST नमूद नाही: {names}.",
                  f"आपके {len(no_gst) + len(with_gst)} में से {len(no_gst)} शुल्कों पर GST सूचीबद्ध नहीं है: {names}।")
        return text, [_facts(_t(lang, "Charges with no GST listed", "GST नसलेली शुल्के", "बिना GST वाले शुल्क"), rows, note)]
    if _EXCL_GST.search(q):
        rows = [
            _row(_t(lang, "Sum of listed components", "घटकांची बेरीज", "घटकों का योग"), format_inr(t["total"])),
            _row(_t(lang, "Total GST", "एकूण GST", "कुल GST"), format_inr(t["gst"]), op="−"),
            _row(_t(lang, "Total excluding GST", "GST शिवाय एकूण", "GST के बिना कुल"), format_inr(t["excluding_gst"]), emphasis=True, op="="),
        ]
        text = _t(lang, f"Excluding GST, your listed booking components total {format_inr(t['excluding_gst'])}.",
                  f"GST वगळून बुकिंग घटकांची एकूण रक्कम {format_inr(t['excluding_gst'])} आहे.",
                  f"GST के बिना बुकिंग घटकों का कुल योग {format_inr(t['excluding_gst'])} है।")
        return text, [_facts(_t(lang, "Total excluding GST", "GST शिवाय एकूण", "GST के बिना कुल"), rows, note)]
    if _OTHER_CHARGES.search(q) and not INSTALLMENT_WORDS.search(q):
        others = [i for i in items if not re.search(r"agreement value", i.particular, re.I)]
        total = sum((i.amount for i in others), Decimal("0"))
        rows = [_row(i.particular, format_inr(i.amount)) for i in others]
        rows.append(_row(_t(lang, "Total other charges (incl. GST)", "इतर शुल्क एकूण (GST सह)", "अन्य शुल्क कुल (GST सहित)"), format_inr(total), emphasis=True, op="="))
        text = _t(lang, f"Your charges other than the agreement value and its GST total {format_inr(total)} across {len(others)} components.",
                  f"करार मूल्य आणि त्यावरील GST वगळता इतर शुल्कांची एकूण रक्कम {format_inr(total)} आहे ({len(others)} घटक).",
                  f"एग्रीमेंट वैल्यू और उसके GST के अलावा अन्य शुल्कों का कुल {format_inr(total)} है ({len(others)} घटक)।")
        return text, [_facts(_t(lang, "Other charges", "इतर शुल्क", "अन्य शुल्क"), rows, note)]
    if _TOTAL_COST.search(q) and not PAID_WORDS.search(q):
        rows = [_row(_t(lang, "Sum of listed components", "घटकांची बेरीज", "घटकों का योग"), format_inr(t["total"]), emphasis=True),
                _row(_t(lang, "of which GST", "पैकी GST", "जिसमें GST"), format_inr(t["gst"]))]
        text = _t(lang, f"The listed booking components total {format_inr(t['total'])}, including {format_inr(t['gst'])} GST.",
                  f"बुकिंग घटकांची एकूण रक्कम {format_inr(t['total'])} आहे, ज्यात {format_inr(t['gst'])} GST आहे.",
                  f"बुकिंग घटकों का कुल योग {format_inr(t['total'])} है, जिसमें {format_inr(t['gst'])} GST शामिल है।")
        return text, [_facts(_t(lang, "Total cost", "एकूण किंमत", "कुल लागत"), rows, note)]
    return None


def _breakup_items(q: str, lang: str) -> Answer | None:
    aliases = _matched_items(q)
    if not aliases:
        return None
    items = load_record().booking_amount_breakup
    including = bool(re.search(r"\b(with|incl|including|plus)\b|सह|सहित", q, re.I))
    rows: list[dict[str, Any]] = []
    parts: list[str] = []
    grand = Decimal("0")
    for alias in aliases:
        want_gst_only = not including and _asks_gst_for(alias, q)
        for item in _record_items(alias):
            gst = _gst_companion(item, items)
            if want_gst_only:
                if gst:
                    rows.append(_row(gst.particular, format_inr(gst.amount)))
                    parts.append(f"{gst.particular}: {format_inr(gst.amount)}")
                    grand += gst.amount
                else:
                    no_gst = _t(lang, "no GST listed", "GST नमूद नाही", "GST सूचीबद्ध नहीं")
                    rows.append(_row(f"GST — {item.particular}", no_gst))
                    parts.append(f"{item.particular}: {no_gst}")
                continue
            rows.append(_row(item.particular, format_inr(item.amount)))
            line_total = item.amount
            if gst:
                rows.append(_row(gst.particular, format_inr(gst.amount), op="+"))
                line_total += gst.amount
                parts.append(f"{item.particular} {format_inr(item.amount)} + GST {format_inr(gst.amount)} = {format_inr(line_total)}")
            else:
                parts.append(f"{item.particular}: {format_inr(item.amount)}")
            grand += line_total
    if not rows:
        return None

    multiple = len(parts) > 1
    if multiple and grand:
        rows.append(_row(_t(lang, "Total", "एकूण", "कुल"), format_inr(grand), emphasis=True, op="="))
    elif rows and not any(_asks_gst_for(a, q) for a in aliases):
        if len(rows) > 1:
            rows.append(_row(_t(lang, "Total incl. GST", "GST सह एकूण", "GST सहित कुल"), format_inr(grand), emphasis=True, op="="))
        else:
            rows[0]["emphasis"] = True

    # Date question about a charge: show its schedule row (dates) instead of only the amount.
    if DATE_WORDS.search(q) and len(aliases) == 1:
        entry = next((e for e in load_record().payment_schedules if not e.is_installment and e.description and aliases[0].record.search(e.description)), None)
        if entry:
            return _entry_answer(entry, None, lang)

    joined = "; ".join(parts)
    text = _t(lang, f"As per your booking breakup — {joined}.", f"तुमच्या बुकिंग तपशीलानुसार — {joined}.", f"आपके बुकिंग ब्रेकअप के अनुसार — {joined}।")
    if multiple and grand:
        text += _t(lang, f" Together: {format_inr(grand)}.", f" एकूण: {format_inr(grand)}.", f" कुल: {format_inr(grand)}।")
    title = _t(lang, "Booking breakup — selected items", "बुकिंग तपशील — निवडक घटक", "बुकिंग ब्रेकअप — चयनित घटक")
    return text, [_facts(title, rows)]


# --- schedule -----------------------------------------------------------------------

def _schedule(q: str, lang: str) -> Answer | None:
    entries = load_record().payment_schedules
    installments = [e for e in entries if e.is_installment]
    if not installments:
        return None
    has_inst_word = bool(INSTALLMENT_WORDS.search(q))

    # By position: "3rd installment", "installment 3", "last installment"
    position = None
    m = _INSTALLMENT_NUMBER.search(q)
    if m:
        position = int(m.group(1))
    elif has_inst_word:
        for n, pattern in ORDINALS:
            if pattern.search(q):
                position = n
                break
    if position is not None:
        idx = len(installments) if position == -1 else position
        if 1 <= idx <= len(installments):
            return _entry_answer(installments[idx - 1], idx, lang)
        text = _t(lang, f"Your record has only {len(installments)} agreement-value installments.",
                  f"तुमच्या रेकॉर्डमध्ये फक्त {len(installments)} करार-मूल्य हप्ते आहेत.",
                  f"आपके रिकॉर्ड में केवल {len(installments)} एग्रीमेंट-वैल्यू किस्तें हैं।")
        return text, []

    # By milestone: "how much at possession?", "when is the water connection installment?"
    if AMOUNT_WORDS.search(q) or DATE_WORDS.search(q) or has_inst_word or re.search(r"\b(due|payable)\b|देय", q, re.I):
        for q_pat, rec_pat in MILESTONES:
            if q_pat.search(q):
                for i, e in enumerate(installments, start=1):
                    if rec_pat.search(e.milestone or ""):
                        return _entry_answer(e, i, lang)

    # By percentage: "which installments are 8%?"
    pm = re.search(r"\b(\d{1,3})\s*%", q)
    if pm and (has_inst_word or AMOUNT_WORDS.search(q)):
        pct = Decimal(pm.group(1))
        hits = [(i, e) for i, e in enumerate(installments, start=1) if e.percentage == pct]
        if hits:
            rows = [_row(f"#{i} {_schedule_label(e)}", f"{format_inr(e.amount)} + GST {format_inr(e.gst)}") for i, e in hits]
            names = ", ".join(f"#{i} {_schedule_label(e)}" for i, e in hits)
            text = _t(lang, f"{len(hits)} installment(s) are {pct}%: {names}.",
                      f"{pct}% चे {len(hits)} हप्ते: {names}.", f"{pct}% की {len(hits)} किस्तें: {names}।")
            return text, [_facts(f"{pct}%", rows)]

    if not has_inst_word:
        return None
    t = calc.schedule_totals()
    # Count of installments
    if COUNT_WORDS.search(q) and not SUM_WORDS.search(q):
        others = len(entries) - len(installments)
        text = _t(lang, f"You have {len(installments)} agreement-value installments (plus {others} other-charge entries in the schedule).",
                  f"तुमचे {len(installments)} करार-मूल्य हप्ते आहेत (शेड्यूलमध्ये आणखी {others} इतर शुल्क नोंदी).",
                  f"आपकी {len(installments)} एग्रीमेंट-वैल्यू किस्तें हैं (शेड्यूल में {others} अन्य शुल्क प्रविष्टियां भी)।")
        rows = [_row(f"#{i} {_schedule_label(e)}", format_percentage(e.percentage) or "—") for i, e in enumerate(installments, start=1)]
        rows.append(_row(_t(lang, "Total percentage", "एकूण टक्केवारी", "कुल प्रतिशत"), format_percentage(t["installment_percentage"]), emphasis=True, op="="))
        return text, [_facts(_t(lang, "Installments", "हप्ते", "किस्तें"), rows)]
    # Total of installments
    if SUM_WORDS.search(q) or PERCENT_WORDS.search(q):
        total = t["installment_amount"] + t["installment_gst"]
        rows = [
            _row(_t(lang, "Installment amounts", "हप्त्यांची रक्कम", "किस्तों की राशि"), format_inr(t["installment_amount"])),
            _row("GST", format_inr(t["installment_gst"]), op="+"),
            _row(_t(lang, "Total incl. GST", "GST सह एकूण", "GST सहित कुल"), format_inr(total), emphasis=True, op="="),
            _row(_t(lang, "Total percentage", "एकूण टक्केवारी", "कुल प्रतिशत"), format_percentage(t["installment_percentage"])),
        ]
        text = _t(lang, f"Your {len(installments)} installments total {format_inr(t['installment_amount'])} + GST {format_inr(t['installment_gst'])} = {format_inr(total)} ({format_percentage(t['installment_percentage'])} of the agreement value).",
                  f"तुमच्या {len(installments)} हप्त्यांची एकूण रक्कम {format_inr(t['installment_amount'])} + GST {format_inr(t['installment_gst'])} = {format_inr(total)} आहे (करार मूल्याच्या {format_percentage(t['installment_percentage'])}).",
                  f"आपकी {len(installments)} किस्तों का कुल {format_inr(t['installment_amount'])} + GST {format_inr(t['installment_gst'])} = {format_inr(total)} है (एग्रीमेंट वैल्यू का {format_percentage(t['installment_percentage'])})।")
        return text, [_facts(_t(lang, "Installment totals", "हप्त्यांची बेरीज", "किस्तों का योग"), rows)]
    return None


# --- receipts -----------------------------------------------------------------------

@dataclass
class ReceiptQuery:
    filters: list[str] = field(default_factory=list)
    predicates: list[Callable[[Receipt], bool]] = field(default_factory=list)
    superlative: str | None = None


def _receipt_month_filter(q: str, lang: str, rq: ReceiptQuery) -> None:
    year_m = _YEAR.search(q)
    year = int(year_m.group(1)) if year_m else None
    # exact day + month ("20 Jul", "20/07/2026")
    for m in _DAY_MONTH.finditer(q):
        day, y = int(m.group(1)), m.group(3)
        month = _month_from_token(m.group(2))
        if month and 1 <= day <= 31 and 1 <= month <= 12:
            yy = int(y) if y else year
            rq.filters.append(f"{day} {MONTHS[lang][month - 1]}" + (f" {yy}" if yy else ""))
            rq.predicates.append(lambda r, d=day, mo=month, yy=yy: (p := parse_date(r.receipt_date)) is not None and p.day == d and p.month == mo and (yy is None or p.year == yy))
            return
    for month, pattern in MONTH_PATTERNS:
        if pattern.search(q):
            rq.filters.append(MONTHS[lang][month - 1] + (f" {year}" if year else ""))
            rq.predicates.append(lambda r, mo=month, yy=year: (p := parse_date(r.receipt_date)) is not None and p.month == mo and (yy is None or p.year == yy))
            return
    if year:
        rq.filters.append(str(year))
        rq.predicates.append(lambda r, yy=year: (p := parse_date(r.receipt_date)) is not None and p.year == yy)


def _receipt_query(q: str, lang: str) -> ReceiptQuery:
    rq = ReceiptQuery()
    for name, pattern, pred in MODE_FILTERS:
        if pattern.search(q):
            rq.filters.append({"cheque": _t(lang, "cheque", "चेक", "चेक"), "online": _t(lang, "online/NEFT", "ऑनलाइन/NEFT", "ऑनलाइन/NEFT"), "tds": "TDS"}[name])
            rq.predicates.append(pred)
    for pattern, bank in BANK_FILTERS:
        if pattern.search(q):
            rq.filters.append(bank.upper())
            rq.predicates.append(lambda r, b=bank: b in (r.bank_name or "").lower())
    _receipt_month_filter(q, lang, rq)
    for alias in _matched_items(q):
        names = [i.particular for i in _record_items(alias)]
        rq.filters.append(names[0] if names else alias.key.replace("_", " "))
        rq.predicates.append(lambda r, a=alias: bool(a.question.search(r.narration or "") or a.record.search(r.narration or "")))
    for name, pattern in SUPERLATIVES:
        if pattern.search(q):
            rq.superlative = name
            break
    return rq


def _receipt_row(r: Receipt, lang: str) -> dict[str, Any]:
    label = f"{_t(lang, 'Receipt', 'पावती', 'रसीद')} {r.receipt_number or '—'} · {format_date(r.receipt_date, lang) or '—'}"
    return _row(label, format_inr(r.amount))


def _is_latest(r: Receipt) -> bool:
    receipts = list(enumerate(load_record().receipts))
    if not receipts:
        return False
    latest = max(receipts, key=lambda p: ((parse_date(p[1].receipt_date) or date.min).toordinal(), p[0]))[1]
    return latest is r


def _receipt_card(r: Receipt, lang: str) -> dict[str, Any]:
    return {
        "type": "receipt",
        "data": {
            "is_latest": _is_latest(r),
            "receipt_number": r.receipt_number,
            "receipt_date": format_date(r.receipt_date, lang),
            "payment_mode": r.payment_mode,
            "bank_name": r.bank_name,
            "amount": str(r.amount),
            "amount_display": format_inr(r.amount),
            "narration": r.narration,
        },
    }


# "When was my first payment?" / "माझे पहिले पेमेंट कधी झाले?" — the earliest receipt.
_FIRST_PAYMENT = _rx(r"\b(first|earliest) payment\b", r"\bpa(hi|he)l[aie] (payment|bharna)\b", "पहिले पेमेंट",
                     "पहिला पेमेंट", "पहिला भरणा", "पहिली रक्कम", "पहला भुगतान", "पहला पेमेंट", "पहली पेमेंट")


def _receipts(q: str, lang: str) -> Answer | None:
    receipts = list(load_record().receipts)
    if not receipts:
        return None

    # Exact receipt number
    for num in re.findall(r"\b\d{4,}\b", q):
        hit = next((r for r in receipts if r.receipt_number == num), None)
        if hit:
            text = _t(lang, f"Receipt {num} is for {format_inr(hit.amount)}, dated {format_date(hit.receipt_date, lang)} ({hit.narration or '—'}).",
                      f"पावती {num} ची रक्कम {format_inr(hit.amount)} आहे, दिनांक {format_date(hit.receipt_date, lang)} ({hit.narration or '—'}).",
                      f"रसीद {num} की राशि {format_inr(hit.amount)} है, दिनांक {format_date(hit.receipt_date, lang)} ({hit.narration or '—'})।")
            return text, [_receipt_card(hit, lang)]

    in_scope = (RECEIPT_WORDS.search(q) or (PAID_WORDS.search(q) and not INSTALLMENT_WORDS.search(q))
                or (_FIRST_PAYMENT.search(q) and not INSTALLMENT_WORDS.search(q)))
    if not in_scope:
        return None
    rq = _receipt_query(q, lang)

    # "second receipt", "3rd receipt" → nth receipt in date order
    if RECEIPT_WORDS.search(q) and not rq.predicates:
        nth = next((n for n, p in ORDINALS if n > 1 and p.search(q)), None)
        if nth:
            ordered = sorted(enumerate(receipts), key=lambda x: (parse_date(x[1].receipt_date) or parse_date("1900-01-01"), x[0]))
            if nth <= len(ordered):
                r = ordered[nth - 1][1]
                text = _t(lang, f"Receipt #{nth} (in date order) is {r.receipt_number}: {format_inr(r.amount)} on {format_date(r.receipt_date, lang)} ({r.narration or '—'}).",
                          f"तारखेनुसार पावती #{nth}: क्र. {r.receipt_number}, {format_inr(r.amount)}, दिनांक {format_date(r.receipt_date, lang)} ({r.narration or '—'}).",
                          f"तिथि क्रम में रसीद #{nth}: सं. {r.receipt_number}, {format_inr(r.amount)}, दिनांक {format_date(r.receipt_date, lang)} ({r.narration or '—'})।")
                return text, [_receipt_card(r, lang)]

    # "the latest three receipts (and their total)" → that many, newest first, with their combined total
    top_n = _top_count(re.sub(r"\b\d{4,}\b", " ", q)) if rq.superlative else None
    if top_n and rq.superlative == "latest" and not rq.predicates:
        from ai import calc_answers
        from services import financial_engine

        return calc_answers.render(financial_engine.calculate_latest_receipts(top_n), lang)
    if top_n:
        pool = [r for r in receipts if all(p(r) for p in rq.predicates)]
        key = {
            "largest": lambda x: (x[1].amount, x[0]), "smallest": lambda x: (-x[1].amount, -x[0]),
            "first": lambda x: (-(parse_date(x[1].receipt_date).toordinal() if parse_date(x[1].receipt_date) else 0), -x[0]),
            "latest": lambda x: ((parse_date(x[1].receipt_date).toordinal() if parse_date(x[1].receipt_date) else 0), x[0]),
        }[rq.superlative]
        chosen = [r for _, r in sorted(enumerate(pool), key=key, reverse=True)[:top_n]]
        if chosen:
            total = sum((r.amount for r in chosen), Decimal("0"))
            word = {
                "largest": _t(lang, "largest", "सर्वात मोठ्या", "सबसे बड़ी"),
                "smallest": _t(lang, "smallest", "सर्वात लहान", "सबसे छोटी"),
                "first": _t(lang, "first", "पहिल्या", "पहली"),
                "latest": _t(lang, "latest", "सर्वात नवीन", "सबसे नई"),
            }[rq.superlative]
            lines = "; ".join(f"{r.receipt_number}: {format_inr(r.amount)}, {format_date(r.receipt_date, lang)}" for r in chosen)
            n = len(chosen)
            short = _t(lang, f" (your record has only {n})", f" (रेकॉर्डमध्ये फक्त {n} आहेत)", f" (रिकॉर्ड में केवल {n} हैं)") if n < top_n else ""
            text = _t(lang, f"Your {word} {n} receipts{short}: {lines}. Together they come to {format_inr(total)}.",
                      f"तुमच्या {word} {n} पावत्या{short}: {lines}. त्यांची एकूण रक्कम {format_inr(total)} आहे.",
                      f"आपकी {word} {n} रसीदें{short}: {lines}। इनका कुल योग {format_inr(total)} है।")
            rows = [_receipt_row(r, lang) for r in chosen]
            rows.append(_row(_t(lang, f"Total ({n} receipts)", f"एकूण ({n} पावत्या)", f"कुल ({n} रसीदें)"), format_inr(total), emphasis=True, op="="))
            return text, [_facts(_t(lang, "Receipts", "पावत्या", "रसीदें"), rows, ref=_receipt_ref(chosen))]

    if not rq.predicates and rq.superlative in (None, "latest"):
        if COUNT_WORDS.search(q) and not RECEIPT_WORDS.search(q):  # "how many payments have I made?"
            total = sum((r.amount for r in receipts), Decimal("0"))
            text = _t(lang, f"Your record has {len(receipts)} receipts (payments), totalling {format_inr(total)}.",
                      f"तुमच्या रेकॉर्डमध्ये {len(receipts)} पावत्या (पेमेंट्स) आहेत, एकूण {format_inr(total)}.",
                      f"आपके रिकॉर्ड में {len(receipts)} रसीदें (भुगतान) हैं, कुल {format_inr(total)}।")
            return text, [_facts(_t(lang, "Receipts", "पावत्या", "रसीदें"), [_receipt_row(r, lang) for r in receipts],
                                 ref=_receipt_ref(receipts))]
        return None  # general receipt questions are handled by the section answers

    selected = [r for r in receipts if all(p(r) for p in rq.predicates)]
    scope = ", ".join(rq.filters)
    scope_txt = f" ({scope})" if scope else ""
    if not selected and _matched_items(q):
        names = ", ".join(rq.filters)
        text = _t(lang, f"No receipt narration in your record mentions {names}. The record does not show which receipt paid which charge, so the payment status of this charge cannot be confirmed here. Please refer to the official customer statement.",
                  f"तुमच्या रेकॉर्डमधील कोणत्याही पावतीच्या तपशिलात {names} चा उल्लेख नाही. कोणती पावती कोणत्या शुल्कासाठी आहे हे रेकॉर्डमध्ये दिलेले नाही, त्यामुळे या शुल्काच्या पेमेंटची स्थिती येथे निश्चित करता येत नाही. कृपया अधिकृत ग्राहक स्टेटमेंट पहा.",
                  f"आपके रिकॉर्ड में किसी भी रसीद के विवरण में {names} का उल्लेख नहीं है। कौन सी रसीद किस शुल्क के लिए है, यह रिकॉर्ड में नहीं दिया गया है, इसलिए इस शुल्क के भुगतान की स्थिति यहां पुष्टि नहीं की जा सकती। कृपया आधिकारिक ग्राहक स्टेटमेंट देखें।")
        return text, []
    if not selected:
        text = _t(lang, f"No receipts in your record match{scope_txt}.",
                  f"तुमच्या रेकॉर्डमध्ये{scope_txt} जुळणारी कोणतीही पावती नाही.",
                  f"आपके रिकॉर्ड में{scope_txt} से मेल खाती कोई रसीद नहीं है।")
        return text, []

    if rq.superlative:
        key = {
            "largest": lambda x: x[1].amount, "smallest": lambda x: -x[1].amount,
            "first": lambda x: (-(parse_date(x[1].receipt_date).toordinal() if parse_date(x[1].receipt_date) else 0), -x[0]),
            "latest": lambda x: ((parse_date(x[1].receipt_date).toordinal() if parse_date(x[1].receipt_date) else 0), x[0]),
        }[rq.superlative]
        best = max(enumerate(selected), key=key)[1]
        word = {
            "largest": _t(lang, "largest", "सर्वात मोठी", "सबसे बड़ी"),
            "smallest": _t(lang, "smallest", "सर्वात लहान", "सबसे छोटी"),
            "first": _t(lang, "first", "पहिली", "पहली"),
            "latest": _t(lang, "latest", "सर्वात नवीन", "सबसे नई"),
        }[rq.superlative]
        text = _t(lang, f"Your {word} receipt{scope_txt} is {best.receipt_number}: {format_inr(best.amount)} on {format_date(best.receipt_date, lang)} ({best.narration or '—'}).",
                  f"तुमची {word} पावती{scope_txt} क्र. {best.receipt_number} आहे — दिनांक {format_date(best.receipt_date, lang)}, रक्कम {format_inr(best.amount)} ({best.narration or '—'}).",
                  f"आपकी {word} रसीद{scope_txt} सं. {best.receipt_number} है: {format_inr(best.amount)}, दिनांक {format_date(best.receipt_date, lang)} ({best.narration or '—'})।")
        return text, [_receipt_card(best, lang)]

    if len(selected) == 1 and not COUNT_WORDS.search(q) and not AVERAGE_WORDS.search(q):
        r = selected[0]
        text = _t(lang, f"The matching receipt{scope_txt} is {r.receipt_number}: {format_inr(r.amount)} on {format_date(r.receipt_date, lang)} ({r.narration or '—'}).",
                  f"निवडीनुसार{scope_txt} तुमची एक पावती आहे: क्र. {r.receipt_number}, दिनांक {format_date(r.receipt_date, lang)}, रक्कम {format_inr(r.amount)} ({r.narration or '—'}).",
                  f"मेल खाती रसीद{scope_txt}: सं. {r.receipt_number}, {format_inr(r.amount)}, दिनांक {format_date(r.receipt_date, lang)} ({r.narration or '—'})।")
        return text, [_receipt_card(r, lang)]

    total = sum((r.amount for r in selected), Decimal("0"))
    rows = [_receipt_row(r, lang) for r in selected]
    rows.append(_row(_t(lang, f"Total ({len(selected)} receipts)", f"एकूण ({len(selected)} पावत्या)", f"कुल ({len(selected)} रसीदें)"), format_inr(total), emphasis=True, op="="))
    title = _t(lang, "Receipts", "पावत्या", "रसीदें") + scope_txt

    if AVERAGE_WORDS.search(q):
        avg = (total / len(selected)).quantize(Decimal("0.01"))
        text = _t(lang, f"The average of {len(selected)} receipts{scope_txt} is {format_inr(avg)} (total {format_inr(total)}).",
                  f"निवडीनुसार{scope_txt} तुमच्या {len(selected)} पावत्यांची सरासरी रक्कम {format_inr(avg)} आहे (एकूण {format_inr(total)}).",
                  f"{len(selected)} रसीदों का{scope_txt} औसत {format_inr(avg)} है (कुल {format_inr(total)})।")
        return text, [_facts(title, rows, ref=_receipt_ref(selected))]
    if COUNT_WORDS.search(q) and not re.search(r"\bhow much\b|रक्कम|राशि|\bamount\b", q, re.I):
        text = _t(lang, f"You have {len(selected)} receipt(s){scope_txt}, totalling {format_inr(total)}.",
                  f"निवडीनुसार{scope_txt} तुमच्या {len(selected)} पावत्या आहेत; त्यांची एकूण रक्कम {format_inr(total)} आहे.",
                  f"आपकी{scope_txt} {len(selected)} रसीदें हैं, कुल {format_inr(total)}।")
        return text, [_facts(title, rows, ref=_receipt_ref(selected))]
    text = _t(lang, f"{len(selected)} receipt(s){scope_txt} add up to {format_inr(total)}.",
              (f"निवडीनुसार{scope_txt} तुमच्या {len(selected)} पावत्या आहेत; त्यांची एकूण रक्कम {format_inr(total)} आहे."
               if scope_txt else f"तुमच्या {len(selected)} पावत्यांची एकूण रक्कम {format_inr(total)} आहे."),
              f"{len(selected)} रसीदों का{scope_txt} कुल योग {format_inr(total)} है।")
    return text, [_facts(title, rows, ref=_receipt_ref(selected))]


# --- paid percentage ----------------------------------------------------------------

def _paid_percent(q: str, lang: str) -> Answer | None:
    if not (PERCENT_WORDS.search(q) and PAID_WORDS.search(q)) or re.search(r"\b\d{1,3}\s*%", q):
        return None
    from ai import calc_answers
    from services import financial_engine

    return calc_answers.render(financial_engine.calculate_paid_percentage(), lang)


# --- entry point --------------------------------------------------------------------

def answer_specific(message: str, lang: str) -> tuple[str, Answer] | None:
    """Return (intent_name, answer) for a specific question, or None."""
    q = _norm(message)
    for name, handler in (
        ("receipt_query", _receipts),
        ("paid_percentage", _paid_percent),
        ("schedule_query", _schedule),
        ("breakup_calculation", _breakup_aggregate),
        ("breakup_item", _breakup_items),
        ("property_field", _property_field),
    ):
        result = handler(q, lang)
        if result:
            return name, result
    return None
