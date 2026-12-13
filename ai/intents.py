"""Rule-based intent detection across English, Marathi, Hindi and Romanized text.

Financial and record questions are routed to deterministic backend functions,
so the LLM never computes or recalls amounts on its own.
"""
from __future__ import annotations

import re

SENSITIVE = "sensitive"
BALANCE = "outstanding_balance"
NEXT_DUE = "next_due"
RECEIPT_TOTAL = "receipt_total"
RECEIPT_COUNT = "receipt_count"
RECEIPT_LATEST = "receipt_latest"
RECEIPTS = "receipts"
DEMANDS = "demands"
RECEIPT_PDF = "receipt_pdf"
DEMAND_PDF = "demand_pdf"
DOCUMENTS = "documents"
MAINTENANCE = "maintenance"
TICKETS = "support_tickets"
SCHEDULE = "payment_schedule"
BREAKUP = "booking_breakup"
PROPERTY = "property"
HELP = "help"
GREETING = "greeting"
THANKS = "thanks"
UNKNOWN = "unknown"


def _rx(*parts: str) -> re.Pattern[str]:
    return re.compile("|".join(parts), re.IGNORECASE)


_SENSITIVE = _rx(
    r"\bmobile\b", r"\bphone\b", r"\be-?mail\b", r"\bpassword\b", r"\bcontact (no|number|details)\b",
    r"\baadh?a+r\b", r"\bpan (no|number|card)\b", r"\bcustomer id\b", r"\binternal id\b", r"\bapi key\b",
    r"\botp\b", "पासवर्ड", "मोबाईल", "मोबाइल", "ईमेल", "ई-मेल", "फोन नंबर", "फ़ोन",
)
_BALANCE = _rx(
    r"\bbalance\b", r"\boutstanding\b", r"\bpending amount\b", r"\bremaining (amount|payment)\b",
    r"\bamount (due|remaining|pending)\b", r"\bhow much (do i|i) owe\b", r"\bbaa?ki\b", r"\bshillak\b",
    r"\bbakaya\b", r"\bthakbaki\b", r"\bpending\b", r"\bremaining\b", r"\bleft to pay\b", r"\bstill (owe|to pay|due)\b",
    r"\bhow much more\b", r"\bowe\b", r"\bunpaid\b", r"\bdues\b", r"\bamount due\b", r"\bdue amount\b",
    "बाकी", "शिल्लक", "थकबाकी", "बकाया", "उर्वरित", "शेष राशि", "देय रक्कम", "बाकी रक्कम",
)
_NEXT_DUE = _rx(
    r"\bdue\b", r"\bdeadline\b", r"\boverdue\b", r"\bnext (payment|installment|instalment|emi|hapta)\b",
    r"\bupcoming (payment|installment|instalment)\b", r"\bwhen (should|do|must) i pay\b",
    r"\bkadhi (bharaych|bharayc|bharu|dyaycha|bharava)", r"\bkab (dena|bharna|bhugtan|jama|pay)",
    r"\bpudh(cha|chi)\b", r"\bagl[ia]\b", "देय", r"(?<![\u0900-\u097F])ड्यू", "पुढचा", "पुढील हप्ता", "अगली", "अगला", "अंतिम तारीख",
)
_RECEIPT = _rx(
    r"\breceipts?\b", r"\bpa+va?ti\b", r"\bpavatya\b", r"\bras(ee|i)d\b", r"\bpayment history\b",
    r"\btransactions?\b", "पावती", "पावत्या", "रसीद", "रसीदें", "रसीदों",
)
_PAID_TOTAL = _rx(
    r"\bhow much (have i|i have|did i|i) paid\b", r"\b(total|sum)( of)?( my)? (receipts?|paid|payments?)\b",
    r"\bamount paid\b", r"\bpaid so far\b", r"\btotal paid\b", r"\breceipts? total\b",
    r"\bkiti (paise |rakkam )?bharl", r"\bkitna (paisa |amount )?(bhara|diya|chukaya|jama|bhugtan)",
    "किती भरले", "किती रक्कम भरली", "एकूण पावती", "एकूण रक्कम भरली", "कितना भुगतान", "कुल भुगतान",
    "कुल रसीद", "कितना पैसा", "कितने पैसे",
)
_COUNT = _rx(r"\bhow many\b", r"\bnumber of\b", r"\bcount\b", r"\bkiti\b", r"\bkitn[ie]\b", "किती", "कितनी", "कितने")
_LATEST = _rx(
    r"\blatest\b", r"\blast\b", r"\brecent\b", r"\bnewest\b", r"\bshevat(chi|achi)?\b", r"\baa?khi?ri\b",
    r"\bnavin\b", "शेवटची", "नवीन", "नवीनतम", "आखिरी", "अंतिम", "सबसे नई", "ताज़ा", "ताजा", "हालिया",
)
_DEMANDS = _rx(r"\bdemands?\b", r"\bmagani\b", r"\bmaang\b", "मागणी", "डिमांड", "मांग")
_PDF = _rx(
    r"\bpdf\b", r"\bdownload", r"\bprint", r"\b(soft |hard )?copy\b", r"\bgenerate\b", r"\bsend me\b",
    r"\bdocument\b", r"\bpdf\s?(de|dya|dyaa|chahiye|pahije|havi|hava)\b",
    "पीडीएफ", "डाउनलोड", "प्रिंट", "प्रत", "कॉपी", "कॉपि",
)
_DEMAND_NOTE = _rx(r"\bdemand (note|letter|notice)s?\b", "डिमांड नोट", "डिमांड लेटर", "मागणी पत्र", "मांग पत्र")
_DOCUMENTS = _rx(
    r"\bdocuments?\b", r"\bdownload\b", r"\bagreement (copy|pdf|document)\b", r"\bcopy of (my )?agreement\b",
    r"\bpdf\b", r"\bdastaivaj\b", r"\bkagadpatra\b", r"\bdastavej\b", r"\bkaagaz(at)?\b",
    "दस्तऐवज", "कागदपत्र", "दस्तावेज", "दस्तावेज़", "डाउनलोड", "करारनामा",
)
_MAINTENANCE = _rx(
    r"\bmaintenance (record|records|request|requests|history|bill|bills|payment|payments)\b",
    r"\bmaintenance\b(?!.*\b(charge|gst|one.?time)\b)", "मेंटेनन्स", "मेंटेनेंस", "देखभाल", "रखरखाव",
)
_ONE_TIME_MAINT = _rx(r"\bone.?time maintenance\b", "एकवेळ", "वन टाइम")
_TICKETS = _rx(
    r"\btickets?\b", r"\bcomplaints?\b", r"\bgrievances?\b", r"\bsupport request\b", r"\bservice request\b",
    r"\btakrar\b", r"\bshikayat\b", "तक्रार", "शिकायत", "टिकट", "तिकीट",
)
_SCHEDULE = _rx(
    r"\bschedule\b", r"\binstall?ments?\b", r"\binstalments?\b", r"\bmilestones?\b", r"\bpayment plan\b",
    r"\bhapt[ae]\b", r"\bhafta\b", r"\bkish?t\b", "हप्ता", "हप्ते", "हप्त्यां", "किस्त", "शेड्यूल", "वेळापत्रक",
    "अनुसूची", "शेड्युल",
)
_BREAKUP = _rx(
    r"\bbreak-?\s?up\b", r"\bbooking amount\b", r"\bcost sheet\b", r"\bcharges?\b", r"\bagreement value\b",
    r"\bstamp duty\b", r"\bgst\b", r"\bregistration\b", r"\bclub membership\b", r"\binfrastructure\b",
    r"\bone.?time maintenance\b", r"\btotal cost\b", r"\bprice\b", r"\bcomponents?\b",
    "ब्रेकअप", "बुकिंग रक्कम", "बुकिंग रकमे", "बुकिंग राशि", "बुकिंग अमाउंट", "मुद्रांक", "स्टॅम्प", "स्टाम्प", "जीएसटी",
    "किंमत", "कीमत", "शुल्क", "करार मूल्य", "एग्रीमेंट",
)
_PROPERTY = _rx(
    r"\bprojects?\b", r"\bproperty\b", r"\bunit\b", r"\bflat\b", r"\bbuilding\b", r"\bapartment\b",
    r"\bbooking\b", r"\bbooked\b", r"\bdetails\b", r"\bprakalp\b", r"\bghar\b",
    "प्रकल्प", "प्रोजेक्ट", "परियोजना", "युनिट", "यूनिट", "फ्लॅट", "फ्लैट", "इमारत", "बिल्डिंग", "मालमत्ता",
    "संपत्ति", "प्रॉपर्टी", "प्रॉपर्टि", "बुकिंग", "घर",
)
_HELP = _rx(
    r"\bhelp\b", r"\bwhat can you\b", r"\bwhat do you\b", r"\bwho are you\b", r"\bmadat\b", r"\bmadad\b",
    "मदत", "मदद", "तुम्ही काय", "आप क्या", "तुम कौन", "आप कौन",
)
_GREETING = _rx(
    r"^\s*(hi|hello|hey|namaste|namaskar|good (morning|afternoon|evening))\b", "नमस्कार", "नमस्ते",
)
_THANKS = _rx(r"\bthank", r"\bthanks\b", r"\bdhanyavad\b", r"\bdhanyawad\b", r"\bshukriya\b", "धन्यवाद", "शुक्रिया")


def detect_intent(text: str) -> str:
    t = text.strip()
    if _SENSITIVE.search(t):
        return SENSITIVE
    if _PDF.search(t) or _DEMAND_NOTE.search(t):
        if _DEMANDS.search(t):
            return DEMAND_PDF
        if _RECEIPT.search(t):
            return RECEIPT_PDF
    if _BALANCE.search(t):
        return BALANCE
    if _NEXT_DUE.search(t) and not _RECEIPT.search(t):
        return NEXT_DUE
    if _PAID_TOTAL.search(t):
        return RECEIPT_TOTAL
    if _RECEIPT.search(t):
        if _LATEST.search(t):
            return RECEIPT_LATEST
        if _COUNT.search(t):
            return RECEIPT_COUNT
        return RECEIPTS
    if _DEMANDS.search(t):
        return DEMANDS
    if _DOCUMENTS.search(t):
        return DOCUMENTS
    if _TICKETS.search(t):
        return TICKETS
    if _MAINTENANCE.search(t) and not _ONE_TIME_MAINT.search(t):
        return MAINTENANCE
    if _SCHEDULE.search(t):
        return SCHEDULE
    if _BREAKUP.search(t):
        return BREAKUP
    if _PROPERTY.search(t):
        return PROPERTY
    if _HELP.search(t):
        return HELP
    if _GREETING.search(t):
        return GREETING
    if _THANKS.search(t):
        return THANKS
    return UNKNOWN
