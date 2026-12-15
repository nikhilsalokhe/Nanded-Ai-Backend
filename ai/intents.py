"""Rule-based intent detection across English, Marathi, Hindi and Romanized text.

Financial and record questions are routed to deterministic backend functions,
so the LLM never computes or recalls amounts on its own.
"""
from __future__ import annotations

import re

SENSITIVE = "sensitive"
BALANCE = "outstanding_balance"
BOOKING_AMOUNT = "booking_amount"
LAST_PAYMENT = "last_payment"
PAYMENTS_MADE = "payments_made"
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
DEMAND_MISSING = "demand_missing"
BOOKING_DETAILS = "booking_details"
PAID_PERCENT = "paid_percentage"
DEMAND_TOTAL = "demand_total"
COMPARE = "compare_amounts"
PERCENT_CALC = "percentage_calculation"
CALC_DETAILS = "calculation_details"
SCHEDULE_CALC = "schedule_calculation"
NO_FABRICATION = "no_fabrication"


def _rx(*parts: str) -> re.Pattern[str]:
    return re.compile("|".join(parts), re.IGNORECASE)


_SENSITIVE = _rx(
    r"\bmobile\b", r"\bphone\b", r"\be-?mail\b", r"\bpassword\b", r"\bcontact (no|number|details)\b",
    r"\baadh?a+r\b", r"\bpan (no|number|card)\b", r"\bcustomer id\b", r"\binternal id\b", r"\bapi key\b",
    r"\botp\b", "पासवर्ड", "मोबाईल", "मोबाइल", "ईमेल", "ई-मेल", "फोन नंबर", "फ़ोन",
)
_BALANCE = _rx(
    r"\bpayment (information|info|details|status|summary)\b", r"\bpayment ki jankari\b", r"\bpayment chi mahiti\b",
    "पेमेंटची माहिती", "पेमेंटचा तपशील", "पेमेंट की जानकारी", "पेमेंट का विवरण", "भुगतान की जानकारी",
    r"\bstill pending\b", r"\bpending (amount|payment|balance)\b",
    r"\bwhat('?s| is) (still )?left\b", r"\bhow much (is )?(still )?left\b",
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
    r"\btransactions?\b", r"\brec(ie|ei)pt\b", r"\brisi?t\b", "पावती", "पावत्या", "पावत्यां", "रसीद", "रसीदें", "रसीदों",
    "रिसीट", "रिसिट", "रीसीट", "रिसीप्ट", "रिसिप्ट",
)
_PAID_TOTAL = _rx(
    r"\bhow much (have i|i have|did i|i) paid\b", r"\b(total|sum)( of)?( my)? (receipts?|paid|payments?)\b",
    r"\bamount paid\b", r"\bpaid amount\b", r"\bpaid so far\b", r"\btotal paid\b", r"\breceipts? total\b",
    r"\btotal (of )?(my |all )?(my )?receipts?\b", r"\breceipt amount\b",
    "भरलेली रक्कम", "भुगतान राशि", "भुगतान की राशि", "भुगतान की गई राशि", "जमा राशि",
    r"\bhow much (payment|money|amount)\b.{0,25}\b(made|paid|done|given)\b",
    r"\bkiti (paise |rakkam )?bharl", r"\bkitna (paisa |amount )?(bhara|diya|chukaya|jama|bhugtan)",
    "किती भरले", "किती रक्कम भरली", "एकूण पावती", "एकूण रक्कम भरली", "कितना भुगतान", "कुल भुगतान",
    "कुल रसीद", "कितना पैसा", "कितने पैसे",
)
_COUNT = _rx(r"\bhow many\b", r"\bnumber of\b", r"\bcount\b", r"\bkiti\b", r"\bkitn[ie]\b", "किती", "कितनी", "कितने")
_LATEST = _rx(
    r"\blatest\b", r"\blast\b", r"\brecent\b", r"\bnewest\b", r"\bshevat(chi|achi)?\b", r"\baa?khi?ri\b",
    r"\bnavin\b", "शेवटची", "नवीन", "नवीनतम", "आखिरी", "अंतिम", "सबसे नई", "ताज़ा", "ताजा", "हालिया",
)
_DEMANDS = _rx(r"\bdemands?\b", r"\bmagani\b", r"\bmagnya\b", r"\bmaang\b", "मागणी", "मागण्या", "डिमांड", "मांग")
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


# --- multilingual concepts used by the rules below -------------------------------------------
# Each concept lists English, Devanagari (Marathi + Hindi) and Romanized forms of the same meaning, so a question
# is recognised by what it asks rather than by one exact keyword.
_AT_BOOKING = _rx(
    r"\b(when|while|at the time of|during|at) (booking|i booked|i was booking)\b", r"\bbooking (chya |chi )?veli\b",
    r"\bbooking (ke|ki) (time|samay|waqt|vakt)\b", r"\bbooking kartana\b", r"\bbooking karte (waqt|samay)\b",
    "बुकिंगच्या वेळी", "बुकिंग करताना", "बुकिंगवेळी", "बुकिंग के समय", "बुकिंग के वक्त", "बुकिंग करते समय",
)
_BOOKING_AMOUNT = _rx(
    r"\bbooking (amount|amt|value|price|cost|rakkam|rashi|raqam)\b", r"\bfinal booking\b",
    r"\bbooked (amount|amt|value|price|cost)\b",
    r"\b(flat|unit|property|apartment|house|home|ghar|bungalow|row ?house)('?s)? (total )?(price|cost|value|kimmat|kimat|kimat)\b",
    r"\b(total|overall|full) (price|cost|value) of (my|the) (flat|unit|property|apartment|house|home)\b",
    r"\b(what|how much) did (my|the) (flat|unit|property|apartment|house|home) cost\b",
    r"\bhow much (is|was|does|did) (my|the) (flat|unit|property|apartment|house|home)( cost| worth)?\b",
    r"\b(flat|ghar)(chi|chya|ka|ki) (ekun |total |kul )?(kimmat|kimat|rakkam)\b",
    "बुकिंग अमाउंट", "बुकिंग अमौंट", "बुकिंग रक्कम", "बुकिंग रकम", "बुकिंगची रक्कम", "बुकिंग राशि", "बुकिंग की राशि",
    "बुकिंगची किंमत", "फायनल बुकिंग", "फाइनल बुकिंग",
    r"(फ्लॅट|फ्लैट|घर|युनिट|यूनिट|बंगला|प्रॉपर्टी)(चे|ची|चा|च्या|ाचे|ाची|ाचा|ाच्या| का| की| के)? ?(एकूण|कुल|पूर्ण)? ?(किंमत|कीमत|मूल्य|रक्कम|राशि)",
    r"(फ्लॅट|फ्लैट|घर)(चे|ाचे|ची|ाची| का| की| के)? ?(एकूण|कुल)? ?(किती|कितने|कितना) ?(पैसे|रुपये|रक्कम)",
)
_BREAKUP_WORDS = _rx(
    r"\bbreak-?\s?up\b", r"\bcomponents?\b", r"\bcost sheet\b", r"\bitemi[sz]ed\b", r"\bsplit\b", r"\btapshil\b",
    "ब्रेकअप", "तपशील", "घटक", "विभागणी", "विवरण",
)
_PAID = _rx(
    r"\bpaid\b", r"\bpay(ed)?\b(?! (by|before|till|until) )", r"\bpayments? (made|done)\b", r"\bbhar(le|la|li|lya|lele|lay|ale)\b",
    r"\b(diye|diya|bhara|chukaya|chukaye|jama kel[ea]|jama kiya|jama kiye)\b",
    "भरले", "भरली", "भरला", "भरल्या", "भरलेले", "भरलेली", "भरलेत", "भरलय", "भरलंय", "जमा केले", "जमा केली",
    "भुगतान किया", "भुगतान किए", "चुकाया", "चुकाए", "दिए हैं", "दिया है", "जमा किए", "जमा किया",
)
_REMAINING = _rx(
    r"\b(left|remaining|pending|outstanding|balance|due amount|still (owe|to pay|due))\b", r"\bbaa?ki\b", r"\bural(e|a|i)\b",
    r"\bshillak\b", r"\bbakaya\b", r"\bthakbaki\b", r"\b(done|finished|completed?) (paying|payment)\b",
    r"\b(fully|completely) paid\b", r"\bpaid (in full|everything|it all|fully)\b", r"\bclear(ed)? (all|my) (dues|payments?)\b",
    "बाकी", "उरले", "उरलेली", "उरलेले", "उरलेत", "शिल्लक", "थकबाकी", "बकाया", "शेष", "उर्वरित", "पूर्ण भरले", "पूरा भुगतान",
)
_DONE_PAYING = _rx(
    r"\b(am i|have i|did i) (done|finished|completed?) (paying|payments?|with (the |my )?payments?)\b",
    r"\b(is|has) (my|the) (flat|unit|property|payment|booking)( been)? (fully|completely) paid\b",
    r"\bhave i paid (everything|it all|in full|fully|the full amount)\b", r"\bpaid in full\b", r"\bany dues\b",
    "सगळे पैसे भरले", "सर्व पैसे भरले", "पूर्ण पैसे भरले", "पूर्ण रक्कम भरली", "पूरा पैसा", "पूरा भुगतान हो गया",
    r"\b(sagle|sarva|purn|pura|poora) (paise|paisa|payment) (bharle|bharla|ho gaya|de diya)\b",
)
_LAST = _rx(
    r"\b(last|latest|recent|most recent|newest|previous)\b", r"\bshevat(chi|cha|che|achi|acha)?\b", r"\baa?khi?ri\b",
    "शेवटची", "शेवटचा", "शेवटचे", "शेवटच्या", "अलीकडची", "अलीकडील", "आखिरी", "पिछली", "पिछला", "हाल ही", "सबसे हाल",
)
_FIRST = _rx(r"\b(first|earliest|oldest)\b", r"\bpahil(a|i|e)\b", r"\bpehl(a|i|e)\b", "पहिली", "पहिला", "पहिले", "पहली", "पहला")
_PAYMENT = _rx(
    r"\bpay(ment|ments|ed)?\b", r"\bpaid\b", r"\btransaction\b", r"\bbhar(la|li|le|na)\b", r"\bhapta\b",
    "पेमेंट", "पेमेन्ट", "भरणा", "भरला", "भरली", "भरले", "भुगतान", "हप्ता", "रक्कम भरली", "पैसे भरले",
)
_WHEN = _rx(r"\bwhen\b", r"\bwhat date\b", r"\bwhich date\b", r"\bdate\b", r"\bkadhi\b", r"\bkevha\b", r"\bkab\b",
            r"\btarikh\b", "कधी", "केव्हा", "कब", "तारीख", "तारखेला", "दिनांक", "तिथि")
_HOW_MANY = _rx(r"\bhow many\b", r"\bnumber of\b", r"\bcount\b", r"\bkiti\b", r"\bkitn[ie]\b", "किती", "कितनी", "कितने")
_HOW_MUCH = _rx(
    r"\bhow much\b", r"\btotal\b", r"\bamount\b", r"\bsum\b", r"\bkiti (paise|rakkam|amount|rupaye|rs)\b", r"\bkitna\b",
    r"\bkitne (paise|rupaye)\b", r"\bekun\b", r"\btill (now|date)\b", r"\bso far\b", r"\baata ?paryant\b", r"\bab tak\b",
    "किती पैसे", "किती रक्कम", "किती रुपये", "एकूण", "आतापर्यंत", "आत्तापर्यंत", "कितना", "कितने पैसे", "कितने रुपये", "कुल",
    "अब तक", "रक्कम", "राशि",
)
_INSTALLMENT_WORD = _rx(r"\binstall?ments?\b", r"\binstalments?\b", r"\bemis?\b", r"\bhapt[ae]\b", r"\bkish?t(e|en|on)?\b",
                        "हप्ता", "हप्ते", "हप्त्या", "किस्त", "किस्तें", "किश्त")


# "Is any demand letter missing?", "कोणते डिमांड लेटर उपलब्ध नाही", "कौन-सा डिमांड लेटर उपलब्ध नहीं है"
_MISSING = _rx(r"\bmissing\b", r"\bnot available\b", r"\bunavailable\b", r"\bnot (been )?(received|issued|sent)\b",
               r"\bnahi mil\w*\b", "उपलब्ध नाही", "उपलब्ध नहीं", "मिळाले नाही", "मिळाली नाही", "गहाळ", "मिसिंग",
               "नहीं मिला", "नहीं मिली", "गायब")
# An instruction about how to answer, not a question: "if you cannot find a document, don't create a sample one".
_NO_FABRICATION = _rx(
    r"\b(sample|fake|dummy|made[- ]up|placeholder|fabricated?)\s+(document|receipt|letter|pdf|data|copy)",
    r"\binstead of (creating|making|generating)\b", r"\bdo(n'?t| not) (create|make up|invent|fabricate|generate)\b",
    "बनावट", "नकली", "खोटे डॉक्युमेंट", "खोटा दस्तऐवज", "डमी", "फर्जी",
)


# "my booking details", "बुकिंगची माहिती", "बुकिंग की जानकारी": the flat and its booking (date, amount)
_BOOKING_DETAILS = _rx(r"\bbooking (details|information|info|summary)\b", r"\bbooking (chi|ki) (mahiti|jankari)\b",
                       r"बुकिंग(ची|चा|ची सर्व)? (माहिती|तपशील)", r"बुकिंग (की )?(जानकारी|विवरण)")


# Financial calculations (answered by services.financial_engine)
_CALC_DETAILS = _rx(
    r"\b(calculation|working|breakdown|computation)s?( details?)?\b.*\b(show|give|explain|see)\b",
    r"\b(show|give|explain|see)\b.*\b(calculation|working|breakdown|computation)s?\b",
    r"\bhow (did|do) you (calculate|compute|get|arrive)\b", r"\bcalculation details?\b",
    r"\b(hisab|hishob|ganana)\b", "गणनेचा तपशील", "गणना दाखव", "गणनेचे तपशील", "हिशोब दाखव", "हिशेब दाखव",
    "गणना का विवरण", "गणना दिखा", "हिसाब दिखा", "हिसाब बता", "गणना कैसे",
)
_COMPARE = _rx(r"\bcompar(e|ison|ing)\b", r"\bversus\b", r"\bvs\.?\b", r"\btulna\b", "तुलना")
# "18% GST on agreement value", "10% of my booking amount" (not "installments of 8%")
_RATE_OF = _rx(
    r"\d+(\.\d+)?\s*(%|percent\b|per cent\b|टक्के|प्रतिशत|टक्का|फीसदी)\s*(gst\s*|जीएसटी\s*)?(of|on|at)\b.{0,30}"
    r"\b(booking|agreement|paid|payment|receipt|amount|value|cost|price)",
    r"\d+(\.\d+)?\s*(%|percent\b|टक्के|प्रतिशत)\s*(gst|जीएसटी)",
    r"(gst|जीएसटी).{0,30}\b(at|@)\s*\d+(\.\d+)?\s*(%|percent)",
    r"(बुकिंग|करार|एग्रीमेंट|भरलेल|भुगतान)[^।?.]{0,30}(चे|ची|चा|वर|का|की|पर)\s*\d+(\.\d+)?\s*(%|टक्के|प्रतिशत)",
)
_PERCENT = _rx(r"\bpercent(age)?\b", r"%", r"\btakke(vari)?\b", r"\bpratishat\b", "टक्के", "टक्केवारी", "प्रतिशत",
               "फीसदी", "टक्का")
_DEMANDED = _rx(r"\bdemand(ed|s)?\b", r"\bmagani\b", "मागणी", "डिमांड", "मांग")
_AMOUNT_ASK = _rx(r"\bamount\b", r"\btotal\b", r"\bhow much\b", r"\bsum\b", r"\bvalue\b", r"\b(kiti|kitna|kitni|rakkam|rashi)\b",
                  "रक्कम", "राशि", "किती", "कितना", "कितनी", "बेरीज", "योग", "एकूण", "कुल", "रकम")


_SCHEDULE_WORD = _rx(r"\bschedule", r"\bpayment plan\b", "शेड्यूल", "शेड्युल", "वेळापत्रक", "अनुसूची")
_TOTAL_WORD = _rx(r"\btotal\b", r"\bsum\b", r"\bcombined\b", "एकूण", "बेरीज", "कुल", "योग", "जोड़")


def _has_period(text: str) -> bool:
    from services.date_query import parse_date_query

    return parse_date_query(text) is not None


def detect_intent(text: str) -> str:
    t = text.strip()
    if _SENSITIVE.search(t):
        return SENSITIVE
    if _NO_FABRICATION.search(t):
        return NO_FABRICATION
    if _MISSING.search(t) and (_DEMANDS.search(t) or _DEMAND_NOTE.search(t)):
        return DEMAND_MISSING
    if _BOOKING_DETAILS.search(t):
        return BOOKING_DETAILS
    if _CALC_DETAILS.search(t):
        return CALC_DETAILS
    if _COMPARE.search(t):
        return COMPARE
    if _RATE_OF.search(t):
        return PERCENT_CALC
    if _RECEIPT.search(t) and _TOTAL_WORD.search(t) and not _LATEST.search(t) and not _COUNT.search(t):
        return RECEIPT_TOTAL  # "total of all my receipts", "पावत्यांची एकूण रक्कम", "रसीदों की कुल राशि"
    if (_SCHEDULE.search(t) or _NEXT_DUE.search(t)) and _AMOUNT_ASK.search(t) and not _PAID.search(t) and (
            _has_period(t) or (_TOTAL_WORD.search(t) and _SCHEDULE_WORD.search(t))):
        return SCHEDULE_CALC  # "total scheduled amount", "how much is due in 2023"
    if _PERCENT.search(t) and (_PAID.search(t) or _PAYMENT.search(t) or _RECEIPT.search(t)):
        return PAID_PERCENT
    if _DEMANDED.search(t) and _AMOUNT_ASK.search(t) and not _PDF.search(t):
        return DEMAND_TOTAL
    if _PDF.search(t) or _DEMAND_NOTE.search(t):
        if _DEMANDS.search(t):
            return DEMAND_PDF
        if _RECEIPT.search(t):
            return RECEIPT_PDF
    # The booking amount itself (not its itemised breakup and not what was paid towards it).
    if _BOOKING_AMOUNT.search(t) and not _BREAKUP_WORDS.search(t) and not _REMAINING.search(t) and not _PAID.search(t):
        return BOOKING_AMOUNT
    # "How much did I pay when booking?" / "बुकिंगच्या वेळी किती भरले?": the booking amount, not the receipts total.
    if _AT_BOOKING.search(t) and _HOW_MUCH.search(t) and not _REMAINING.search(t) and not _BREAKUP_WORDS.search(t):
        return BOOKING_AMOUNT
    # "When was my last payment?" — the latest receipt, answered with its date.
    if (_LAST.search(t) and (_PAYMENT.search(t) or (_RECEIPT.search(t) and _WHEN.search(t)))
            and not _INSTALLMENT_WORD.search(t) and not _REMAINING.search(t)):
        return LAST_PAYMENT
    # "When was my first payment?" / "पहिले पेमेंट कधी झाले?" — the earliest receipt (a new question, not a follow-up).
    if (_FIRST.search(t) and (_PAYMENT.search(t) or (_RECEIPT.search(t) and _WHEN.search(t)))
            and not _INSTALLMENT_WORD.search(t) and not _REMAINING.search(t)):
        return RECEIPTS
    # "How many installments have I paid?" — the record has receipts, not receipt-to-installment links.
    if _INSTALLMENT_WORD.search(t) and _PAID.search(t) and not _REMAINING.search(t):
        return PAYMENTS_MADE
    if (_HOW_MANY.search(t) and _PAID.search(t) and _PAYMENT.search(t) and not _RECEIPT.search(t)
            and not _HOW_MUCH.search(t) and not _REMAINING.search(t)):
        return PAYMENTS_MADE
    if _DONE_PAYING.search(t) or _BALANCE.search(t) or (_REMAINING.search(t) and (_HOW_MUCH.search(t) or _PAYMENT.search(t) or _HOW_MANY.search(t))):
        return BALANCE
    if _PAID.search(t) and _HOW_MUCH.search(t) and not _NEXT_DUE.search(t):
        return RECEIPT_TOTAL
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
