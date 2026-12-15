"""Several questions in one message: split them, answer each from the record, and combine the answers.

"Tell me my booking amount and how much I have paid", "flat number sang ani remaining payment kiti aahe",
"बुकिंग तारीख सांगा आणि 5 जानेवारी 2023 चे डिमांड लेटर द्या".

- The model's plan lists every question as a task (``Plan.tasks``). Without the model, ``split_questions`` splits
  the message at question boundaries and joining words (and / आणि / ani / और / aur, "?", ";") and keeps a split
  only where each part is a question the rule-based detector recognises on its own; anything else stays joined
  to the question before it ("receipts of January and February" stays one question).
- Each part is answered independently by the normal single-question path, so every figure still comes from the
  signed-in customer's record, and a part that cannot be answered says so without hiding the others.
- ``combine`` joins the parts into one reply: a bold label per part, the cards of every part, no duplicates.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from ai import intents as I
from services.date_query import parse_date_query

MAX_PARTS = 8

_D = "\u0900-\u097F"
_JOIN_WORDS = r"(?:and also|and then|and|also|as well as|plus|aani|ani|aur|tasech|shivay|sath hi)"
_DEVA_JOIN = r"(?:आणि|तसेच|त्याचबरोबर|शिवाय|आणखी|और|तथा|साथ ही|इसके अलावा)"
_SPLIT = re.compile(
    # a sentence boundary, with any joining word after it ("... receipt. Also tell me ...")
    rf"(?P<sent>\s*(?:[?;।!]+|\.(?=\s|$)|\n)[\s?;।!.]*(?:(?:{_JOIN_WORDS}|{_DEVA_JOIN})\s+)?)"
    rf"|(?P<comma>\s*,\s*(?:(?:and|aani|ani|aur|आणि|और)\s+)?)"
    rf"|(?P<conj>\s+{_JOIN_WORDS}\s+|\s*(?<![{_D}]){_DEVA_JOIN}\s+)",
    re.IGNORECASE,
)
_ABBREVIATION = re.compile(r"\b(?:no|nos|rs|dt|mr|mrs|st|sr|ref|sq|ft)$", re.IGNORECASE)
_OWN_REFERENCE = re.compile(r"\d{5,}")
# A part the rules cannot classify is still a question of its own (answered, or reported as not available) when it
# asks something ("what / kiti / क्या / सांगा ...") about something ("parking", "नंबर"), unlike a continuation
# ("February", "and NEFT") or a filler ("ते पण सांग", "te pan sang").
_ASKS = re.compile(
    r"\b(what|which|when|where|how|who|why|is|are|do|does|did|can|show|tell|give|send|list|identify|find|calculate|"
    r"kiti|kay|kadhi|konta|kuthe|kasa|kya|kitna|kitni|kab|kaun|kahan|kaise|sang|sanga|dakhva|dya|batao|bataiye|"
    r"dikhao|bhejo)\b"
    r"|काय|किती|कधी|कोणता|कोणती|कुठे|कसा|क्या|कितना|कितनी|कब|कौन|कहां|कहाँ|कैसे|सांग|दाखव|द्या|पाठव|बता|दिखा|भेज|"
    r"ओळख|शोध|काढा|पहचान|खोज",
    re.IGNORECASE,
)
_FILLER = set(
    "what which when where how who why is are do does did can show tell give send list please also me my mine the a an "
    "of to for and it its that this those these one ones same too about is was be i you your kiti kay kadhi kya kitna "
    "kab sang sanga dakhva dya batao bataiye dikhao bhejo mala maza mazi maze majha majhi te pan pun ani aani aur bhi "
    "mera meri mere mujhe hai aahe ahe ka ki ke cha chi che now".split()
) | set("मला माझा माझी माझे ते पण पण सांग सांगा दाखवा द्या आहे काय किती कधी आणि मेरा मेरी मेरे मुझे क्या है और भी बताइए "
        "बताओ दिखाओ कितना कब का की के आता अब".split())


def _deva(*words: str) -> str:
    return "|".join(rf"(?<![{_D}]){w}(?![{_D}])" for w in words)


# Conditions qualify the question they follow and are kept with it ("If it is unavailable, show the closest date").
_CONDITION = re.compile(rf"^\s*(?:if|in case|unless)\b|^\s*(?:{_deva('अगर', 'यदि', 'जर')})|नसेल तर|नसल्यास|नहीं तो",
                        re.IGNORECASE)
_CONSEQUENT = re.compile(rf"^\s*(?:then\b|{_deva('तो', 'तर')})", re.IGNORECASE)
# Exclusions and limits only restrict the answer, which shows only what was asked anyway: they are dropped
# ("but do not show receipts", "not the latest one", "only if the records support it", "do not assume").
_EXCLUSION = re.compile(
    r"^\s*(?:but\s+)?(?:do not|don'?t|never|without|not the|not my|no need)\b|\bonly if\b|\bdo not assume\b"
    rf"|(?:{_deva('नका', 'नको')})\s*$|^\s*पण(?![{_D}]).*(?:नका|नको)|तरच|(?:{_deva('नाही')})\s*$"
    rf"|(?:{_deva('मत')})|न लगाएँ|न लगाएं|न लगाये|न करें|न दिखाएं|केवल तभी|(?:{_deva('नहीं')})\s*$|^\s*लेकिन(?![{_D}]).*(?:मत|नहीं)",
    re.IGNORECASE,
)
# Statements of fact lead into the next question ("I have paid some amount already. How much is still pending?").
_STATEMENT = re.compile(
    r"^\s*(?:i have|i've|i had|i already|i asked|i paid|i made|earlier i|i was told)\b"
    rf"|^\s*मी(?![{_D}]).*(?:आहे|आहेत|होते|होतो|होती|केले|केली|भरली|भरले)\s*$|^\s*मैंने(?![{_D}]).*(?:है|था|थी|थे)\s*$",
    re.IGNORECASE,
)
# Points back at what the previous question asked for ("its date", "their total", "download it", "तीच", "उसी").
_BACKREF = re.compile(
    r"\b(?:it|its|it's|them|their|theirs|that receipt|that letter|that one|that same|the same|same one|those)\b"
    "|" + _deva("त्या", "त्याची", "त्याचा", "तिची", "तिचा", "त्यांची", "त्यांचा", "त्यांच्या", "ती", "तीच", "तेच",
                "उसकी", "उसका", "उसे", "उसी", "उनका", "उनकी", "उन्हें", "वही", "इसकी", "इसका", "इसे"),
    re.IGNORECASE,
)
_DOWNLOAD = re.compile(r"\b(?:download|pdf|save|print)\b|डाउनलोड|पीडीएफ", re.IGNORECASE)
# "booking and payment information": the head noun of the second item belongs to the first too
_HEAD = re.compile(r"\b(information|info|details)\b|माहिती|तपशील|जानकारी|विवरण", re.IGNORECASE)


def _asks_own_question(text: str) -> bool:
    if not _ASKS.search(text):
        return False
    words = [w for w in re.findall(r"[A-Za-z\u0900-\u097F]+", text.lower()) if len(w) >= 3 and w not in _FILLER]
    return bool(words)


@dataclass
class Part:
    text: str
    intent: str
    start: int = 0
    end: int = 0
    own: bool = False  # not classified by the rules, but a question of its own (follow-up, or not answerable)
    followup: bool = False  # acts on what the previous question showed ("Can I download it?")
    spans: list = field(default_factory=list)
    extra: str = ""


_DOCUMENT_INTENTS = (I.DEMAND_PDF, I.RECEIPT_PDF)
_RECEIPT_FAMILY = (I.RECEIPTS, I.RECEIPT_LATEST, I.RECEIPT_COUNT, I.LAST_PAYMENT, I.RECEIPT_PDF, I.RECEIPT_TOTAL)


def _has_own_target(text: str) -> bool:
    """A date or a receipt / demand number of its own: "the letter of 5 Jan and the one of 8 Sep" are two requests."""
    return parse_date_query(text) is not None or bool(_OWN_REFERENCE.search(text))


def _pieces(message: str) -> list[tuple[int, int, str]]:
    """(start, end, kind of separator before it): sent / comma / conj / "" for the first."""
    spans, pos, kind = [], 0, ""
    for m in _SPLIT.finditer(message):
        if m.group("sent") is not None and "." in m.group("sent") and not re.search(r"[?;।!\n]", m.group("sent")):
            if _ABBREVIATION.search(message[:m.start()]):
                continue  # "receipt no. 277029", "Rs. 500"
        spans.append((pos, m.start(), kind))
        pos, kind = m.end(), m.lastgroup or ""
    spans.append((pos, len(message), kind))
    return [(a, b, k) for a, b, k in spans if message[a:b].strip(" ,.-")]


def _new(piece: str, intent: str, a: int, b: int, **kw: Any) -> Part:
    return Part(piece, intent, a, b, spans=[(a, b)], **kw)


_REASONING = re.compile(
    r"\b(why|explain|compare|difference|instead|closest|nearest|except|whether|which one|assume|incomplete|"
    r"calculate|reason)\b|का (?:नाही|नहीं)|क्यों|समजाव|समझा|तुलना|फरक|अंतर|जवळच|नज़दीक|नजदीक|अंदाज|अनुमान|अपूर्ण|अधूर",
    re.IGNORECASE,
)


def is_tricky(message: str) -> bool:
    """A message that needs reasoning rather than a lookup: conditions, exclusions, statements of fact, references
    back to an earlier part, three or more questions, comparisons / explanations, or a long message."""
    text = " ".join((message or "").split())
    pieces = [text[a:b] for a, b, _ in _pieces(text)]
    if any(_CONDITION.search(p) or _EXCLUSION.search(p) or _STATEMENT.search(p) for p in pieces):
        return True
    if len(pieces) > 1 and any(_BACKREF.search(p) for p in pieces[1:]):
        return True
    return len(pieces) >= 3 or len(text) > 140 or bool(_REASONING.search(text))


def split_questions(message: str) -> list[Part]:
    """The separate questions in a message, each with its rule-based intent. One item when there is one question."""
    message = message or ""
    pieces = _pieces(message)
    parts: list[Part] = []
    after_condition = False
    for n, (a, b, sep) in enumerate(pieces):
        piece = message[a:b]
        extra = ""
        nxt = pieces[n + 1] if n + 1 < len(pieces) else None
        if nxt and nxt[2] == "conj" and not _HEAD.search(piece) and len(piece.split()) <= 3:
            head = _HEAD.search(message[nxt[0]:nxt[1]])
            if head:
                extra = " " + head.group(0)  # "booking [information] and payment information"
        intent = I.detect_intent(piece + extra)
        prev = parts[-1] if parts else None

        def extend(part: Part) -> None:
            part.spans[-1] = (part.spans[-1][0], b)  # a continuation, joining words kept
            part.end = b

        if prev is not None and (after_condition or _CONDITION.search(piece) or _CONSEQUENT.search(piece)):
            after_condition = bool(_CONDITION.search(piece)) and not after_condition
            extend(prev)
            continue
        after_condition = False
        if _EXCLUSION.search(piece) and not _CONDITION.search(piece):
            if prev is not None:
                prev.end = b  # dropped from the question's words, which then only ask what was asked
            continue
        if _STATEMENT.search(piece) and not _ASKS.search(piece):
            parts.append(_new(piece, I.UNKNOWN, a, b))  # a lead-in: joins the next question
            continue
        if prev is not None and prev.intent == I.UNKNOWN and not prev.own:
            extend(prev)  # a lead-in ("please", "mala", a statement) joins the next question
            prev.intent, prev.extra = intent, extra
            prev.followup = bool(_BACKREF.search(piece) or I.detect_intent(piece) in _DOCUMENT_INTENTS)
            continue
        if prev is None:
            own = intent == I.UNKNOWN and _asks_own_question(piece) and not _CONDITION.search(piece)
            parts.append(_new(piece, intent, a, b, own=own, extra=extra))  # a leading "If ..." is a lead-in
            continue
        if _BACKREF.search(piece):
            if intent in _DOCUMENT_INTENTS or _DOWNLOAD.search(piece):
                pdf = I.RECEIPT_PDF if prev.intent in _RECEIPT_FAMILY else (
                    I.DEMAND_PDF if prev.intent in (I.DEMANDS, I.DEMAND_PDF) else intent)
                parts.append(_new(piece, pdf, a, b, followup=True))  # "Can I download it?"
            else:
                extend(prev)  # "Now tell me its date and amount", "and calculate their total"
            continue
        own = _has_own_target(piece) and _has_own_target(prev.text)
        own_question = intent == I.UNKNOWN and sep in ("sent", "comma") and _asks_own_question(piece)
        if intent == I.UNKNOWN and own and prev.intent in _DOCUMENT_INTENTS:
            parts.append(_new(piece, prev.intent, a, b))  # "... and the one dated 8 Sep 2022"
        elif own_question:
            parts.append(_new(piece, intent, a, b, own=True))  # "what is my parking number"
        elif intent == I.UNKNOWN or (intent == prev.intent and not own and not _asks_own_question(piece)):
            extend(prev)
        else:
            parts.append(_new(piece, intent, a, b, extra=extra))
    for part in parts:
        part.text = (" ".join(message[x:y].strip(" ,.-?;।") for x, y in part.spans) + part.extra).strip()
    parts = [p for p in parts if p.intent != I.UNKNOWN or p.own] or [_new(message, I.detect_intent(message), 0, len(message))]
    if len(parts) > 1:  # "Hello, what is my booking amount?": the greeting needs no answer of its own
        parts = [p for p in parts if p.intent not in (I.GREETING, I.THANKS)] or parts
    for part in parts:
        if not part.text:
            part.text = message[part.start:part.end].strip(" ,.-?;।")
    return parts[:MAX_PARTS]


# --- labels ----------------------------------------------------------------------------------------------

LABELS: dict[str, tuple[str, str, str]] = {
    "booking_amount": ("Booking amount", "बुकिंग रक्कम", "बुकिंग राशि"),
    "booking_breakup": ("Booking breakup", "बुकिंग रकमेचा तपशील", "बुकिंग राशि का विवरण"),
    "breakup_item": ("Charges", "शुल्क", "शुल्क"),
    "amount_paid": ("Amount paid", "भरलेली रक्कम", "भुगतान की गई राशि"),
    "receipt_total": ("Amount paid", "भरलेली रक्कम", "भुगतान की गई राशि"),
    "outstanding_balance": ("Outstanding amount", "थकबाकी रक्कम", "बकाया राशि"),
    "paid_percentage": ("Percentage paid", "भरलेली टक्केवारी", "भुगतान का प्रतिशत"),
    "compare_amounts": ("Comparison", "तुलना", "तुलना"),
    "demand_total": ("Demanded amount", "डिमांड रक्कम", "डिमांड राशि"),
    "schedule_calculation": ("Scheduled amount", "शेड्यूल रक्कम", "शेड्यूल राशि"),
    "percentage_calculation": ("Percentage calculation", "टक्केवारी गणना", "प्रतिशत गणना"),
    "calculation_details": ("Calculation details", "गणनेचा तपशील", "गणना का विवरण"),
    "last_payment": ("Last payment", "शेवटचे पेमेंट", "अंतिम भुगतान"),
    "first_payment": ("First payment", "पहिले पेमेंट", "पहला भुगतान"),
    "payments_made": ("Payments made", "केलेली पेमेंट्स", "किए गए भुगतान"),
    "receipt_query": ("Receipts", "पावत्या", "रसीदें"),
    "receipt_list": ("Receipts", "पावत्या", "रसीदें"),
    "receipts": ("Receipts", "पावत्या", "रसीदें"),
    "receipt_latest": ("Latest receipt", "नवीनतम पावती", "नवीनतम रसीद"),
    "receipt_count": ("Number of receipts", "पावत्यांची संख्या", "रसीदों की संख्या"),
    "receipt_pdf": ("Receipt PDF", "पावतीची पीडीएफ", "रसीद की पीडीएफ"),
    "demand_pdf": ("Demand letter", "डिमांड लेटर", "डिमांड लेटर"),
    "demands": ("Demand letters", "डिमांड लेटर्स", "डिमांड लेटर"),
    "payment_schedule": ("Payment schedule", "पेमेंट शेड्यूल", "भुगतान अनुसूची"),
    "installment_query": ("Installment", "हप्ता", "किस्त"),
    "next_due": ("Next payment due", "पुढील देय हप्ता", "अगली देय किस्त"),
    "property": ("Flat details", "फ्लॅटचा तपशील", "फ्लैट का विवरण"),
    "unit": ("Flat number", "फ्लॅट क्रमांक", "फ्लैट नंबर"),
    "booking_details": ("Booking details", "बुकिंगची माहिती", "बुकिंग की जानकारी"),
    "payment_information": ("Payment information", "पेमेंटची माहिती", "पेमेंट की जानकारी"),
    "demand_missing": ("Demand letter availability", "डिमांड लेटर्सची उपलब्धता", "डिमांड लेटर की उपलब्धता"),
    "receipt_largest": ("Highest-value receipt", "सर्वात जास्त रकमेची पावती", "सबसे अधिक राशि की रसीद"),
    "receipt_smallest": ("Lowest-value receipt", "सर्वात कमी रकमेची पावती", "सबसे कम राशि की रसीद"),
    "receipt_first": ("First receipt", "पहिली पावती", "पहली रसीद"),
    "receipt_all": ("All receipts", "सर्व पावत्या", "सभी रसीदें"),
    "booking_date": ("Booking date", "बुकिंग तारीख", "बुकिंग तिथि"),
    "building": ("Building", "इमारत", "बिल्डिंग"),
    "project": ("Project", "प्रकल्प", "प्रोजेक्ट"),
    "documents": ("Documents", "दस्तऐवज", "दस्तावेज़"),
    "maintenance": ("Maintenance", "देखभाल", "रखरखाव"),
    "support_tickets": ("Complaints", "तक्रारी", "शिकायतें"),
    "explain": ("Explanation", "स्पष्टीकरण", "स्पष्टीकरण"),
    "sensitive": ("Personal details", "वैयक्तिक माहिती", "व्यक्तिगत जानकारी"),
    "schedule_query": ("Installment", "हप्ता", "किस्त"),
    "breakup_calculation": ("Charges", "शुल्क", "शुल्क"),
    "property_field": ("Flat details", "फ्लॅटचा तपशील", "फ्लैट का विवरण"),
    "receipt_followup": ("Receipt", "पावती", "रसीद"),
    "installment_followup": ("Installment", "हप्ता", "किस्त"),
    "demand_followup": ("Demand letter", "डिमांड लेटर", "डिमांड लेटर"),
    "context_followup": ("Earlier answer", "मागील उत्तर", "पिछला उत्तर"),
}


# Which property field a rule-based "property" part asked for, so its label can say so.
_PROPERTY_FIELDS = (
    ("booking_date", re.compile(r"booking (date|kab|kadhi|chi tarikh)|date of booking|booked on|when did i book|"
                                r"बुकिंग (तारीख|तिथि|दिनांक|कधी|कब)|बुकिंगची तारीख", re.I)),
    ("unit", re.compile(r"(flat|unit|apartment) (no|number|num|kramank)|फ्लॅट क्रमांक|फ्लॅट नंबर|फ्लैट नंबर|युनिट", re.I)),
    ("building", re.compile(r"building|wing|इमारत|बिल्डिंग|विंग", re.I)),
    ("project", re.compile(r"project|प्रकल्प|प्रोजेक्ट|परियोजना", re.I)),
)


_PAYMENT_INFO = re.compile(r"payment (information|info|details|status|summary)|पेमेंटची माहिती|पेमेंट की जानकारी|"
                           r"पेमेंटचा तपशील|पेमेंट का विवरण|भुगतान की जानकारी", re.IGNORECASE)


_RECEIPT_LABELS = ("receipts", "receipt_query", "receipt_list", "receipt_latest")


def label_for(intent: Optional[str], text: str, lang: str) -> Optional[str]:
    if intent == "outstanding_balance" and _PAYMENT_INFO.search(text):
        return label("payment_information", lang)
    if intent in _RECEIPT_LABELS:
        from ai.query_engine import GENERAL_WORDS, SUPERLATIVES

        kind = next((name for name, rx in SUPERLATIVES if rx.search(text)), None)
        if kind in ("largest", "smallest", "first"):
            return label(f"receipt_{kind}", lang)
        if kind == "latest":
            return label("receipt_latest", lang)
        if GENERAL_WORDS.search(text):
            return label("receipt_all", lang)
    if intent in ("property", "property_field"):
        field = next((name for name, rx in _PROPERTY_FIELDS if rx.search(text)), None)
        if field:
            return label(field, lang)
    return label(intent, lang)


def label(intent: Optional[str], lang: str) -> Optional[str]:
    names = LABELS.get(intent or "")
    if not names:
        return None
    return names[{"en": 0, "mr": 1, "hi": 2}.get(lang, 0)]


NOT_AVAILABLE = ("Not available", "उपलब्ध नाही", "उपलब्ध नहीं")


def not_available_label(lang: str) -> str:
    return NOT_AVAILABLE[{"en": 0, "mr": 1, "hi": 2}.get(lang, 0)]


def not_answered(question: str, lang: str) -> str:
    q = question.strip()[:120]
    return {
        "en": f"I couldn't find this in your record: “{q}”. Please ask it on its own, or contact the CRM office.",
        "mr": f"याचे उत्तर तुमच्या रेकॉर्डमध्ये मिळाले नाही: “{q}”. कृपया हा प्रश्न वेगळा विचारा किंवा ग्राहक सेवा (सीआरएम) कार्यालयाशी संपर्क साधा.",
        "hi": f"इसका उत्तर आपके रिकॉर्ड में नहीं मिला: “{q}”। कृपया इसे अलग से पूछें या ग्राहक सेवा (सीआरएम) कार्यालय से संपर्क करें।",
    }.get(lang, "")


def combine_blocks(groups: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """The cards of every part, in order, each card once."""
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for blocks in groups:
        for b in blocks:
            key = json.dumps(b, sort_keys=True, ensure_ascii=False, default=str)
            if key not in seen:
                seen.add(key)
                out.append(b)
    return out


def combine_text(sections: list[tuple[Optional[str], str]]) -> str:
    """One paragraph per question, led by its label in bold. Equal labels are numbered."""
    counts: dict[str, int] = {}
    for name, _ in sections:
        if name:
            counts[name] = counts.get(name, 0) + 1
    seen: dict[str, int] = {}
    out = []
    for i, (name, text) in enumerate(sections, start=1):
        if name and counts[name] > 1:
            seen[name] = seen.get(name, 0) + 1
            name = f"{name} {seen[name]}"
        out.append(f"**{name or i}:** {text.strip()}")
    return "\n\n".join(out)
