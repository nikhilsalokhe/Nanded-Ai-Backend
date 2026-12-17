"""Conversation context: what the customer is talking about, and resolving "it", "this", "the second one".

After every answer the backend records an `active_context` from the cards it showed, e.g.

    {"entity_type": "receipt", "entity_id": "318984", "items": ["318984", "318901", ...], "intent": "..."}
    {"entity_type": "receipt_list", "items": ["318984", "318901", ...]}
    {"entity_type": "installment", "entity_id": 3}

A follow-up that points back ("Download it", "What is its date?", "Open the second one", "What about GST?")
is answered from that context, deterministically and only from the signed-in customer's record.
Messages that name their own subject (a receipt number, "latest receipt", ...) are left to the normal flow.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Optional

from ai import intents as I
from ai import query_engine
from services import document_service
from services.customer_service import load_record
from services.formatting import format_date, format_inr, ordinal, parse_date
from services.models import Receipt

Context = dict[str, Any]
_DEVA = "ऀ-ॿ"
_DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def _rx(*parts: str) -> re.Pattern[str]:
    return re.compile("|".join(parts), re.IGNORECASE)


def _deva(*words: str) -> str:
    return "|".join(rf"(?<![{_DEVA}]){w}(?![{_DEVA}])" for w in words)


def _t(lang: str, en: str, mr: str, hi: str) -> str:
    return {"en": en, "mr": mr, "hi": hi}.get(lang, en)


PRONOUN = _rx(
    r"\b(it|its|it's|this|that|this one|that one|the same( one)?|same one|them|these|those|all of them)\b",
    r"\b(tyachi|tichi|tyacha|ticha|yachi|hichi|iski|uski|iska|uska|isko|usko|ise|use|yeh|woh)\b",
    _deva("तीच", "तेच", "तोच", "त्याच", "वही", "वहीं", "उसी", "उन्हीं", "इसी",
          "त्या सर्व", "सगळ्या", "सर्व", "इन्हें", "उन्हें", "सभी", "ती", "ते", "तो", "हे", "ही", "हा", "त्या", "तिची", "त्याची", "त्याचा", "तिचा", "हीच", "हेच", "हिची",
          "ये", "यह", "वह", "वो", "इसे", "उसे", "इसकी", "उसकी", "इसका", "उसका", "इसको", "उसको", "इस", "उस"),
)
ELLIPTIC_START = _rx(r"^\s*(what about|how about|and|and the|aur|ani|ani tyacha)\b", rf"^\s*({_deva('आणि', 'और')})")

ORDINALS: list[tuple[int, re.Pattern[str]]] = [
    (1, _rx(r"\b(first|1st)\b", _deva("पहिली", "पहिला", "पहिले", "पहली", "पहला"))),
    (2, _rx(r"\b(second|2nd)\b", _deva("दुसरी", "दुसरा", "दुसरे", "दूसरी", "दूसरा", "दूसरे"))),
    (3, _rx(r"\b(third|3rd)\b", _deva("तिसरी", "तिसरा", "तिसरे", "तीसरी", "तीसरा", "तीसरे"))),
    (4, _rx(r"\b(fourth|4th)\b", _deva("चौथी", "चौथा", "चौथे"))),
    (5, _rx(r"\b(fifth|5th)\b", _deva("पाचवी", "पाचवा", "पांचवीं", "पांचवी", "पांचवा"))),
    (6, _rx(r"\b(sixth|6th)\b", _deva("सहावी", "सहावा", "छठी", "छठा"))),
    (7, _rx(r"\b(seventh|7th)\b", _deva("सातवी", "सातवा", "सातवीं", "सातवां"))),
    (8, _rx(r"\b(eighth|8th)\b", _deva("आठवी", "आठवा", "आठवीं", "आठवां"))),
    (9, _rx(r"\b(ninth|9th)\b", _deva("नववी", "नववा", "नौवीं", "नौवां"))),
    (10, _rx(r"\b(tenth|10th)\b", _deva("दहावी", "दहावा", "दसवीं", "दसवां"))),
    (-1, _rx(r"\blast( one)?\b", _deva("शेवटची", "शेवटचा", "आखिरी", "अंतिम"))),
]
# "that same receipt", "the receipt I asked about earlier", "तीच पावती", "वही रसीद"
SAME_REF = _rx(r"\b(same|that|the one i asked|asked (about )?earlier|mentioned)\b",
               _deva("तीच", "तेच", "तोच", "त्याच", "वही", "उसी", "याआधी", "आधी", "पहले"))
CAN_Q = _rx(r"\b(can i|could i|may i|is it|is that|is this|whether|available)\b", r"\b(shakto|shakte|sakta|sakti)\b",
            _deva("शकतो का", "शकते का", "शकेन का", "येईल का", "सकता", "सकती", "सकते", "उपलब्ध"))
PREVIOUS = _rx(r"\b(previous|prior|earlier|before that|one before)\b", _deva("मागची", "मागचा", "मागील", "आधीची", "पिछली", "पिछला", "पहले वाली"))
NEXT = _rx(r"\b(next|following|one after)\b", _deva("पुढची", "पुढचा", "पुढील", "अगली", "अगला", "बाद वाली"))
ONE_REF = _rx(r"\b(one|ones|item|entry)\b", _deva("वाली", "वाला", "वाले"))

DOWNLOAD = _rx(r"\b(download|pdf|save|print|copy|send( me)?|get (me )?(a |the )?file)\b",
               r"\b(dawnlod|download karo|pdf de|pdf dya)\b", _deva("डाउनलोड", "पीडीएफ", "प्रत", "कॉपी", "प्रिंट"))
OPEN = _rx(r"\b(open|show|view|display|details?|see)\b", r"\b(dakhva|dakhav|dikhao|dikhaiye|dikhaye)\b",
           _deva("दाखवा", "दाखव", "दिखाओ", "दिखाइए", "दिखाएं", "खोला", "खोलो", "तपशील", "विवरण"))
DATE_Q = _rx(r"\b(date|when|day|dated)\b", r"\b(tarikh|kadhi|kab)\b", _deva("तारीख", "दिनांक", "कधी", "कब", "तिथि"))
DUE_Q = _rx(r"\b(due|deadline|last date|pay by)\b", _deva("देय", "अंतिम तारीख", "ड्यू"))
AMOUNT_Q = _rx(r"\b(how much|amount|value|worth|total|rupees|rs\.?)\b", r"₹", r"\b(kiti|kitna|kitni|rakkam|rashi)\b",
               _deva("रक्कम", "किती", "कितना", "कितनी", "राशि", "रकम"))
GST_Q = _rx(r"\b(gst|tax)\b", _deva("जीएसटी", "कर"))
MODE_Q = _rx(r"\b(mode|method|how (did|was) (i|it) pa(y|id)|instrument|cheque|neft|rtgs|upi|card)\b",
             _deva("पद्धत", "माध्यम", "तरीका", "प्रकार"))
BANK_Q = _rx(r"\b(bank)\b", _deva("बँक", "बैंक"))
PURPOSE_Q = _rx(r"\b(for what|purpose|narration|description|what (was|is) it for|about what)\b",
                r"\b(kashasathi|kis liye|kisliye)\b", _deva("कशासाठी", "किसलिए", "किस लिए", "उद्देश"))
TDS_Q = _rx(r"\btds\b", _deva("टीडीएस"))
EXPLAIN_Q = _rx(r"\b(explain|meaning|what does|why|tell me (more )?about)\b", r"\b(samjav|samjha|matlab)\b",
                _deva("समजाव", "समझा", "अर्थ", "मतलब", "क्यों"))

# Questions that name their own subject; without a pronoun they are new questions, not follow-ups.
SELF_CONTAINED = {I.BOOKING_AMOUNT, I.BOOKING_DETAILS, I.DEMAND_MISSING, I.NO_FABRICATION, I.BALANCE, I.RECEIPT_TOTAL, I.LAST_PAYMENT, I.PAYMENTS_MADE, I.PROPERTY,
                  I.BREAKUP, I.SCHEDULE}

# Account-level figures: "and what about my outstanding amount?" asks for the figure, not for the item in context.
FINANCIAL_TOTALS = {I.BALANCE, I.RECEIPT_TOTAL, I.BOOKING_AMOUNT, I.PAID_PERCENT, I.DEMAND_TOTAL, I.COMPARE,
                    I.PERCENT_CALC, I.CALC_DETAILS, I.SCHEDULE_CALC}
SELF_CONTAINED = SELF_CONTAINED | {I.PAID_PERCENT, I.DEMAND_TOTAL, I.COMPARE, I.PERCENT_CALC, I.CALC_DETAILS, I.RECEIPTS}

RECEIPT_NOUN = query_engine.RECEIPT_WORDS
INSTALLMENT_NOUN = query_engine.INSTALLMENT_WORDS
DEMAND_NOUN = _rx(r"\bdemands?\b", r"\bdemand (note|letter|notice)s?\b", _deva("डिमांड", "मागणी", "मांग"))
EXPLICIT_RECEIPT = _rx(r"\b(latest|newest|recent|all|every|each|largest|smallest|biggest)\b",
                       _deva("सर्व", "सभी", "नवीन", "सबसे"))


@dataclass
class Resolution:
    answer: str
    blocks: list[dict[str, Any]]
    intent: str
    context: Optional[Context] = field(default=None)
    rewrite: Optional[str] = None  # hand a clarified question to the normal flow instead of answering here


# --- context from an answer ----------------------------------------------------------


def _receipts_newest_first() -> list[Receipt]:
    rs = list(enumerate(load_record().receipts))
    rs.sort(key=lambda p: (parse_date(p[1].receipt_date) or date.min, p[0]), reverse=True)
    return [r for _, r in rs]


def _all_receipt_ids() -> list[str]:
    return [r.receipt_number for r in _receipts_newest_first() if r.receipt_number]


def context_from_answer(intent: str, blocks: list[dict[str, Any]], previous: Optional[Context]) -> Optional[Context]:
    """The subject of an answer, read from the cards it shows. Answers without a subject keep the previous
    context only when they do not move to another topic (greetings, help, explanations).

    The last single receipt talked about is remembered across topics ("last_receipt"), so "that same receipt"
    still works after a question about something else."""
    ctx = _context_of(intent, blocks, previous)
    carried: dict[str, Any] = {}
    last = (previous or {}).get("last_receipt")
    if ctx and ctx.get("entity_type") == "receipt" and ctx.get("entity_id"):
        last = ctx["entity_id"]
    if last:
        carried["last_receipt"] = last
    # The last calculation shown, so "show me the calculation details" can recompute it from the record.
    calc = next((b["data"]["calc"] for b in reversed(blocks) if b.get("type") == "facts" and (b.get("data") or {}).get("calc")),
                (previous or {}).get("last_calc"))
    if calc:
        carried["last_calc"] = calc
    if ctx is not None:
        return {**ctx, **carried}
    return carried or None


def _context_of(intent: str, blocks: list[dict[str, Any]], previous: Optional[Context]) -> Optional[Context]:
    for block in blocks:
        kind, data = block.get("type"), block.get("data") or {}
        if kind == "receipt" and data.get("receipt_number"):
            return {"entity_type": "receipt", "entity_id": data["receipt_number"], "items": _all_receipt_ids(), "intent": intent}
        if kind == "receipts":
            items = [r["receipt_number"] for r in data.get("receipts", []) if r.get("receipt_number")]
            return {"entity_type": "receipt_list", "items": items, "intent": intent}
        if kind == "receipt_summary":
            return {"entity_type": "receipt_list", "items": _all_receipt_ids(), "intent": intent}
        if kind == "documents":
            items = data.get("items") or []
            kinds = {i.get("kind") for i in items}
            if len(kinds) == 1 and items:
                k = kinds.pop()
                ids = [i.get("number") if k == "receipt" else i.get("url", "").split("/")[-2] for i in items]
                if len(items) == 1:
                    return {"entity_type": k, "entity_id": ids[0],
                            "items": _all_receipt_ids() if k == "receipt" else ids, "intent": intent}
                return {"entity_type": f"{k}_list", "items": ids, "intent": intent}
        if kind == "facts" and data.get("ref"):
            ref = dict(data["ref"])
            ref["intent"] = intent
            return ref
        if kind == "payment_schedule":
            n = sum(1 for e in load_record().payment_schedules if e.is_installment)
            return {"entity_type": "installment_list", "items": list(range(1, n + 1)), "intent": intent}
    if intent in {"greeting", "thanks", "help", "unknown", "sensitive"}:
        return previous
    return None


# --- resolving a follow-up ------------------------------------------------------------


def _ordinal(q: str) -> Optional[int]:
    for n, pattern in ORDINALS:
        if pattern.search(q):
            return n
    return None


def _refers_back(q: str) -> bool:
    words = re.findall(rf"[\w{_DEVA}]+", q)
    return bool(PRONOUN.search(q) or ELLIPTIC_START.search(q) or len(words) <= 3)


def _other_subject(q: str, ctx_type: str) -> bool:
    """The message names a different kind of record than the one in context."""
    base = ctx_type.replace("_list", "")
    if base != "receipt" and RECEIPT_NOUN.search(q):
        return True
    if base != "installment" and INSTALLMENT_NOUN.search(q) and not GST_Q.search(q):
        return True
    if base != "demand" and DEMAND_NOUN.search(q):
        return True
    return False


def _pick_from_list(q: str, ctx: Context) -> Optional[tuple[Any, int]]:
    items = ctx.get("items") or []
    if not items:
        return None
    current = ctx.get("entity_id")
    if current in items and PREVIOUS.search(q):
        # The list is newest first, so "previous" (older) is the next index.
        i = items.index(current) + (1 if ctx["entity_type"].startswith("receipt") else -1)
        return (items[i], i) if 0 <= i < len(items) else None
    if current in items and NEXT.search(q):
        i = items.index(current) + (-1 if ctx["entity_type"].startswith("receipt") else 1)
        return (items[i], i) if 0 <= i < len(items) else None
    n = _ordinal(q)
    if n is None:
        return None
    i = len(items) - 1 if n == -1 else n - 1
    return (items[i], i) if 0 <= i < len(items) else None


def resolve(message: str, lang: str, ctx: Optional[Context]) -> Optional[Resolution]:
    q = message.translate(_DEVA_DIGITS)
    if (RECEIPT_NOUN.search(q) and SAME_REF.search(q) and not re.search(r"\b\d{5,}\b", q)
            and not EXPLICIT_RECEIPT.search(q) and _ordinal(q) is None):
        # "that same receipt" / "the receipt I asked about earlier": the last receipt talked about
        current = ctx if ctx and ctx.get("entity_type") == "receipt" else None
        last = (current or {}).get("entity_id") or (ctx or {}).get("last_receipt")
        if last:
            target = {**(ctx or {}), "entity_type": "receipt", "entity_id": last, "items": _all_receipt_ids()}
            return _receipt_followup(str(last), q, lang, target, default_open=True)
        if not ctx or not (ctx.get("entity_type") or "").startswith("receipt"):
            text = _t(lang, "I can't find a specific receipt earlier in this conversation. Tell me the receipt number or "
                      "date (or ask for \"my latest receipt\"), and I'll show it with its download button.",
                      "या संभाषणात आधी कोणत्या विशिष्ट पावतीबद्दल बोलणे झाले ते मला सापडत नाही. पावती क्रमांक किंवा तारीख सांगा "
                      "(किंवा \"माझी नवीनतम पावती\" असे विचारा), मी ती डाउनलोड बटणासह दाखवेन.",
                      "इस बातचीत में पहले किसी खास रसीद का ज़िक्र मुझे नहीं मिला। रसीद नंबर या तारीख बताइए "
                      "(या \"मेरी सबसे नई रसीद\" पूछें), मैं उसे डाउनलोड बटन के साथ दिखाऊँगा।")
            return Resolution(text, [], "context_followup", ctx)
    if not ctx or not ctx.get("entity_type"):
        return None
    etype = ctx["entity_type"]
    if _other_subject(q, etype):
        return None
    if re.search(r"\b\d{5,}\b", q):  # names its own receipt / demand number
        return None
    intent = I.detect_intent(q)
    if not PRONOUN.search(q) and not ELLIPTIC_START.search(q) and intent in SELF_CONTAINED:
        return None
    if not PRONOUN.search(q) and intent in FINANCIAL_TOTALS:  # "what about my outstanding amount?" is a new figure
        return None
    # "my next payment date" is a new question, not "the next item"; "its due date" still refers back.
    if intent == I.NEXT_DUE and not ONE_REF.search(q) and not PRONOUN.search(q):
        return None
    if RECEIPT_NOUN.search(q) and EXPLICIT_RECEIPT.search(q):  # "latest receipt", "all receipts"
        return None

    # "the second one", "the previous one", "the last one" — from the list (or neighbours) in context
    picked = None
    base_type = etype.replace("_list", "")
    same_noun = {"receipt": RECEIPT_NOUN, "installment": INSTALLMENT_NOUN, "demand": DEMAND_NOUN}.get(base_type)
    has_noun = bool(same_noun and same_noun.search(q))
    # "open the second one" refers to the list shown; "the third installment" names its own subject.
    ordinal_ref = _ordinal(q) is not None and (bool(ONE_REF.search(q)) or not has_noun)
    if ordinal_ref or PREVIOUS.search(q) or NEXT.search(q):
        picked = _pick_from_list(q, ctx)
        if picked is None and (ctx.get("items") or etype.endswith("_list")):
            n = len(ctx.get("items") or [])
            text = _t(lang, f"There are only {n} items in the list I showed. Which one do you mean?",
                      f"मी दाखवलेल्या यादीत फक्त {n} नोंदी आहेत. तुम्हाला कोणती हवी आहे?",
                      f"मैंने जो सूची दिखाई उसमें केवल {n} प्रविष्टियां हैं। आप कौन सी चाहते हैं?")
            return Resolution(text, [], "context_followup", ctx)

    if picked is not None:
        entity_id, _ = picked
        base = etype.replace("_list", "")
        target = {"entity_type": base, "entity_id": entity_id, "items": ctx.get("items"), "intent": "context_select"}
        return _answer_for(base, entity_id, q, lang, target, default_open=True)

    if etype.endswith("_list"):
        if DOWNLOAD.search(q) and _refers_back(q):
            return _download_list(etype.replace("_list", ""), ctx, lang)
        return None
    if not _refers_back(q):
        return None
    return _answer_for(etype, ctx.get("entity_id"), q, lang, ctx, default_open=bool(OPEN.search(q)))


def _answer_for(etype: str, entity_id: Any, q: str, lang: str, ctx: Context, default_open: bool) -> Optional[Resolution]:
    if etype == "receipt":
        return _receipt_followup(str(entity_id), q, lang, ctx, default_open)
    if etype == "installment":
        return _installment_followup(int(entity_id), q, lang, ctx, default_open)
    if etype == "demand":
        return _demand_followup(str(entity_id), q, lang, ctx, default_open)
    return None


# --- receipts ---------------------------------------------------------------------


def _receipt_followup(number: str, q: str, lang: str, ctx: Context, default_open: bool) -> Optional[Resolution]:
    r = document_service.get_receipt(number)
    if r is None:
        return None
    ctx = {**ctx, "entity_type": "receipt", "entity_id": number}
    date_txt = format_date(r.receipt_date, lang) or _t(lang, "not available", "उपलब्ध नाही", "उपलब्ध नहीं")
    amount = format_inr(r.amount)
    if DOWNLOAD.search(q):
        text = _t(lang, f"Here is receipt {number} ({amount}, {date_txt}). Tap the button to view or download it.",
                  f"पावती क्र. {number} ({amount}, {date_txt}) येथे आहे. पाहण्यासाठी किंवा डाउनलोडसाठी बटणावर टॅप करा.",
                  f"रसीद सं. {number} ({amount}, {date_txt}) यहां है। देखने या डाउनलोड करने के लिए बटन दबाएं।")
        if CAN_Q.search(q):  # "can I download it?" / "is it available for download?" — answer the question first
            text = _t(lang, "Yes, it is available for download. ", "हो, ती डाउनलोड करता येईल. ",
                      "हाँ, यह डाउनलोड के लिए उपलब्ध है। ") + text
        return Resolution(text, [{"type": "documents", "data": {"items": [document_service.receipt_download(r, lang)]}}],
                          "receipt_pdf", {**ctx, "intent": "receipt_pdf"})
    field_answers = [
        (TDS_Q, lambda: _t(lang, f"The TDS amount on receipt {number} is {format_inr(r.tds_amount or 0)}.",
                           f"पावती क्र. {number} वरील TDS रक्कम {format_inr(r.tds_amount or 0)} आहे.",
                           f"रसीद सं. {number} पर TDS राशि {format_inr(r.tds_amount or 0)} है।")),
        (DATE_Q, lambda: _t(lang, f"Receipt {number} is dated {date_txt}.",
                            f"पावती क्र. {number} ची तारीख {date_txt} आहे.", f"रसीद सं. {number} की तारीख {date_txt} है।")),
        (MODE_Q, lambda: _t(lang, f"Receipt {number} was paid by {r.payment_mode or 'a mode not recorded'}.",
                            f"पावती क्र. {number} चे पेमेंट {r.payment_mode or 'नोंद नसलेल्या पद्धतीने'} झाले.",
                            f"रसीद सं. {number} का भुगतान {r.payment_mode or 'अदर्ज माध्यम'} से हुआ।")),
        (BANK_Q, lambda: _t(lang, f"The bank on receipt {number} is {r.bank_name or 'not recorded'}.",
                            f"पावती क्र. {number} वरील बँक: {r.bank_name or 'नोंद नाही'}.",
                            f"रसीद सं. {number} पर बैंक: {r.bank_name or 'दर्ज नहीं'}।")),
        (PURPOSE_Q, lambda: _t(lang, f"Receipt {number} is recorded as: {r.narration or 'no description'}.",
                               f"पावती क्र. {number} चा तपशील: {r.narration or 'तपशील नाही'}.",
                               f"रसीद सं. {number} का विवरण: {r.narration or 'विवरण नहीं'}।")),
        (AMOUNT_Q, lambda: _t(lang, f"Receipt {number} is for {amount}.", f"पावती क्र. {number} ची रक्कम {amount} आहे.",
                              f"रसीद सं. {number} की राशि {amount} है।")),
    ]
    asked = [build() for pattern, build in field_answers if pattern.search(q)]  # "its date and amount": both
    if asked:
        return Resolution(" ".join(asked), [query_engine._receipt_card(r, lang)], "receipt_followup",
                          {**ctx, "intent": "receipt_followup"})
    if default_open or PRONOUN.search(q):
        text = _t(lang, f"Receipt {number}: {amount} on {date_txt} ({r.narration or '—'}).",
                  f"पावती क्र. {number}: {amount}, दिनांक {date_txt} ({r.narration or '—'}).",
                  f"रसीद सं. {number}: {amount}, दिनांक {date_txt} ({r.narration or '—'})।")
        return Resolution(text, [query_engine._receipt_card(r, lang)], "receipt_followup", {**ctx, "intent": "receipt_followup"})
    return None


def _download_list(kind: str, ctx: Context, lang: str) -> Optional[Resolution]:
    items = ctx.get("items") or []
    if kind == "receipt":
        found = [r for n in items if (r := document_service.get_receipt(str(n)))]
        downloads = [document_service.receipt_download(r, lang) for r in found]
    elif kind == "demand":
        notes = document_service.get_demand_notes()
        downloads = [document_service.demand_download(d, i, lang) for i, d in enumerate(notes)
                     if document_service.demand_key(d, i) in {str(x) for x in items}]
    else:
        return None
    if not downloads:
        return None
    text = _t(lang, f"Here are the {len(downloads)} documents from that list. Tap View PDF or Download on the one you need.",
              f"मागील यादीतील {len(downloads)} पीडीएफ येथे आहेत. हवी ती उघडण्यासाठी ‘पीडीएफ पहा’ किंवा जतन करण्यासाठी ‘पीडीएफ डाउनलोड करा’ वर टॅप करा.",
              f"पिछली सूची की {len(downloads)} पीडीएफ यहां हैं। जो चाहिए उस पर ‘पीडीएफ देखें’ या ‘पीडीएफ डाउनलोड करें’ दबाएं।")
    return Resolution(text, [{"type": "documents", "data": {"items": downloads}}], f"{kind}_pdf", ctx)


# --- installments ------------------------------------------------------------------


def _installment_followup(position: int, q: str, lang: str, ctx: Context, default_open: bool) -> Optional[Resolution]:
    installments = [e for e in load_record().payment_schedules if e.is_installment]
    if not 1 <= position <= len(installments):
        return None
    e = installments[position - 1]
    ctx = {**ctx, "entity_type": "installment", "entity_id": position}
    label = e.milestone or e.description or "—"
    card = query_engine._entry_answer(e, position, lang)[1]
    if DOWNLOAD.search(q):
        text = _t(lang, "There is no separate document for a schedule installment. If a demand note was raised for it, "
                        "ask \"show my demand notes\" to download it.",
                  "वेळापत्रकातील हप्त्यासाठी वेगळे कागदपत्र नसते. त्या हप्त्यासाठी डिमांड लेटर निघाले असल्यास \"माझी डिमांड लेटर दाखवा\" असे विचारा.",
                  "शेड्यूल की किस्त के लिए अलग दस्तावेज़ नहीं है। यदि इसका डिमांड लेटर बना है, तो \"मेरे डिमांड लेटर दिखाइए\" पूछें।")
        return Resolution(text, card, "installment_followup", ctx)
    if GST_Q.search(q):
        text = _t(lang, f"GST on installment #{position} ({label}) is {format_inr(e.gst)}.",
                  f"{ordinal(position, 'mr')} हप्ता ({label}) — त्यावरील जीएसटी {format_inr(e.gst)} आहे.",
                  f"{ordinal(position, 'hi')} किस्त ({label}) पर जीएसटी {format_inr(e.gst)} है।")
        return Resolution(text, card, "installment_followup", ctx)
    if DUE_Q.search(q) or DATE_Q.search(q):
        due = format_date(e.due_date, lang)
        sched = format_date(e.schedule_date, lang)
        na = _t(lang, "not available", "उपलब्ध नाही", "उपलब्ध नहीं")
        text = _t(lang, f"Installment #{position} ({label}): schedule date {sched or na}, due date {due or na}.",
                  f"{ordinal(position, 'mr')} हप्ता ({label}): वेळापत्रकातील तारीख {sched or na}, भरण्याची अंतिम तारीख {due or na}.",
                  f"{ordinal(position, 'hi')} किस्त ({label}): शेड्यूल तिथि {sched or na}, देय तिथि {due or na}।")
        return Resolution(text, card, "installment_followup", ctx)
    if AMOUNT_Q.search(q):
        text = _t(lang, f"Installment #{position} ({label}) is {format_inr(e.amount)} + GST {format_inr(e.gst)}.",
                  f"{ordinal(position, 'mr')} हप्ता ({label}): {format_inr(e.amount)} + जीएसटी {format_inr(e.gst)}.",
                  f"{ordinal(position, 'hi')} किस्त ({label}): {format_inr(e.amount)} + जीएसटी {format_inr(e.gst)}।")
        return Resolution(text, card, "installment_followup", ctx)
    if EXPLAIN_Q.search(q):  # let the normal explanation flow handle it, with this installment named
        return Resolution("", [], "installment_followup", ctx, rewrite=f"Explain installment {position}")
    if default_open or PRONOUN.search(q):
        text, blocks = query_engine._entry_answer(e, position, lang)
        return Resolution(text, blocks, "installment_followup", ctx)
    return None


# --- demands -----------------------------------------------------------------------


def _demand_followup(key: str, q: str, lang: str, ctx: Context, default_open: bool) -> Optional[Resolution]:
    notes = document_service.get_demand_notes()
    found = next(((i, d) for i, d in enumerate(notes) if document_service.demand_key(d, i) == key), None)
    if found is None:
        return None
    i, d = found
    figures = document_service.demand_figures(d)
    block = [{"type": "documents", "data": {"items": [document_service.demand_download(d, i, lang)]}}]
    ctx = {**ctx, "entity_type": "demand", "entity_id": key}
    total = format_inr(figures["total_payable"])
    if DOWNLOAD.search(q):
        text = _t(lang, f"Here is demand note {d.ref_no or key}. Tap the button to view or download it.",
                  f"डिमांड लेटर {d.ref_no or key} येथे आहे. पाहण्यासाठी किंवा डाउनलोडसाठी बटणावर टॅप करा.",
                  f"डिमांड लेटर {d.ref_no or key} यहां है। देखने या डाउनलोड करने के लिए बटन दबाएं।")
        return Resolution(text, block, "demand_pdf", ctx)
    if DUE_Q.search(q):
        due = format_date(d.due_date, lang) or _t(lang, "not available", "उपलब्ध नाही", "उपलब्ध नहीं")
        text = _t(lang, f"The due date on demand note {d.ref_no or key} is {due}.",
                  f"डिमांड लेटर {d.ref_no or key} ची देय तारीख {due} आहे.",
                  f"डिमांड लेटर {d.ref_no or key} की देय तिथि {due} है।")
        return Resolution(text, block, "demand_followup", ctx)
    if DATE_Q.search(q):
        dd = format_date(d.demand_date, lang) or "—"
        text = _t(lang, f"Demand note {d.ref_no or key} is dated {dd}.", f"डिमांड लेटर {d.ref_no or key} ची तारीख {dd} आहे.",
                  f"डिमांड लेटर {d.ref_no or key} की तारीख {dd} है।")
        return Resolution(text, block, "demand_followup", ctx)
    if GST_Q.search(q):
        text = _t(lang, f"GST on demand note {d.ref_no or key} is {format_inr(figures['tax'])}.",
                  f"डिमांड लेटर {d.ref_no or key} वरील GST {format_inr(figures['tax'])} आहे.",
                  f"डिमांड लेटर {d.ref_no or key} पर GST {format_inr(figures['tax'])} है।")
        return Resolution(text, block, "demand_followup", ctx)
    if AMOUNT_Q.search(q) or default_open or PRONOUN.search(q):
        text = _t(lang, f"Demand note {d.ref_no or key} ({d.milestone or '—'}): {format_inr(figures['basic_cost'])} + GST "
                        f"{format_inr(figures['tax'])} = {total}.",
                  f"डिमांड लेटर {d.ref_no or key} ({d.milestone or '—'}): {format_inr(figures['basic_cost'])} + GST "
                  f"{format_inr(figures['tax'])} = {total}.",
                  f"डिमांड लेटर {d.ref_no or key} ({d.milestone or '—'}): {format_inr(figures['basic_cost'])} + GST "
                  f"{format_inr(figures['tax'])} = {total}।")
        return Resolution(text, block, "demand_followup", ctx)
    return None
