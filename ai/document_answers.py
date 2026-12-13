"""Answers for "give me the PDF of my receipt / demand note" requests.

The reply carries a `documents` block: one download button per PDF the customer can get.
"""
from __future__ import annotations

import re
from datetime import date
from typing import Any

from ai import intents as I
from services import document_service
from services.customer_service import load_record
from services.formatting import parse_date

Answer = tuple[str, list[dict[str, Any]]]

_DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_TOKEN = re.compile(r"[A-Za-z0-9/-]+")
_LATEST = re.compile(
    r"\b(latest|last|recent|newest|new)\b|\bshevat|\baa?khi?ri\b|शेवटची|नवीन|आखिरी|अंतिम|ताज़ा|ताजा|नई|नया",
    re.IGNORECASE,
)
_ALL = re.compile(r"\b(all|every|each)\b|\bsagl|\bsab(hi)?\b|सर्व|सगळ्या|सभी|सब", re.IGNORECASE)
_NTH = re.compile(r"\b(?:demand\s*(?:note|letter|notice)?|dn)\s*(?:no\.?|number|#)?\s*-?\s*(\d{1,3})\b", re.IGNORECASE)


def _t(lang: str, en: str, mr: str, hi: str) -> str:
    return {"en": en, "mr": mr, "hi": hi}.get(lang, en)


def _tokens(message: str) -> set[str]:
    return {tok.strip("/-") for tok in _TOKEN.findall(message.translate(_DEVA_DIGITS))}


def _block(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"type": "documents", "data": {"items": items}}]


def receipt_pdf_answer(message: str, lang: str) -> Answer:
    receipts = list(load_record().receipts)
    if not receipts:
        text = _t(
            lang,
            "There are no receipts in your record yet, so there is no receipt PDF to download.",
            "तुमच्या रेकॉर्डमध्ये अद्याप कोणतीही पावती नाही, त्यामुळे डाउनलोडसाठी पावतीची PDF उपलब्ध नाही.",
            "आपके रिकॉर्ड में अभी कोई रसीद नहीं है, इसलिए डाउनलोड के लिए रसीद की PDF उपलब्ध नहीं है।",
        )
        return text, [{"type": "notice", "data": {"tone": "info", "text": text}}]

    newest_first = sorted(
        enumerate(receipts), key=lambda p: (parse_date(p[1].receipt_date) or date.min, p[0]), reverse=True
    )
    ordered = [r for _, r in newest_first]
    tokens = _tokens(message)
    picked = [r for r in ordered if r.receipt_number and r.receipt_number in tokens]

    if picked:
        r = picked[0]
        text = _t(
            lang,
            f"Here is the PDF of receipt {r.receipt_number}. Tap the button to download it.",
            f"पावती क्र. {r.receipt_number} ची PDF तयार आहे. डाउनलोड करण्यासाठी बटणावर टॅप करा.",
            f"रसीद सं. {r.receipt_number} की PDF तैयार है। डाउनलोड करने के लिए बटन दबाएं।",
        )
        return text, _block([document_service.receipt_download(r, lang)])

    numbers_asked = [tok for tok in tokens if tok.isdigit() and len(tok) >= 5]
    if numbers_asked:
        text = _t(
            lang,
            f"I couldn't find receipt {numbers_asked[0]} in your record. Here are the receipts I can give you as PDF.",
            f"तुमच्या रेकॉर्डमध्ये पावती क्र. {numbers_asked[0]} सापडली नाही. खालील पावत्यांची PDF उपलब्ध आहे.",
            f"आपके रिकॉर्ड में रसीद सं. {numbers_asked[0]} नहीं मिली। नीचे दी गई रसीदों की PDF उपलब्ध है।",
        )
        return text, _block([document_service.receipt_download(r, lang) for r in ordered])

    if len(ordered) == 1 or (_LATEST.search(message) and not _ALL.search(message)):
        r = ordered[0]
        text = _t(
            lang,
            f"Here is the PDF of your latest receipt, {r.receipt_number}. Tap the button to download it.",
            f"तुमच्या सर्वात नवीन पावतीची (क्र. {r.receipt_number}) PDF तयार आहे. डाउनलोड करण्यासाठी बटणावर टॅप करा.",
            f"आपकी सबसे नई रसीद (सं. {r.receipt_number}) की PDF तैयार है। डाउनलोड करने के लिए बटन दबाएं।",
        )
        return text, _block([document_service.receipt_download(r, lang)])

    n = len(ordered)
    text = _t(
        lang,
        f"You have {n} receipts. Pick the one you want and tap Download PDF. "
        "You can also ask for one directly, e.g. \"PDF of receipt "
        f"{ordered[0].receipt_number}\".",
        f"तुमच्या {n} पावत्या आहेत. हवी असलेली पावती निवडा आणि Download PDF वर टॅप करा.",
        f"आपकी {n} रसीदें हैं। जो रसीद चाहिए उसे चुनें और Download PDF दबाएं।",
    )
    return text, _block([document_service.receipt_download(r, lang) for r in ordered])


def demand_pdf_answer(message: str, lang: str) -> Answer:
    notes = document_service.get_demand_notes()
    if not notes:
        text = _t(
            lang,
            "There are no demand notes in your record yet, so there is no demand PDF to download. "
            "Please contact the CRM office for a copy.",
            "तुमच्या रेकॉर्डमध्ये अद्याप कोणतीही डिमांड नोट नाही, त्यामुळे डाउनलोडसाठी डिमांड PDF उपलब्ध नाही. "
            "प्रतीसाठी कृपया CRM कार्यालयाशी संपर्क साधा.",
            "आपके रिकॉर्ड में अभी कोई डिमांड नोट नहीं है, इसलिए डाउनलोड के लिए डिमांड PDF उपलब्ध नहीं है। "
            "प्रति के लिए कृपया CRM कार्यालय से संपर्क करें।",
        )
        return text, [{"type": "notice", "data": {"tone": "info", "text": text}}]

    indexed = list(enumerate(notes))
    tokens = _tokens(message)
    picked = [(i, d) for i, d in indexed if d.ref_no and d.ref_no in tokens]
    if not picked:
        nth = _NTH.search(message.translate(_DEVA_DIGITS))
        if nth:
            picked = [(i, d) for i, d in indexed if (d.demand_number or str(i + 1)) == nth.group(1)]
    if not picked and (len(notes) == 1 or (_LATEST.search(message) and not _ALL.search(message))):
        picked = [max(indexed, key=lambda p: (parse_date(p[1].demand_date) or date.min, p[0]))]

    if picked:
        i, d = picked[0]
        label = d.demand_number or str(i + 1)
        text = _t(
            lang,
            f"Here is the PDF of Demand Note {label}. Tap the button to download it.",
            f"डिमांड नोट {label} ची PDF तयार आहे. डाउनलोड करण्यासाठी बटणावर टॅप करा.",
            f"डिमांड नोट {label} की PDF तैयार है। डाउनलोड करने के लिए बटन दबाएं।",
        )
        return _with_sample_note([d], text, lang), _block([document_service.demand_download(d, i, lang)])

    n = len(notes)
    text = _t(
        lang,
        f"You have {n} demand notes. Pick the one you want and tap Download PDF.",
        f"तुमच्या {n} डिमांड नोट्स आहेत. हवी असलेली निवडा आणि Download PDF वर टॅप करा.",
        f"आपके {n} डिमांड नोट हैं। जो चाहिए उसे चुनें और Download PDF दबाएं।",
    )
    return _with_sample_note(notes, text, lang), _block(
        [document_service.demand_download(d, i, lang) for i, d in indexed]
    )


def _with_sample_note(notes, text: str, lang: str) -> str:
    from ai.responses import SAMPLE_DEMAND_NOTE

    if any(d.sample_data for d in notes):
        return f"{text} {SAMPLE_DEMAND_NOTE.get(lang, SAMPLE_DEMAND_NOTE['en'])}"
    return text


BUILDERS = {I.RECEIPT_PDF: receipt_pdf_answer, I.DEMAND_PDF: demand_pdf_answer}
