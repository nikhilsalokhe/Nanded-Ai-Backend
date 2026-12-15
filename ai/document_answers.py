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
from services.date_query import DateQuery, parse_date_query
from services.formatting import format_date, format_inr, parse_date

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


def receipt_pdf_answer(message: str, lang: str, rewrite: str = "") -> Answer:
    message = f"{message} {rewrite}".strip()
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
        f"तुमच्या {n} पावत्या आहेत. हवी ती पावती निवडा आणि ‘पीडीएफ डाउनलोड करा’ वर टॅप करा.",
        f"आपकी {n} रसीदें हैं। जो रसीद चाहिए उसे चुनें और ‘पीडीएफ डाउनलोड करें’ दबाएं।",
    )
    return text, _block([document_service.receipt_download(r, lang) for r in ordered])


def demand_pdf_answer(message: str, lang: str, rewrite: str = "") -> Answer:
    """A demand letter PDF. ``rewrite`` is the model's English restatement of the question: it may add a date or a
    stage resolved from the conversation, but a date the customer typed always wins over it."""
    notes = document_service.get_demand_notes()
    if not notes:
        text = _t(
            lang,
            "There are no demand notes in your record yet, so there is no demand PDF to download. "
            "Please contact the CRM office for a copy.",
            "तुमच्या रेकॉर्डमध्ये अजून एकही डिमांड लेटर नाही, त्यामुळे डाउनलोडसाठी पीडीएफ उपलब्ध नाही. "
            "प्रतीसाठी कृपया ग्राहक सेवा (सीआरएम) कार्यालयाशी संपर्क साधा.",
            "आपके रिकॉर्ड में अभी कोई डिमांड लेटर नहीं है, इसलिए डाउनलोड के लिए डिमांड PDF उपलब्ध नहीं है। "
            "प्रति के लिए कृपया ग्राहक सेवा (सीआरएम) कार्यालय से संपर्क करें।",
        )
        return text, [{"type": "notice", "data": {"tone": "info", "text": text}}]

    indexed = list(enumerate(notes))
    asked_date = parse_date_query(message) or parse_date_query(rewrite)
    message = f"{message} {rewrite}".strip()
    if asked_date is not None:
        return _demand_by_date(indexed, asked_date, message, lang)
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
            f"डिमांड लेटर {label} ची पीडीएफ तयार आहे. डाउनलोड करण्यासाठी बटणावर टॅप करा.",
            f"डिमांड लेटर {label} की PDF तैयार है। डाउनलोड करने के लिए बटन दबाएं।",
        )
        return _with_sample_note([d], text, lang), _block([document_service.demand_download(d, i, lang)])

    n = len(notes)
    text = _t(
        lang,
        f"You have {n} demand notes. Pick the one you want and tap Download PDF.",
        f"तुमची {n} डिमांड लेटर आहेत. हवे ते लेटर निवडा आणि ‘पीडीएफ डाउनलोड करा’ वर टॅप करा.",
        f"आपके {n} डिमांड लेटर हैं। जो चाहिए उसे चुनें और ‘पीडीएफ डाउनलोड करें’ दबाएं।",
    )
    return _with_sample_note(notes, text, lang), _block(
        [document_service.demand_download(d, i, lang) for i, d in indexed]
    )


# --- demand letters by date -------------------------------------------------------------------------

_SLAB_NO = re.compile(r"(\d{1,2})\s*(?:st|nd|rd|th|वा|वी|वां|वे|ला|ली|री|रा)?\s*(?:slab|स्लॅब|स्लैब)", re.I)
_STOP_WORDS = {
    "completion", "building", "which", "said", "apartment", "unit", "located", "with", "the", "demand", "letter",
    "note", "notice", "dated", "date", "give", "show", "want", "download", "please", "from", "pahije", "dakhva",
    "पूर्ण", "झाल्यावर", "होने", "पूरा", "पर", "डिमांड", "लेटर", "नोट", "पत्र", "मागणी", "मला", "माझे", "माझी", "दाखवा",
    "पाहिजे", "द्या", "मेरा", "मेरी", "दिखाओ", "चाहिए",
}
_WORD = re.compile(r"[A-Za-z\u0900-\u097F]+")


def _words(text: str) -> set[str]:
    return {w.lower() for w in _WORD.findall(text) if len(w) >= 3 and w.lower() not in _STOP_WORDS}


def _narrow(candidates: list[tuple[int, Any]], message: str) -> list[tuple[int, Any]]:
    """Several letters on one date (one per installment): keep the ones whose stage the customer named."""
    from services import localize

    slab = _SLAB_NO.search(message.translate(_DEVA_DIGITS))
    if slab:
        n = slab.group(1)
        hit = [(i, d) for i, d in candidates if re.search(rf"\b{n}(?:st|nd|rd|th)\s+slab", d.milestone or "", re.I)]
        return hit or candidates
    asked = _words(message)
    scored = []
    for i, d in candidates:
        text = d.milestone or ""
        names = " ".join(filter(None, [text, localize.translate_known(text, "mr"), localize.translate_known(text, "hi")]))
        # Marathi / Hindi add suffixes to the word ("लिफ्टचे", "slabchi"), so a word matches by its start.
        hits = sum(1 for w in _words(names) if any(a.startswith(w) or (len(a) >= 4 and w.startswith(a)) for a in asked))
        scored.append((hits, (i, d)))
    best = max(score for score, _ in scored)
    return [c for score, c in scored if score == best] if best > 0 else candidates


_CLOSEST = re.compile(
    r"\b(closest|nearest|near(by)?|next available|nearby)\b|जवळ|नज़दीक|नजदीक|करीब|जवळपास", re.IGNORECASE)


def _closest(indexed: list[tuple[int, Any]], asked: DateQuery) -> list[tuple[int, Any]]:
    """The dated letter(s) nearest the asked day / month / year (both neighbours when equally near)."""
    import calendar
    from datetime import date as _date

    start = _date(asked.year, asked.month or 1, asked.day or 1)
    end = _date(asked.year, asked.month or 12,
                asked.day or calendar.monthrange(asked.year, asked.month or 12)[1])
    dist = []
    for i, d in indexed:
        p = parse_date(d.demand_date)
        if p is not None:
            dist.append(((start - p).days if p < start else (p - end).days, i, d))
    if not dist:
        return []
    best = min(x[0] for x in dist)
    return [(i, d) for gap, i, d in dist if gap == best]


def _demand_by_date(indexed: list[tuple[int, Any]], asked: DateQuery, message: str, lang: str) -> Answer:
    period = asked.describe(lang)
    on_date = [(i, d) for i, d in indexed if asked.matches(parse_date(d.demand_date))]
    if not on_date:
        dated = sorted({p for _, d in indexed if (p := parse_date(d.demand_date))})
        undated = sum(1 for _, d in indexed if parse_date(d.demand_date) is None)
        dates = ", ".join(format_date(p.isoformat(), lang) or "" for p in dated)
        if asked.kind == "day":
            text = _t(lang, f"I couldn't find a demand letter dated {period} in your record.",
                      f"तुमच्या रेकॉर्डमध्ये {period} या तारखेचे डिमांड लेटर सापडले नाही.",
                      f"आपके रिकॉर्ड में {period} का कोई डिमांड लेटर नहीं मिला।")
        else:
            text = _t(lang, f"I couldn't find a demand letter from {period} in your record.",
                      f"तुमच्या रेकॉर्डमध्ये {period} मधील डिमांड लेटर सापडले नाही.",
                      f"आपके रिकॉर्ड में {period} का कोई डिमांड लेटर नहीं मिला।")
        if dates:
            text += " " + _t(lang, f"Your demand letters are dated: {dates}.",
                             f"तुमची डिमांड लेटर्स या तारखांची आहेत: {dates}.",
                             f"आपके डिमांड लेटर इन तारीखों के हैं: {dates}।")
        near = _closest(indexed, asked) if asked.year else []
        want_near = bool(_CLOSEST.search(message))
        if near:
            names = _t(lang, " and ", " आणि ", " और ").join(
                format_date(d.demand_date, lang) + (f" ({d.milestone})" if d.milestone else "") for _, d in near)
            text += " " + (_t(lang, f"The closest available is the letter dated {names} — tap View PDF to open it.",
                               f"सर्वात जवळच्या तारखेचे उपलब्ध लेटर: {names} — उघडण्यासाठी 'PDF पहा' वर टॅप करा.",
                               f"सबसे नज़दीकी उपलब्ध लेटर: {names} — खोलने के लिए 'PDF देखें' दबाएं।") if want_near else
                           _t(lang, f"The closest date available is {names}.",
                              f"सर्वात जवळची उपलब्ध तारीख: {names}.",
                              f"सबसे नज़दीकी उपलब्ध तारीख: {names}।"))
        if undated:
            text += " " + _t(
                lang,
                f"{undated} demand letter(s) in your record have no date recorded, so they can't be found by date; "
                "ask for \"all my demand letters\" to see them.",
                f"{undated} डिमांड लेटर्सवर तारीख नोंदवलेली नाही, त्यामुळे ती तारखेने शोधता येत नाहीत; ती पाहण्यासाठी "
                "\"माझी सर्व डिमांड लेटर्स दाखवा\" असे विचारा.",
                f"{undated} डिमांड लेटर पर तारीख दर्ज नहीं है, इसलिए वे तारीख से नहीं मिलते; उन्हें देखने के लिए "
                "\"मेरे सभी डिमांड लेटर दिखाओ\" पूछें।",
            )
        blocks = [{"type": "notice", "data": {"tone": "info", "text": text}}]
        if near and want_near:  # asked for the nearest one: show it, clearly labelled as another date
            blocks += _block([document_service.demand_download(d, i, lang) for i, d in near])
        return text, blocks

    tokens = _tokens(message)
    by_ref = [(i, d) for i, d in on_date if d.ref_no and d.ref_no in tokens]
    picked = by_ref or (_narrow(on_date, message) if len(on_date) > 1 else on_date)

    if len(picked) == 1:
        i, d = picked[0]
        when = format_date(d.demand_date, lang)
        stage = f" — {d.milestone}" if d.milestone else ""
        text = _t(
            lang,
            f"Here is your demand letter dated {when}{stage}. Tap View PDF to open it or Download PDF to save it.",
            f"हे तुमचे {when} तारखेचे डिमांड लेटर आहे{stage}. उघडण्यासाठी 'PDF पहा' किंवा जतन करण्यासाठी 'PDF डाउनलोड करा' वर टॅप करा.",
            f"यह आपका {when} का डिमांड लेटर है{stage}। खोलने के लिए 'PDF देखें' या सहेजने के लिए 'PDF डाउनलोड करें' दबाएं।",
        )
        return _with_sample_note([d], text, lang), _block([document_service.demand_download(d, i, lang)])

    n = len(picked)
    if asked.kind == "day":
        text = _t(
            lang,
            f"There are {n} demand letters dated {period}, one for each installment demanded that day. Choose the one "
            "you want, or tell me the stage (for example \"the 9th slab one\").",
            f"{period} या तारखेची {n} डिमांड लेटर्स आहेत — त्या दिवशी मागणी केलेल्या प्रत्येक हप्त्यासाठी एक. हवे असलेले "
            "निवडा, किंवा टप्पा सांगा (उदा. \"9व्या स्लॅबचे\").",
            f"{period} के {n} डिमांड लेटर हैं — उस दिन मांगी गई हर किस्त के लिए एक। जो चाहिए उसे चुनें, या चरण बताएं "
            "(जैसे \"9वें स्लैब वाला\")।",
        )
    else:
        text = _t(
            lang,
            f"You have {n} demand letters from {period}. Choose the one you want to view or download.",
            f"{period} मधील तुमची {n} डिमांड लेटर्स खाली आहेत. पाहण्यासाठी किंवा डाउनलोडसाठी हवे ते निवडा.",
            f"{period} के आपके {n} डिमांड लेटर नीचे हैं। देखने या डाउनलोड के लिए जो चाहिए उसे चुनें।",
        )
    return _with_sample_note([d for _, d in picked], text, lang), _block(
        [document_service.demand_download(d, i, lang) for i, d in picked]
    )


def _with_sample_note(notes, text: str, lang: str) -> str:
    from ai.responses import SAMPLE_DEMAND_NOTE

    if any(d.sample_data for d in notes):
        return f"{text} {SAMPLE_DEMAND_NOTE.get(lang, SAMPLE_DEMAND_NOTE['en'])}"
    return text


BUILDERS = {I.RECEIPT_PDF: receipt_pdf_answer, I.DEMAND_PDF: demand_pdf_answer}
