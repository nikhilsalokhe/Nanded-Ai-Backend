"""Readable Marathi / Hindi: translate the English that comes from the customer record.

The customer database stores charge names, payment milestones, payment modes, receipt notes, bank names and
document titles in English ("On completion of Plinth of the building...", "Stamp-duty", "Cheque", "Advance").
Customers who read Marathi or Hindi often cannot read those words, so every answer and card in those languages
passes through ``localize_result``:

1. Known record vocabulary is translated deterministically (glossary + milestone patterns below).
2. Remaining free text (receipt notes, bank names, document titles) is translated by the hosted model in one
   batched call, accepted only when the translation keeps every number and contains no English words, and cached.
   If the model is unavailable the original text is kept — never dropped, never guessed.
3. Common English terms in the answer text (GST, PDF, TDS, ...) are written in Devanagari.

Numbers, amounts, dates, receipt numbers, links and ids are never changed.
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Awaitable, Callable, Optional

from ai.llm_client import LLMUnavailable
from services.customer_service import load_record
from services.formatting import slab_ordinal

log = logging.getLogger("nanded.localize")

LANGS = ("mr", "hi")
Completion = Callable[..., Awaitable[str]]

# --- glossary: normalised English -> (Marathi, Hindi) ---------------------------------------------

CHARGES: dict[str, tuple[str, str]] = {
    "agreement value": ("करार मूल्य", "एग्रीमेंट मूल्य"),
    "registration charges": ("नोंदणी शुल्क", "रजिस्ट्रेशन शुल्क"),
    "registration": ("नोंदणी शुल्क", "रजिस्ट्रेशन शुल्क"),
    "one time maintenance": ("एकरकमी देखभाल शुल्क", "एकमुश्त रखरखाव शुल्क"),
    "stamp duty": ("मुद्रांक शुल्क", "स्टाम्प ड्यूटी"),
    "business support services": ("व्यवसाय सहाय्य सेवा शुल्क", "व्यवसाय सहायता सेवा शुल्क"),
    "infrastructure cost": ("पायाभूत सुविधा खर्च", "बुनियादी ढांचा लागत"),
    "club membership": ("क्लब सदस्यत्व शुल्क", "क्लब सदस्यता शुल्क"),
    "bank charges": ("बँक शुल्क", "बैंक शुल्क"),
    "extra amenity": ("अतिरिक्त सुविधा शुल्क", "अतिरिक्त सुविधा शुल्क"),
    "other charges": ("इतर शुल्क", "अन्य शुल्क"),
    "for formation and registration of the bungalow owners co-operative society": (
        "बंगला मालक सहकारी संस्थेची स्थापना व नोंदणी", "बंगला मालिक सहकारी समिति का गठन और पंजीकरण"),
    "for share money, application entrance fee of the bungalow owners co-operative society": (
        "बंगला मालक सहकारी संस्थेचे शेअर भांडवल व प्रवेश शुल्क", "बंगला मालिक सहकारी समिति की शेयर राशि और प्रवेश शुल्क"),
    "for formation and registration of the co-operative housing society/federation apex body": (
        "सहकारी गृहनिर्माण संस्था / फेडरेशनची स्थापना व नोंदणी", "सहकारी आवास समिति / फेडरेशन का गठन और पंजीकरण"),
    "for share money, application entrance fee of the co-operative housing society/federation apex body": (
        "सहकारी गृहनिर्माण संस्था / फेडरेशनचे शेअर भांडवल व प्रवेश शुल्क", "सहकारी आवास समिति / फेडरेशन की शेयर राशि और प्रवेश शुल्क"),
}
_LEGAL_COSTS = re.compile(r"^for proportionate share of legal costs")
_LEGAL_COSTS_T = ("सहकारी संस्था स्थापनेच्या कायदेशीर खर्चाचा प्रमाणशीर हिस्सा", "सहकारी समिति गठन के कानूनी खर्च का आनुपातिक हिस्सा")

MODES: dict[str, tuple[str, str]] = {
    "cheque": ("चेक", "चेक"),
    "check": ("चेक", "चेक"),
    "neft": ("एनईएफटी", "एनईएफटी"),
    "rtgs": ("आरटीजीएस", "आरटीजीएस"),
    "imps": ("आयएमपीएस", "आईएमपीएस"),
    "upi": ("यूपीआय", "यूपीआई"),
    "online": ("ऑनलाइन", "ऑनलाइन"),
    "demand draft": ("डिमांड ड्राफ्ट", "डिमांड ड्राफ्ट"),
    "dd": ("डिमांड ड्राफ्ट", "डिमांड ड्राफ्ट"),
    "card payment": ("कार्ड पेमेंट", "कार्ड भुगतान"),
    "card": ("कार्ड", "कार्ड"),
    "cash": ("रोख", "नकद"),
    "jv": ("समायोजन नोंद", "समायोजन प्रविष्टि"),
}

NOTES: dict[str, tuple[str, str]] = {
    "advance": ("आगाऊ रक्कम", "अग्रिम राशि"),
    "adavance": ("आगाऊ रक्कम", "अग्रिम राशि"),
    "advance towards plot": ("प्लॉटसाठी आगाऊ रक्कम", "प्लॉट के लिए अग्रिम राशि"),
    "advance for plot": ("प्लॉटसाठी आगाऊ रक्कम", "प्लॉट के लिए अग्रिम राशि"),
    "flat": ("फ्लॅट", "फ्लैट"),
    "plinth": ("प्लिंथ", "प्लिंथ"),
    "pinth": ("प्लिंथ", "प्लिंथ"),  # a common misspelling in receipt notes
    "pre execution": ("करारापूर्वी", "एग्रीमेंट से पहले"),
    "pre-execution": ("करारापूर्वी", "एग्रीमेंट से पहले"),
    "post execution": ("करारानंतर", "एग्रीमेंट के बाद"),
    "post-execution": ("करारानंतर", "एग्रीमेंट के बाद"),
    "lift wells part": ("लिफ्ट वेलचा भाग", "लिफ्ट वेल का हिस्सा"),
    "part of lift wells": ("लिफ्ट वेलचा भाग", "लिफ्ट वेल का हिस्सा"),
    "lift wells": ("लिफ्ट वेल", "लिफ्ट वेल"),
    "possession": ("ताबा", "कब्ज़ा"),
    "picket fence": ("कुंपण", "बाड़"),
    "stamp duty & registration charges": ("मुद्रांक शुल्क व नोंदणी शुल्क", "स्टाम्प ड्यूटी और रजिस्ट्रेशन शुल्क"),
    "stamp duty and registration charges": ("मुद्रांक शुल्क व नोंदणी शुल्क", "स्टाम्प ड्यूटी और रजिस्ट्रेशन शुल्क"),
    "stamp duty & registration charges received": ("मुद्रांक शुल्क व नोंदणी शुल्क मिळाले", "स्टाम्प ड्यूटी और रजिस्ट्रेशन शुल्क प्राप्त"),
    "stamp duty & registration charges recieved": ("मुद्रांक शुल्क व नोंदणी शुल्क मिळाले", "स्टाम्प ड्यूटी और रजिस्ट्रेशन शुल्क प्राप्त"),
    "stamp duty and reg charges": ("मुद्रांक शुल्क व नोंदणी शुल्क", "स्टाम्प ड्यूटी और रजिस्ट्रेशन शुल्क"),
    "s duty & reg charges": ("मुद्रांक शुल्क व नोंदणी शुल्क", "स्टाम्प ड्यूटी और रजिस्ट्रेशन शुल्क"),
    "tds adj": ("टीडीएस समायोजन", "टीडीएस समायोजन"),
    "before execution": ("करारापूर्वी", "एग्रीमेंट से पहले"),
    "after execution": ("करारानंतर", "एग्रीमेंट के बाद"),
    "before & after execution of agreement": ("करारापूर्वी व करारानंतर", "एग्रीमेंट से पहले और बाद"),
    "before and after execution of agreement": ("करारापूर्वी व करारानंतर", "एग्रीमेंट से पहले और बाद"),
    "stamp duty and registration charges received": ("मुद्रांक शुल्क व नोंदणी शुल्क (जमा)", "स्टाम्प ड्यूटी और रजिस्ट्रेशन शुल्क (प्राप्त)"),
    "stamp duty and registration charges recieved": ("मुद्रांक शुल्क व नोंदणी शुल्क (जमा)", "स्टाम्प ड्यूटी और रजिस्ट्रेशन शुल्क (प्राप्त)"),
    "stamp duty and registration charges": ("मुद्रांक शुल्क व नोंदणी शुल्क", "स्टाम्प ड्यूटी और रजिस्ट्रेशन शुल्क"),
    "at the time of poss & otm": ("ताबा देताना व एकरकमी देखभाल शुल्क", "कब्ज़ा सौंपते समय और एकमुश्त रखरखाव शुल्क"),
    "at the time of possession & otm": ("ताबा देताना व एकरकमी देखभाल शुल्क", "कब्ज़ा सौंपते समय और एकमुश्त रखरखाव शुल्क"),
    "tds adjustment": ("टीडीएस समायोजन", "टीडीएस समायोजन"),
}

# Payment milestones ("On completion of ...").
STAGES: list[tuple[re.Pattern[str], tuple[str, str]]] = [
    (re.compile(r"^booking ?/ ?application$"), ("बुकिंग / अर्ज करताना", "बुकिंग / आवेदन के समय")),
    (re.compile(r"^before execution of (the )?agreement \(booking amount\)$"),
     ("करार होण्यापूर्वी (बुकिंग रक्कम)", "एग्रीमेंट से पहले (बुकिंग राशि)")),
    (re.compile(r"^before execution of (the )?agreement$"), ("करार होण्यापूर्वी", "एग्रीमेंट से पहले")),
    (re.compile(r"^after execution of (the )?agreement$"), ("करार झाल्यानंतर", "एग्रीमेंट के बाद")),
    (re.compile(r"^against and at the time of handing over (of )?(the )?possession"), ("ताबा देताना", "कब्ज़ा सौंपते समय")),
    (re.compile(r"^on receipt of occupation certificate$"),
     ("भोगवटा प्रमाणपत्र मिळाल्यावर", "अधिभोग प्रमाणपत्र मिलने पर")),
]
WORKS: list[tuple[re.Pattern[str], tuple[str, str]]] = [
    (re.compile(r"^plinth$"), ("प्लिंथ", "प्लिंथ")),
    (re.compile(r"^sanitary fittings?$"), ("सॅनिटरी फिटिंग्ज", "सैनिटरी फिटिंग")),
    (re.compile(r"^lift wells?$"), ("लिफ्ट वेल", "लिफ्ट वेल")),
    (re.compile(r"^lifts?$"), ("लिफ्ट", "लिफ्ट")),
    (re.compile(r"^doors?$"), ("दरवाजे", "दरवाज़े")),
    (re.compile(r"^windows?$"), ("खिडक्या", "खिड़कियां")),
    (re.compile(r"^walls?$"), ("भिंती", "दीवारें")),
    (re.compile(r"^internal plaster$"), ("अंतर्गत प्लास्टर", "अंदरूनी प्लास्टर")),
    (re.compile(r"^external plaster$"), ("बाह्य प्लास्टर", "बाहरी प्लास्टर")),
    (re.compile(r"^elevation$"), ("एलिव्हेशन", "एलिवेशन")),
    (re.compile(r"^sanitary$"), ("सॅनिटरी फिटिंग्ज", "सैनिटरी फिटिंग")),
    (re.compile(r"^staircase lobby$"), ("जिना व लॉबी", "सीढ़ी और लॉबी")),
    (re.compile(r"^ent(e)?rance lobby$"), ("प्रवेश लॉबी", "प्रवेश लॉबी")),
    (re.compile(r"^water ?pumps?$"), ("पाण्याचा पंप", "पानी का पंप")),
    (re.compile(r"^doors and windows$"), ("दरवाजे व खिडक्या", "दरवाज़े और खिड़कियां")),
    (re.compile(r"^picket fence ?/ ?gate$"), ("कुंपण / गेट", "बाड़ / गेट")),
    (re.compile(r"^water ?/ ?drainage connection$"), ("पाणी / ड्रेनेज जोडणी", "पानी / ड्रेनेज कनेक्शन")),
    (re.compile(r"^walls, internal plaster, floorings?$"),
     ("भिंती, अंतर्गत प्लास्टर व फ्लोअरिंग", "दीवारें, अंदरूनी प्लास्टर और फ़्लोरिंग")),
    (re.compile(r"^staircases, lobbies( upto the floor level)?$"),
     ("जिने व मजल्यापर्यंतच्या लॉबी", "सीढ़ियां और मंज़िल तक की लॉबी")),
    (re.compile(r"^external plumbing$"), ("बाह्य प्लंबिंग", "बाहरी प्लंबिंग")),
    (re.compile(r"^external plaster, elevation, terraces with waterproofing,?$"),
     ("बाह्य प्लास्टर, एलिव्हेशन व वॉटरप्रूफिंगसह टेरेस", "बाहरी प्लास्टर, एलिवेशन और वॉटरप्रूफ़िंग सहित छतें")),
    (re.compile(r"^water pumps, electrical fittings, electro-mechanical$"),
     ("पाण्याचे पंप, विद्युत फिटिंग्ज व इलेक्ट्रो-मेकॅनिकल कामे", "पानी के पंप, बिजली फिटिंग और इलेक्ट्रो-मैकेनिकल काम")),
    (re.compile(r"^environment requirements$"), ("पर्यावरणविषयक आवश्यकता", "पर्यावरण संबंधी आवश्यकताएं")),
    (re.compile(r"^entrance lobby/?s?, plinth protection,?$"),
     ("प्रवेश लॉबी व प्लिंथ संरक्षण", "प्रवेश लॉबी और प्लिंथ सुरक्षा")),
]
_SLAB = re.compile(r"^(\d{1,2})(?:st|nd|rd|th)? slab$")
_COMPLETION = re.compile(
    r"^on completion of (?:the )?(.+?)"
    r"(?: of the building(?: in which the said apartment unit is located)?| of the said (?:apartment unit|plot)"
    r"| of the unit| upto the floor level of the (?:said apartment )?unit)?$"
)

# Bank names and branches, word by word (used only when every word is known): English word -> (Marathi, Hindi).
BANK_WORDS: dict[str, tuple[str, str]] = {
    "bank": ("बँक", "बैंक"), "of": ("ऑफ", "ऑफ"), "india": ("इंडिया", "इंडिया"), "state": ("स्टेट", "स्टेट"),
    "stat": ("स्टेट", "स्टेट"), "sbi": ("एसबीआय", "एसबीआई"), "hdfc": ("एचडीएफसी", "एचडीएफसी"),
    "icici": ("आयसीआयसीआय", "आईसीआईसीआई"), "idbi": ("आयडीबीआय", "आईडीबीआई"), "idfc": ("आयडीएफसी", "आईडीएफसी"),
    "first": ("फर्स्ट", "फर्स्ट"), "axis": ("ॲक्सिस", "एक्सिस"), "kotak": ("कोटक", "कोटक"), "mahindra": ("महिंद्रा", "महिंद्रा"),
    "punjab": ("पंजाब", "पंजाब"), "national": ("नॅशनल", "नेशनल"), "union": ("युनियन", "यूनियन"), "baroda": ("बडोदा", "बड़ौदा"),
    "maharashtra": ("महाराष्ट्र", "महाराष्ट्र"), "maharshtra": ("महाराष्ट्र", "महाराष्ट्र"), "canara": ("कॅनरा", "केनरा"),
    "cosmos": ("कॉसमॉस", "कॉसमॉस"), "indian": ("इंडियन", "इंडियन"), "overseas": ("ओव्हरसीज", "ओवरसीज़"),
    "central": ("सेंट्रल", "सेंट्रल"), "yes": ("येस", "यस"), "saraswat": ("सारस्वत", "सारस्वत"), "janata": ("जनता", "जनता"),
    "sahakari": ("सहकारी", "सहकारी"), "co-operative": ("सहकारी", "सहकारी"), "cooperative": ("सहकारी", "सहकारी"),
    "urban": ("अर्बन", "अर्बन"), "ltd": ("लिमिटेड", "लिमिटेड"), "limited": ("लिमिटेड", "लिमिटेड"),
    "branch": ("शाखा", "शाखा"), "road": ("रोड", "रोड"), "city": ("सिटी", "सिटी"), "new": ("न्यू", "न्यू"),
    "esbtr": ("ई-एसबीटीआर", "ई-एसबीटीआर"), "sbtr": ("एसबीटीआर", "एसबीटीआर"), "imps": ("आयएमपीएस", "आईएमपीएस"),
    "pune": ("पुणे", "पुणे"), "mumbai": ("मुंबई", "मुंबई"), "delhi": ("दिल्ली", "दिल्ली"), "satara": ("सातारा", "सतारा"),
    "nanded": ("नांदेड", "नांदेड़"), "sinhagad": ("सिंहगड", "सिंहगढ़"), "dhayri": ("धायरी", "धायरी"), "dhayari": ("धायरी", "धायरी"),
    "aundh": ("औंध", "औंध"), "hinjewadi": ("हिंजवडी", "हिंजवडी"), "chinchwad": ("चिंचवड", "चिंचवड"), "latur": ("लातूर", "लातूर"),
    "jalna": ("जालना", "जालना"), "phaltan": ("फलटण", "फलटण"), "chakan": ("चाकण", "चाकण"), "karvenagar": ("कर्वेनगर", "कर्वेनगर"),
    "magarpatta": ("मगरपट्टा", "मगरपट्टा"), "mulshi": ("मुळशी", "मुलशी"), "shirwal": ("शिरवळ", "शिरवल"), "phata": ("फाटा", "फाटा"),
    "kothrud": ("कोथरूड", "कोथरूड"), "warje": ("वारजे", "वारजे"), "camp": ("कॅम्प", "कैंप"), "test": ("टेस्ट", "टेस्ट"),
    "other": ("इतर", "अन्य"),
}
_BANKISH = re.compile(r"\b(bank|sbi|sbtr|esbtr|imps|hdfc|icici)\b", re.I)


def _bank_name(text: str, lang: str) -> Optional[str]:
    if not _BANKISH.search(text):
        return None
    tokens = re.split(r"(\s+|[,;/]|\s-\s)", text.strip(" ."))
    out = []
    for tok in tokens:
        key = tok.lower().strip(".").replace("e-sbtr", "esbtr")
        if not key or not re.search(r"[a-z]", key):
            out.append(tok)
            continue
        parts = key.split("-") if key not in BANK_WORDS else [key]
        if not all(p in BANK_WORDS for p in parts if p):
            return None
        out.append("-".join(_pick(BANK_WORDS[p], lang) for p in parts if p))
    return re.sub(r"\s+", " ", "".join(out)).strip()


# English words in answer text -> Devanagari (word boundaries; Latin-only tokens).
TERMS: list[tuple[re.Pattern[str], tuple[str, str]]] = [
    (re.compile(r"\bGoods (and|&) Services Tax\b", re.I), ("वस्तू व सेवा कर", "वस्तु एवं सेवा कर")),
    (re.compile(r"\bTax Deducted at Source\b", re.I), ("उद्गम कर कपात", "स्रोत पर कर कटौती")),
    (re.compile(r"\bView PDF\b"), ("पीडीएफ पहा", "पीडीएफ देखें")),
    (re.compile(r"\bDownload PDF\b"), ("पीडीएफ डाउनलोड", "पीडीएफ डाउनलोड")),
    (re.compile(r"\bDownload\b"), ("डाउनलोड", "डाउनलोड")),
    (re.compile(r"\bPDF\b"), ("पीडीएफ", "पीडीएफ")),
    (re.compile(r"\bGST\b", re.I), ("जीएसटी", "जीएसटी")),
    (re.compile(r"\bCRM office\b", re.I), ("ग्राहक सेवा (सीआरएम) कार्यालय", "ग्राहक सेवा (सीआरएम) कार्यालय")),
    (re.compile(r"\bCRM\b"), ("सीआरएम", "सीआरएम")),
    (re.compile(r"\bOTM\b"), ("ओटीएम", "ओटीएम")),
    (re.compile(r"\bTDS ADJ\b", re.I), ("टीडीएस समायोजन", "टीडीएस समायोजन")),
    (re.compile(r"\bTDS\b"), ("टीडीएस", "टीडीएस")),
    (re.compile(r"\bOTP\b"), ("ओटीपी", "ओटीपी")),
    (re.compile(r"\bNEFT\b"), ("एनईएफटी", "एनईएफटी")),
    (re.compile(r"\bRTGS\b"), ("आरटीजीएस", "आरटीजीएस")),
    (re.compile(r"\bUPI\b"), ("यूपीआय", "यूपीआई")),
    (re.compile(r"\bAI\b"), ("एआय", "एआई")),
]

# Block fields that are identifiers, links or machine values: never translated.
_SKIP_KEYS = {
    "url", "filename", "number", "ref_no", "receipt_number", "kind", "entity_type", "entity_id", "ref", "type", "tone",
    "op", "amount", "gst", "total", "intent", "total_label", "file_id", "unit_name", "building_name", "project_name",
    "floor_name", "wing_name", "customer_name",
}
_LATIN_WORD = re.compile(r"[A-Za-z]{2,}")
_DIGITS = re.compile(r"\d+")
_cache: dict[tuple[str, str], str] = {}
_failed: set[tuple[str, str]] = set()
_CACHE_LIMIT = 5000


def _norm(text: str) -> str:
    t = " ".join(text.lower().split()).strip(" .")
    t = t.replace("co- operative", "co-operative").replace("membeship", "membership").replace("stamp-duty", "stamp duty")
    t = t.replace("reg.", "reg").replace("s. duty", "s duty").replace("registartion", "registration")
    return t


def _pick(pair: tuple[str, str], lang: str) -> str:
    return pair[0] if lang == "mr" else pair[1]


def _stage(t: str, lang: str) -> Optional[str]:
    for pattern, pair in STAGES:
        if pattern.search(t):
            return _pick(pair, lang)
    t = re.sub(r"^towards (?:the )?completion of ", "on completion of ", t)
    m = _COMPLETION.match(t)
    if not m:
        return None
    work = m.group(1).strip(" ,")
    name = _work(work, lang) or _works(work, lang)
    if name is None:
        return None
    return f"{name} पूर्ण झाल्यावर" if lang == "mr" else f"{name} पूरा होने पर"


def _work(work: str, lang: str) -> Optional[str]:
    slab = _SLAB.match(work)
    if slab:
        return f"{slab_ordinal(int(slab.group(1)), lang)} {'स्लॅब' if lang == 'mr' else 'स्लैब'}"
    return next((_pick(pair, lang) for p, pair in WORKS if p.match(work)), None)


def _works(work: str, lang: str) -> Optional[str]:
    """"11th & 14th slab", "18th slab & completion of walls & internal plaster", "Doors & Window, External plaster,
    ..., part payment of waterpump": every piece translated, or None."""
    pieces = [p.strip(" .") for p in re.split(r"\s*,\s*|\s+&\s+|\s+and\s+", work) if p.strip(" .")]
    if len(pieces) < 2:
        return None
    out = []
    for i, piece in enumerate(pieces):
        piece = re.sub(r"^(?:on )?completion of (?:the )?", "", piece)
        part = re.match(r"^part payment of (.+)$", piece)
        if part:
            piece = part.group(1)
        if re.fullmatch(r"\d{1,2}(?:st|nd|rd|th)?", piece) and i + 1 < len(pieces) and pieces[i + 1].endswith("slab"):
            piece += " slab"  # "11th & 14th slab"
        name = _work(piece, lang)
        if name is None:
            return None
        out.append(f"{name} ({'अंशतः' if lang == 'mr' else 'आंशिक'})" if part else name)
    joiner = " व " if lang == "mr" else " और "
    return ", ".join(out[:-1]) + joiner + out[-1]


_LIST_NOTE = re.compile(r"^(.+?)\s*\((.+)\)$")
_LIST_SPLIT = re.compile(r"\s*,\s*|\s+and\s+|\s*&\s*")


def _list_item(item: str, lang: str) -> Optional[str]:
    slab = _SLAB.match(item)
    if slab:
        return f"{slab_ordinal(int(slab.group(1)), lang)} {'स्लॅब' if lang == 'mr' else 'स्लैब'}"
    return translate_known(item, lang)


def _translate_list(t: str, lang: str) -> Optional[str]:
    """"Flat (Pre execution, Post execution, Pinth, 1st slab, 3rd slab and Lift wells part)": the head and every
    item translated one by one, or None when any item is unknown (then the model translates it)."""
    m = _LIST_NOTE.match(t)
    head, body = (m.group(1), m.group(2)) if m else (None, t)
    items = [i.strip(" .") for i in _LIST_SPLIT.split(body) if i.strip(" .")]
    if len(items) < 2:
        return None
    done = [_list_item(i, lang) for i in items]
    if any(d is None for d in done):
        return None
    joiner = " आणि " if lang == "mr" else " और "
    listed = ", ".join(done[:-1]) + joiner + done[-1]  # type: ignore[arg-type]
    if head is None:
        return listed
    head_t = translate_known(head, lang)
    return f"{head_t} ({listed})" if head_t else None


def translate_known(text: str, lang: str) -> Optional[str]:
    """Deterministic translation of record vocabulary, or None when the text is not known."""
    if lang not in LANGS or not text or not _LATIN_WORD.search(text):
        return None
    t = _norm(text)
    gst = re.match(r"^gst on (.+)$", t)
    if gst:
        inner = translate_known(gst.group(1), lang)
        if inner:
            return f"जीएसटी ({inner})"
        return None
    for table in (CHARGES, MODES, NOTES):
        if t in table:
            return _pick(table[t], lang)
    if _LEGAL_COSTS.match(t):
        return _pick(_LEGAL_COSTS_T, lang)
    stage = _stage(t, lang)
    if stage:
        return stage
    bank = _bank_name(re.sub(r"^e[\s-]+sbtr$", "esbtr", text.strip(), flags=re.I), lang)
    if bank:
        return bank
    listed = _translate_list(t, lang)
    if listed:
        return listed
    # "On Completion of 5th Slab" style receipt notes, "Part Payment of 1st Slab", "14th slab payment"
    m = re.match(r"^(?:part payment of|part of|part) (.+)$", t)
    if m:
        inner = translate_known(m.group(1), lang) or _stage(f"on completion of {m.group(1)}", lang)
        if inner:
            return f"{inner} — अंशतः भरणा" if lang == "mr" else f"{inner} — आंशिक भुगतान"
    return None


def _terms(text: str, lang: str) -> str:
    for pattern, pair in TERMS:
        text = pattern.sub(_pick(pair, lang), text)
    return text


def _record_strings() -> list[str]:
    """English text from the signed-in customer's record that can appear in answers and cards."""
    rec = load_record()
    found: set[str] = set()
    found.update(i.particular for i in rec.booking_amount_breakup)
    for e in rec.payment_schedules:
        found.update(x for x in (e.description, e.milestone) if x)
    for r in rec.receipts:
        found.update(x for x in (r.payment_mode, r.narration, r.bank_name) if x)
    for d in rec.demands:
        found.update(str(d.get(k)) for k in ("milestone", "particulars") if d.get(k))
    for doc in rec.customer_documents:
        if doc.get("title"):
            found.add(str(doc["title"]))
    return [s for s in found if s and _LATIN_WORD.search(s)]


def _walk_strings(value: Any, out: list[str], key: Optional[str] = None) -> None:
    if key in _SKIP_KEYS:
        return
    if isinstance(value, dict):
        for k, v in value.items():
            _walk_strings(v, out, k)
    elif isinstance(value, list):
        for v in value:
            _walk_strings(v, out, key)
    elif isinstance(value, str):
        out.append(value)


def _apply(value: Any, fn: Callable[[str], str], key: Optional[str] = None) -> Any:
    if key in _SKIP_KEYS:
        return value
    if isinstance(value, dict):
        return {k: _apply(v, fn, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_apply(v, fn, key) for v in value]
    if isinstance(value, str):
        return fn(value)
    return value


def _is_code(text: str) -> bool:
    """Reference numbers and codes (e.g. a UTR stored in the bank field) are identifiers, not words."""
    t = text.strip()
    return " " not in t and bool(re.search(r"\d", t)) and len(t) >= 6


def _valid_translation(source: str, translated: str) -> bool:
    if not translated or _LATIN_WORD.search(translated):
        return False
    return sorted(_DIGITS.findall(source)) == sorted(_DIGITS.findall(translated))


async def _translate_free_text(texts: list[str], lang: str, complete: Optional[Completion]) -> None:
    """Fill the cache for texts the glossary does not know, with one model call. Failures keep the English."""
    todo = [t for t in dict.fromkeys(texts) if (t, lang) not in _cache and (t, lang) not in _failed and not _is_code(t)][:60]
    if not todo or complete is None:
        return
    language = "Marathi" if lang == "mr" else "Hindi"
    system = (
        f"Translate each short real-estate text (payment notes, bank names, document titles) into simple {language} "
        "in Devanagari script, as a customer-support executive in Pune would write it. Write English technical words "
        "and names in Devanagari letters (e.g. slab -> स्लॅब, Kotak Mahindra Bank -> कोटक महिंद्रा बँक). Keep every "
        "number exactly (digits 0-9). Do not add anything. Return JSON: {\"translations\": [...]} in the same order."
    )
    try:
        raw = await complete(
            [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(todo, ensure_ascii=False)}],
            max_tokens=1500, json_mode=True,
        )
        out = json.loads(re.search(r"\{.*\}", raw, re.S).group(0)).get("translations")  # type: ignore[union-attr]
    except LLMUnavailable:
        return  # try again on a later answer
    except (ValueError, AttributeError, TypeError):
        out = None
    if not isinstance(out, list) or len(out) != len(todo):
        out = [""] * len(todo)
    if len(_cache) > _CACHE_LIMIT or len(_failed) > _CACHE_LIMIT:
        _cache.clear()
        _failed.clear()
    for src, dst in zip(todo, out):
        dst = _terms(" ".join(str(dst).split()), lang)  # abbreviations the model leaves in English (GST, OTM)
        if _valid_translation(src, dst):
            _cache[(src, lang)] = dst
        else:
            _failed.add((src, lang))  # keep the original text; do not ask again for it


async def localize_result(answer: str, blocks: list[dict[str, Any]], lang: str, romanized: bool,
                          complete: Optional[Completion] = None) -> tuple[str, list[dict[str, Any]]]:
    """Answer text and cards with the record's English rendered in Marathi / Hindi (Devanagari)."""
    if lang not in LANGS or romanized:
        return answer, blocks

    # Record values that occur in this answer or its cards.
    shown: list[str] = [answer]
    _walk_strings(blocks, shown)
    blob = "\n".join(shown)
    present = sorted({s for s in _record_strings() if s in blob}, key=len, reverse=True)

    mapping: dict[str, str] = {}
    unknown: list[str] = []
    for s in present:
        known = translate_known(s, lang)
        if known:
            mapping[s] = known
        else:
            unknown.append(s)
    if unknown:
        await _translate_free_text(unknown, lang, complete)
        for s in unknown:
            if (s, lang) in _cache:
                mapping[s] = _cache[(s, lang)]

    def convert(text: str) -> str:
        for src in present:  # longest first, so a charge name is not split by a shorter one inside it
            dst = mapping.get(src)
            if dst and src in text:
                text = re.sub(rf"(?<![A-Za-z]){re.escape(src)}(?![A-Za-z])", lambda _m, d=dst: d, text)
        return _terms(text, lang)

    return convert(answer), _apply(blocks, convert)
