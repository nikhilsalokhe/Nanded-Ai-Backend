"""Deterministic, verified answers built directly from your account record.

Each builder returns (answer_text, blocks). Blocks are structured data the
frontend renders as cards/tables. Texts exist in English, Marathi and Hindi.
"""
from __future__ import annotations

from typing import Any, Callable

from ai import intents as I
from services import customer_service, payment_service, receipt_service

Blocks = list[dict[str, Any]]
Answer = tuple[str, Blocks]

OFFICIAL_STATEMENT = {
    "en": "Please refer to the official customer statement.",
    "mr": "कृपया अधिकृत ग्राहक स्टेटमेंट पहा.",
    "hi": "कृपया आधिकारिक ग्राहक स्टेटमेंट देखें।",
}


def _t(lang: str, en: str, mr: str, hi: str) -> str:
    return {"en": en, "mr": mr, "hi": hi}.get(lang, en)


def _notice(text: str, tone: str = "info") -> dict[str, Any]:
    return {"type": "notice", "data": {"tone": tone, "text": text}}


# --- builders -----------------------------------------------------------------


def property_answer(lang: str) -> Answer:
    c = customer_service.get_customer_details(lang)
    project, building, unit = c["project_name"] or "—", c["building_name"] or "—", c["unit_name"] or "—"
    booked = c["booking_date"]
    text = _t(
        lang,
        f"Your project is {project}, Building {building}, Unit {unit}."
        + (f" The booking date in your record is {booked}." if booked else ""),
        f"तुमचा प्रकल्प {project} आहे — इमारत {building}, युनिट {unit}."
        + (f" तुमच्या रेकॉर्डमधील बुकिंग तारीख {booked} आहे." if booked else ""),
        f"आपका प्रोजेक्ट {project} है — बिल्डिंग {building}, यूनिट {unit}।"
        + (f" आपके रिकॉर्ड में बुकिंग की तारीख {booked} है।" if booked else ""),
    )
    return text, [{"type": "property", "data": c}]


def breakup_answer(lang: str) -> Answer:
    b = payment_service.get_booking_breakup()
    if not b["count"]:
        return _t(
            lang,
            "No booking amount breakup was included in your account record.",
            "तुमच्या रेकॉर्डमध्ये बुकिंग रकमेचा तपशील समाविष्ट केलेला नाही.",
            "आपके रिकॉर्ड में बुकिंग राशि का ब्रेकअप शामिल नहीं है।",
        ), []
    text = _t(
        lang,
        f"Here is your booking amount breakup with {b['count']} listed components. "
        f"The listed components add up to {b['total_display']}. "
        "This is the sum of the listed components, not an outstanding balance.",
        f"तुमच्या बुकिंग रकमेचे {b['count']} घटक खाली दिले आहेत. "
        f"या सर्व घटकांची बेरीज {b['total_display']} आहे. "
        "ही केवळ दिलेल्या घटकांची बेरीज आहे, थकबाकी रक्कम नाही.",
        f"आपकी बुकिंग राशि के {b['count']} घटक नीचे दिए गए हैं। "
        f"इन सभी घटकों का योग {b['total_display']} है। "
        "यह केवल सूचीबद्ध घटकों का योग है, बकाया राशि नहीं।",
    )
    return text, [{"type": "booking_breakup", "data": b}]


def schedule_answer(lang: str) -> Answer:
    s = payment_service.get_payment_schedule(lang)
    if not s["count"]:
        return _t(
            lang,
            "No payment schedule entries are included in your account record yet.",
            "तुमच्या रेकॉर्डमध्ये अद्याप पेमेंट शेड्यूलच्या नोंदी समाविष्ट केलेल्या नाहीत.",
            "आपके रिकॉर्ड में अभी पेमेंट शेड्यूल की कोई प्रविष्टि शामिल नहीं है।",
        ), [_notice(_t(lang, "Payment schedule data is not available in your account record.",
                        "तुमच्या रेकॉर्डमध्ये पेमेंट शेड्यूलची माहिती उपलब्ध नाही.",
                        "आपके रिकॉर्ड में पेमेंट शेड्यूल की जानकारी उपलब्ध नहीं है।"))]
    due_note = (
        ""
        if s["has_confirmed_due_dates"]
        else _t(
            lang,
            " However, confirmed due dates are not available in the supplied demonstration data.",
            " मात्र, तुमच्या रेकॉर्डमध्ये निश्चित देय तारखा उपलब्ध नाहीत.",
            " हालांकि, आपके रिकॉर्ड में पुष्टि की गई देय तिथियां उपलब्ध नहीं हैं।",
        )
    )
    text = _t(
        lang,
        f"Your record has {s['count']} payment schedule entries — {s['installment_count']} agreement-value "
        f"installments and {s['charge_count']} other charges.",
        f"तुमच्या रेकॉर्डमध्ये पेमेंट शेड्यूलच्या {s['count']} नोंदी आहेत — {s['installment_count']} करार-मूल्य "
        f"हप्ते आणि {s['charge_count']} इतर शुल्क.",
        f"आपके रिकॉर्ड में पेमेंट शेड्यूल की {s['count']} प्रविष्टियां हैं — {s['installment_count']} एग्रीमेंट-वैल्यू "
        f"किस्तें और {s['charge_count']} अन्य शुल्क।",
    ) + due_note
    return text, [{"type": "payment_schedule", "data": s}]


def next_due_answer(lang: str) -> Answer:
    dates = payment_service.get_confirmed_due_dates()
    text = _t(
        lang,
        "The confirmed due date is not available in your account record.",
        "निश्चित देय तारीख तुमच्या रेकॉर्डमध्ये उपलब्ध नाही.",
        "पुष्टि की गई देय तिथि आपके रिकॉर्ड में उपलब्ध नहीं है।",
    ) + " " + OFFICIAL_STATEMENT[lang]
    if dates:
        # Due dates exist in the record, but without ledger data we still never claim which is "next" or overdue.
        text = _t(
            lang,
            "Your record lists due dates on some schedule entries (shown in your payment schedule), but "
            "payment status cannot be confirmed from your account record.",
            "तुमच्या रेकॉर्डमधील काही नोंदींवर देय तारखा आहेत (पेमेंट शेड्यूलमध्ये दाखवल्या आहेत), पण "
            "पेमेंटची स्थिती तुमच्या रेकॉर्डवरून निश्चित करता येत नाही.",
            "आपके रिकॉर्ड की कुछ प्रविष्टियों में देय तिथियां हैं (पेमेंट शेड्यूल में दिखाई गई हैं), लेकिन "
            "भुगतान की स्थिति आपके रिकॉर्ड से पुष्टि नहीं की जा सकती।",
        ) + " " + OFFICIAL_STATEMENT[lang]
    return text, [_notice(text)]


def balance_answer(lang: str) -> Answer:
    """Indicative outstanding amount: total payable as per schedule minus total of receipt records."""
    from services.calculations import indicative_outstanding

    o = indicative_outstanding()
    d = o["display"]
    if not o["received"] and not o["payable"]:
        return _no_receipts(lang)
    overpaid = o["difference"] < 0
    caveat = _t(
        lang,
        "This is an indicative calculation from your account record, not a reconciled ledger balance — receipt "
        "allocation, TDS treatment, interest and unissued demands are not in the record.",
        "ही रेकॉर्डवरून केलेली अंदाजे गणना आहे, जुळवलेली लेजर शिल्लक नाही — पावत्यांचे वाटप, TDS, व्याज "
        "आणि न काढलेल्या डिमांड यांची माहिती रेकॉर्डमध्ये नाही.",
        "यह आपके रिकॉर्ड से की गई अनुमानित गणना है, मिलान किया गया लेजर बैलेंस नहीं — रसीदों का आवंटन, TDS, ब्याज "
        "और जारी न हुई डिमांड की जानकारी रिकॉर्ड में नहीं है।",
    ) + " " + OFFICIAL_STATEMENT[lang]
    if overpaid:
        headline = _t(
            lang,
            f"Your receipts ({d['received']}) exceed the total payable as per the schedule ({d['payable']}) by "
            f"{d['difference']}.",
            f"तुमच्या पावत्या ({d['received']}) शेड्यूलनुसार एकूण देय रकमेपेक्षा ({d['payable']}) {d['difference']} ने जास्त आहेत.",
            f"आपकी रसीदें ({d['received']}) शेड्यूल के अनुसार कुल देय राशि ({d['payable']}) से {d['difference']} अधिक हैं।",
        )
    else:
        headline = _t(
            lang,
            f"Your indicative outstanding amount is {d['difference']}: total payable as per the payment schedule "
            f"{d['payable']} minus receipts {d['received']}.",
            f"तुमची अंदाजे थकबाकी रक्कम {d['difference']} आहे: पेमेंट शेड्यूलनुसार एकूण देय {d['payable']} वजा "
            f"पावत्या {d['received']}.",
            f"आपकी अनुमानित बकाया राशि {d['difference']} है: पेमेंट शेड्यूल के अनुसार कुल देय {d['payable']} घटा "
            f"रसीदें {d['received']}।",
        )
    rows = [
        {"label": _t(lang, "Total payable as per schedule (incl. GST)", "शेड्यूलनुसार एकूण देय (GST सह)", "शेड्यूल के अनुसार कुल देय (GST सहित)"), "value": d["payable"], "emphasis": False, "op": None},
        {"label": _t(lang, "Total of receipt records", "पावत्यांची एकूण बेरीज", "रसीदों का कुल योग"), "value": d["received"], "emphasis": False, "op": "−"},
        {"label": _t(lang, "Receipts exceed payable by" if overpaid else "Indicative outstanding", "जास्त भरलेली रक्कम" if overpaid else "अंदाजे थकबाकी", "अधिक भुगतान" if overpaid else "अनुमानित बकाया"), "value": d["difference"], "emphasis": True, "op": "="},
    ]
    if d["paid_percent"]:
        rows.append({"label": _t(lang, "Paid so far (indicative)", "आतापर्यंत भरलेले (अंदाजे)", "अब तक भुगतान (अनुमानित)"), "value": d["paid_percent"], "emphasis": False, "op": None})
    title = _t(lang, "Outstanding amount (indicative)", "थकबाकी रक्कम (अंदाजे)", "बकाया राशि (अनुमानित)")
    return headline, [{"type": "facts", "data": {"title": title, "rows": rows, "note": caveat}}]


def _no_receipts(lang: str) -> Answer:
    text = _t(
        lang,
        "No receipt entries are included in your account record yet.",
        "तुमच्या रेकॉर्डमध्ये अद्याप कोणत्याही पावतीची नोंद समाविष्ट केलेली नाही.",
        "आपके रिकॉर्ड में अभी कोई रसीद प्रविष्टि शामिल नहीं है।",
    )
    return text, [_notice(text)]


def receipts_answer(lang: str) -> Answer:
    summary = receipt_service.get_receipt_summary(lang)
    if not summary["count"]:
        return _no_receipts(lang)
    receipts = receipt_service.get_receipts(lang)
    text = _t(
        lang,
        f"There are {summary['count']} receipt entries in your account record. "
        f"Together they add up to {summary['total_display']} — this is the recorded receipt total, "
        "not a verified outstanding balance.",
        f"तुमच्या रेकॉर्डमध्ये एकूण {summary['count']} पावत्यांच्या नोंदी उपलब्ध आहेत. "
        f"त्यांची एकूण बेरीज {summary['total_display']} आहे — ही नोंदवलेल्या पावत्यांची बेरीज आहे, "
        "पडताळलेली थकबाकी नाही.",
        f"आपके रिकॉर्ड में {summary['count']} रसीद प्रविष्टियां हैं। "
        f"इनका कुल योग {summary['total_display']} है — यह दर्ज रसीदों का योग है, "
        "सत्यापित बकाया राशि नहीं।",
    )
    return text, [{"type": "receipts", "data": {"receipts": receipts, "summary": summary}}]


def receipt_latest_answer(lang: str) -> Answer:
    latest = receipt_service.get_latest_receipt(lang)
    if not latest:
        return _no_receipts(lang)
    date = latest["receipt_date"]
    amount = latest["amount_display"]
    text = _t(
        lang,
        f"Your latest receipt in the record is for {amount}" + (f", dated {date}." if date else "."),
        f"तुमच्या रेकॉर्डमधील सर्वात नवीन पावती {amount} रकमेची आहे" + (f", दिनांक {date}." if date else "."),
        f"आपके रिकॉर्ड में उपलब्ध सबसे नई रसीद की राशि {amount} है।" + (f" यह रसीद {date} की है।" if date else ""),
    )
    return text, [{"type": "receipt", "data": {**latest, "is_latest": True}}]


def receipt_count_answer(lang: str) -> Answer:
    count = receipt_service.get_receipt_count()
    if not count:
        return _no_receipts(lang)
    text = _t(
        lang,
        f"There are {count} receipt entries in your account record.",
        f"तुमच्या रेकॉर्डमध्ये एकूण {count} पावत्यांच्या नोंदी उपलब्ध आहेत.",
        f"आपके रिकॉर्ड में {count} रसीद प्रविष्टियां उपलब्ध हैं।",
    )
    return text, [{"type": "receipt_summary", "data": receipt_service.get_receipt_summary(lang)}]


def receipt_total_answer(lang: str) -> Answer:
    summary = receipt_service.get_receipt_summary(lang)
    if not summary["count"]:
        return _no_receipts(lang)
    text = _t(
        lang,
        f"The {summary['count']} supplied receipt entries add up to {summary['total_display']}. "
        "This is the recorded receipt total, not a verified outstanding balance.",
        f"दिलेल्या {summary['count']} पावत्यांची एकूण बेरीज {summary['total_display']} आहे. "
        "ही नोंदवलेल्या पावत्यांची बेरीज आहे, पडताळलेली थकबाकी नाही.",
        f"दी गई {summary['count']} रसीदों का कुल योग {summary['total_display']} है। "
        "यह दर्ज रसीदों का योग है, सत्यापित बकाया राशि नहीं।",
    )
    return text, [{"type": "receipt_summary", "data": summary}]


def _empty_section(lang: str, items: list, en: str, mr: str, hi: str) -> Answer:
    if items:
        n = len(items)
        text = _t(
            lang,
            f"Your record contains {n} {en} entr{'y' if n == 1 else 'ies'}.",
            f"तुमच्या रेकॉर्डमध्ये {n} {mr} नोंदी आहेत.",
            f"आपके रिकॉर्ड में {n} {hi} प्रविष्टियां हैं।",
        )
        return text, [_notice(text)]
    text = _t(
        lang,
        f"No {en} records were included in your account record.",
        f"तुमच्या रेकॉर्डमध्ये {mr} संबंधी कोणतीही नोंद समाविष्ट केलेली नाही.",
        f"आपके रिकॉर्ड में {hi} से संबंधित कोई रिकॉर्ड शामिल नहीं है।",
    )
    return text, [_notice(text)]


def documents_answer(lang: str) -> Answer:
    docs = customer_service.get_available_documents()
    if docs:
        titles = ", ".join(d.get("title") or "—" for d in docs)
        text = _t(
            lang,
            f"Your record lists these documents: {titles}. Their files are not stored in this system, so please "
            "collect them from the CRM office. Your receipts and demand notes can be downloaded here as PDF — "
            "just ask, for example \"PDF of my latest receipt\".",
            f"तुमच्या रेकॉर्डमध्ये हे दस्तऐवज नोंदवलेले आहेत: {titles}. त्यांच्या फाइल्स या प्रणालीत नाहीत, त्यामुळे "
            "कृपया ते CRM कार्यालयातून घ्या. तुमच्या पावत्या आणि डिमांड नोट्सची PDF मात्र येथे डाउनलोड करता येते — "
            "उदा. \"माझ्या शेवटच्या पावतीची PDF\" असे विचारा.",
            f"आपके रिकॉर्ड में ये दस्तावेज़ दर्ज हैं: {titles}. इनकी फ़ाइलें इस सिस्टम में नहीं हैं, इसलिए कृपया इन्हें "
            "CRM कार्यालय से प्राप्त करें। आपकी रसीदों और डिमांड नोट की PDF यहां डाउनलोड की जा सकती है — "
            "जैसे \"मेरी आखिरी रसीद की PDF\" पूछें।",
        )
        return text, [_notice(text)]
    text = _t(
        lang,
        "Documents such as the agreement were not included in your account record, so they "
        "cannot be downloaded here. You can download your receipts and demand notes as PDF — just ask, "
        "for example \"PDF of my latest receipt\".",
        "करारनामा यांसारखे दस्तऐवज तुमच्या रेकॉर्डमध्ये समाविष्ट नाहीत, त्यामुळे ते येथे डाउनलोड करता येत "
        "नाहीत. तुमच्या पावत्या आणि डिमांड नोट्सची PDF मात्र डाउनलोड करता येते — उदा. \"माझ्या शेवटच्या पावतीची PDF\" असे विचारा.",
        "एग्रीमेंट जैसे दस्तावेज़ आपके रिकॉर्ड में शामिल नहीं हैं, इसलिए वे यहां डाउनलोड नहीं किए जा सकते। "
        "आप अपनी रसीदों और डिमांड नोट की PDF डाउनलोड कर सकते हैं — जैसे \"मेरी आखिरी रसीद की PDF\" पूछें।",
    )
    return text, [_notice(text)]


def demands_answer(lang: str) -> Answer:
    from services import document_service

    notes = document_service.get_demand_notes()
    if not notes:
        return _empty_section(lang, customer_service.get_demands(), "demand", "डिमांड (मागणी)", "डिमांड")
    n = len(notes)
    text = _t(
        lang,
        f"Your record has {n} demand note{'s' if n != 1 else ''}. You can download {'each' if n != 1 else 'it'} as a PDF below.",
        f"तुमच्या रेकॉर्डमध्ये {n} डिमांड नोट आहे/आहेत. खाली PDF डाउनलोड करू शकता.",
        f"आपके रिकॉर्ड में {n} डिमांड नोट है/हैं। नीचे PDF डाउनलोड कर सकते हैं।",
    )
    blocks: Blocks = [{"type": "documents", "data": {"items": [
        document_service.demand_download(d, i, lang) for i, d in enumerate(notes)
    ]}}]
    if any(d.sample_data for d in notes):
        text += " " + SAMPLE_DEMAND_NOTE.get(lang, SAMPLE_DEMAND_NOTE["en"])
    return text, blocks


SAMPLE_DEMAND_NOTE = {
    "en": "This demand note is sample (dummy) data for demonstration. It is not a valid demand.",
    "mr": "ही डिमांड नोट प्रात्यक्षिकासाठी नमुना (डमी) माहिती आहे. ही वैध डिमांड नाही.",
    "hi": "यह डिमांड नोट प्रदर्शन के लिए नमूना (डमी) डेटा है। यह वैध डिमांड नहीं है।",
}


def maintenance_answer(lang: str) -> Answer:
    return _empty_section(lang, customer_service.get_maintenance_records(), "maintenance", "मेंटेनन्स", "मेंटेनेंस")


def tickets_answer(lang: str) -> Answer:
    answer, blocks = _empty_section(
        lang, customer_service.get_support_tickets(), "support-ticket", "सपोर्ट तिकीट", "सपोर्ट टिकट"
    )
    extra = _t(
        lang,
        " This assistant cannot create or update support tickets.",
        " हा सहाय्यक सपोर्ट तिकीट तयार किंवा अपडेट करू शकत नाही.",
        " यह सहायक सपोर्ट टिकट बना या अपडेट नहीं कर सकता।",
    )
    return answer + extra, blocks


def sensitive_answer(lang: str) -> Answer:
    text = _t(
        lang,
        "For your privacy, personal contact details, passwords and internal identifiers are not available "
        "through this assistant. They are not shared with this assistant.",
        "तुमच्या गोपनीयतेसाठी वैयक्तिक संपर्क तपशील, पासवर्ड आणि अंतर्गत ओळख क्रमांक या सहाय्यकामार्फत उपलब्ध "
        "नाहीत. ही माहिती या सहाय्यकाला दिली जात नाही.",
        "आपकी गोपनीयता के लिए व्यक्तिगत संपर्क विवरण, पासवर्ड और आंतरिक पहचान संख्याएं इस सहायक के माध्यम से "
        "उपलब्ध नहीं हैं। यह जानकारी इस सहायक के साथ साझा नहीं की जाती।",
    )
    return text, [_notice(text)]


def help_answer(lang: str) -> Answer:
    text = _t(
        lang,
        "I am Nanded City AI, your property customer assistant. I can help you with your property details, "
        "booking amount breakup, payment schedule and receipt history, and tell you what documents, demands, "
        "maintenance records or support tickets are available in your record.",
        "मी नांदेड सिटी AI, तुमचा प्रॉपर्टी ग्राहक सहाय्यक आहे. मी तुम्हाला प्रॉपर्टी तपशील, बुकिंग रकमेचा तपशील, "
        "पेमेंट शेड्यूल आणि पावत्यांचा इतिहास याबद्दल मदत करू शकतो, तसेच तुमच्या रेकॉर्डमध्ये कोणते दस्तऐवज, "
        "डिमांड, मेंटेनन्स नोंदी किंवा सपोर्ट तिकीट उपलब्ध आहेत ते सांगू शकतो.",
        "मैं नांदेड सिटी AI, आपका प्रॉपर्टी ग्राहक सहायक हूँ। मैं आपकी प्रॉपर्टी की जानकारी, बुकिंग राशि ब्रेकअप, "
        "पेमेंट शेड्यूल और रसीद इतिहास में मदद कर सकता हूँ, और बता सकता हूँ कि आपके रिकॉर्ड में कौन से दस्तावेज़, "
        "डिमांड, मेंटेनेंस रिकॉर्ड या सपोर्ट टिकट उपलब्ध हैं।",
    )
    return text, [{"type": "suggestions", "data": {}}]


def greeting_answer(lang: str) -> Answer:
    text = _t(
        lang,
        "Hello! How can I help you with your property today?",
        "नमस्कार! आज मी तुम्हाला तुमच्या प्रॉपर्टीबद्दल कशी मदत करू शकतो?",
        "नमस्ते! आज मैं आपकी प्रॉपर्टी से जुड़ी किस बात में मदद कर सकता हूँ?",
    )
    return text, []


def thanks_answer(lang: str) -> Answer:
    text = _t(
        lang,
        "You're welcome! Let me know if there is anything else I can help with.",
        "धन्यवाद! आणखी काही मदत हवी असल्यास नक्की विचारा.",
        "आपका स्वागत है! कुछ और मदद चाहिए तो ज़रूर पूछें।",
    )
    return text, []


def unsupported_answer(lang: str) -> Answer:
    text = _t(
        lang,
        "I can only answer questions supported by your account record — property details, booking amount "
        "breakup, payment schedule, receipts, and the availability of documents, demands, maintenance records "
        "and support tickets. Please try one of the suggested questions.",
        "मी फक्त तुमच्या रेकॉर्डवर आधारित प्रश्नांची उत्तरे देऊ शकतो — प्रॉपर्टी तपशील, बुकिंग रकमेचा तपशील, "
        "पेमेंट शेड्यूल, पावत्या, तसेच दस्तऐवज, डिमांड, मेंटेनन्स आणि सपोर्ट तिकीटची उपलब्धता. कृपया सुचवलेल्या "
        "प्रश्नांपैकी एक विचारून पहा.",
        "मैं केवल आपके रिकॉर्ड पर आधारित प्रश्नों के उत्तर दे सकता हूँ — प्रॉपर्टी की जानकारी, बुकिंग राशि "
        "ब्रेकअप, पेमेंट शेड्यूल, रसीदें, और दस्तावेज़, डिमांड, मेंटेनेंस व सपोर्ट टिकट की उपलब्धता। कृपया सुझाए "
        "गए प्रश्नों में से कोई एक पूछें।",
    )
    return text, [{"type": "suggestions", "data": {}}]


BUILDERS: dict[str, Callable[[str], Answer]] = {
    I.PROPERTY: property_answer,
    I.BREAKUP: breakup_answer,
    I.SCHEDULE: schedule_answer,
    I.NEXT_DUE: next_due_answer,
    I.BALANCE: balance_answer,
    I.RECEIPTS: receipts_answer,
    I.RECEIPT_LATEST: receipt_latest_answer,
    I.RECEIPT_COUNT: receipt_count_answer,
    I.RECEIPT_TOTAL: receipt_total_answer,
    I.DOCUMENTS: documents_answer,
    I.DEMANDS: demands_answer,
    I.MAINTENANCE: maintenance_answer,
    I.TICKETS: tickets_answer,
    I.SENSITIVE: sensitive_answer,
    I.HELP: help_answer,
    I.GREETING: greeting_answer,
    I.THANKS: thanks_answer,
}
