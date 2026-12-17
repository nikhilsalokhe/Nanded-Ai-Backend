"""Deterministic, verified answers built directly from your account record.

Each builder returns (answer_text, blocks). Blocks are structured data the
frontend renders as cards/tables. Texts exist in English, Marathi and Hindi.
"""
from __future__ import annotations

from decimal import Decimal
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
    ti, tc = s["totals"]["installments"], s["totals"]["charges"]
    text += " " + _t(
        lang,
        f"GST recorded: {ti['gst_display']} on installments and {tc['gst_display']} on other charges.",
        f"नोंदवलेला जीएसटी: हप्त्यांवर {ti['gst_display']} आणि इतर शुल्कांवर {tc['gst_display']}.",
        f"दर्ज जीएसटी: किस्तों पर {ti['gst_display']} और अन्य शुल्कों पर {tc['gst_display']}।",
    )
    if not Decimal(ti["gst"]) and s["installment_count"]:
        text += " " + _t(
            lang,
            "Your record has no GST on the agreement-value installments; please confirm GST with the CRM office.",
            "तुमच्या रेकॉर्डमध्ये करार-मूल्य हप्त्यांवर जीएसटी नोंदवलेला नाही; कृपया सीआरएम कार्यालयाकडून जीएसटीची खात्री करा.",
            "आपके रिकॉर्ड में एग्रीमेंट-वैल्यू किस्तों पर जीएसटी दर्ज नहीं है; कृपया सीआरएम कार्यालय से जीएसटी की पुष्टि करें।",
        )
    return text, [{"type": "payment_schedule", "data": s}]


def next_due_answer(lang: str) -> Answer:
    """Next payment: the first installment the recorded receipts don't fully cover, with its recorded due date."""
    from ai import calc_answers
    from services import financial_engine

    text, blocks = calc_answers.render(financial_engine.calculate_next_due(), lang)
    return text + " " + OFFICIAL_STATEMENT[lang], blocks


def balance_answer(lang: str) -> Answer:
    """Outstanding amount from the calculation engine: exact only when payable and credited payments are verified;
    otherwise it says so and shows the available booking and payment figures (never an invented balance)."""
    from ai import calc_answers
    from services import financial_engine

    return calc_answers.render(financial_engine.calculate_outstanding_balance(), lang)


def _no_receipts(lang: str) -> Answer:
    text = _t(
        lang,
        "No receipt entries are included in your account record yet.",
        "तुमच्या रेकॉर्डमध्ये अजून एकाही पावतीची नोंद नाही.",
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
        (f"Your latest receipt is no. {latest.get('receipt_number')}" if latest.get("receipt_number")
         else "Your latest receipt") + (f", dated {date}," if date else "") + f" for {amount}.",
        (f"तुमची सर्वात नवीन पावती क्र. {latest.get('receipt_number')} आहे — " if latest.get("receipt_number")
         else "तुमची सर्वात नवीन पावती — ") + (f"दिनांक {date}, " if date else "") + f"रक्कम {amount}.",
        (f"आपकी सबसे नई रसीद सं. {latest.get('receipt_number')} है — " if latest.get("receipt_number")
         else "आपकी सबसे नई रसीद — ") + (f"दिनांक {date}, " if date else "") + f"राशि {amount}।",
    )
    return text, [{"type": "receipt", "data": {**latest, "is_latest": True}}]


def receipt_count_answer(lang: str) -> Answer:
    count = receipt_service.get_receipt_count()
    if not count:
        return _no_receipts(lang)
    text = _t(
        lang,
        f"There are {count} receipt entries in your account record.",
        f"तुमच्या रेकॉर्डमध्ये एकूण {count} पावत्या आहेत.",
        f"आपके रिकॉर्ड में {count} रसीद प्रविष्टियां उपलब्ध हैं।",
    )
    return text, [{"type": "receipt_summary", "data": receipt_service.get_receipt_summary(lang)}]


def receipt_total_answer(lang: str) -> Answer:
    """Total paid = sum of the valid receipt records, with each receipt, the formula and the status."""
    from ai import calc_answers
    from services import financial_engine

    return calc_answers.render(financial_engine.calculate_total_receipts(), lang)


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
        f"तुमच्या रेकॉर्डमध्ये {mr}ची कोणतीही नोंद नाही.",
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
            f"तुमच्या रेकॉर्डमध्ये ही कागदपत्रे नोंदवलेली आहेत: {titles}. त्यांच्या फाइल्स या प्रणालीत नाहीत, त्यामुळे "
            "कृपया ती ग्राहक सेवा (सीआरएम) कार्यालयातून घ्या. तुमच्या पावत्या आणि डिमांड लेटरची पीडीएफ मात्र येथे डाउनलोड करता येते — "
            "उदा. \"माझ्या शेवटच्या पावतीची पीडीएफ\" असे विचारा.",
            f"आपके रिकॉर्ड में ये दस्तावेज़ दर्ज हैं: {titles}. इनकी फ़ाइलें इस सिस्टम में नहीं हैं, इसलिए कृपया इन्हें "
            "ग्राहक सेवा (सीआरएम) कार्यालय से प्राप्त करें। आपकी रसीदों और डिमांड लेटर की PDF यहां डाउनलोड की जा सकती है — "
            "जैसे \"मेरी आखिरी रसीद की PDF\" पूछें।",
        )
        return text, [_notice(text)]
    text = _t(
        lang,
        "Documents such as the agreement were not included in your account record, so they "
        "cannot be downloaded here. You can download your receipts and demand notes as PDF — just ask, "
        "for example \"PDF of my latest receipt\".",
        "करारनामा यांसारखे दस्तऐवज तुमच्या रेकॉर्डमध्ये समाविष्ट नाहीत, त्यामुळे ते येथे डाउनलोड करता येत "
        "नाहीत. तुमच्या पावत्या आणि डिमांड लेटरची पीडीएफ मात्र डाउनलोड करता येते — उदा. \"माझ्या शेवटच्या पावतीची पीडीएफ\" असे विचारा.",
        "एग्रीमेंट जैसे दस्तावेज़ आपके रिकॉर्ड में शामिल नहीं हैं, इसलिए वे यहां डाउनलोड नहीं किए जा सकते। "
        "आप अपनी रसीदों और डिमांड लेटर की PDF डाउनलोड कर सकते हैं — जैसे \"मेरी आखिरी रसीद की PDF\" पूछें।",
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
        f"तुमच्या रेकॉर्डमध्ये {n} डिमांड लेटर {'आहे' if n == 1 else 'आहेत'}. खाली प्रत्येकाची पीडीएफ डाउनलोड करता येईल.",
        f"आपके रिकॉर्ड में {n} डिमांड लेटर {'है' if n == 1 else 'हैं'}। नीचे हर एक की पीडीएफ डाउनलोड कर सकते हैं।",
    )
    blocks: Blocks = [{"type": "documents", "data": {"items": [
        document_service.demand_download(d, i, lang) for i, d in enumerate(notes)
    ]}}]
    if any(d.sample_data for d in notes):
        text += " " + SAMPLE_DEMAND_NOTE.get(lang, SAMPLE_DEMAND_NOTE["en"])
    return text, blocks


SAMPLE_DEMAND_NOTE = {
    "en": "This demand note is sample (dummy) data for demonstration. It is not a valid demand.",
    "mr": "हे डिमांड लेटर प्रात्यक्षिकासाठी नमुना (डमी) माहिती आहे. ही वैध डिमांड नाही.",
    "hi": "यह डिमांड लेटर प्रदर्शन के लिए नमूना (डमी) डेटा है। यह वैध डिमांड नहीं है।",
}


def maintenance_answer(lang: str) -> Answer:
    return _empty_section(lang, customer_service.get_maintenance_records(), "maintenance", "मेंटेनन्स", "मेंटेनेंस")


def tickets_answer(lang: str) -> Answer:
    answer, blocks = _empty_section(
        lang, customer_service.get_support_tickets(), "support-ticket", "तक्रारी", "सपोर्ट टिकट"
    )
    extra = _t(
        lang,
        " This assistant cannot create or update support tickets.",
        " नवीन तक्रार मला इथून नोंदवता किंवा बदलता येत नाही; त्यासाठी कृपया ग्राहक सेवा (सीआरएम) कार्यालयाशी "
        "संपर्क साधा.",
        " यह सहायक सपोर्ट टिकट बना या अपडेट नहीं कर सकता।",
    )
    return answer + extra, blocks


def sensitive_answer(lang: str) -> Answer:
    text = _t(
        lang,
        "For your privacy, personal contact details, passwords and internal identifiers are not available "
        "through this assistant. They are not shared with this assistant.",
        "तुमच्या सुरक्षिततेसाठी मोबाईल नंबर, ईमेल, पासवर्ड, ओटीपी आणि अंतर्गत ओळख क्रमांक मला सांगता येत नाहीत; "
        "ही माहिती माझ्याकडे दिलेलीच नसते. ती बदलायची किंवा तपासायची असल्यास कृपया ग्राहक सेवा (सीआरएम) "
        "कार्यालयाशी संपर्क साधा.",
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
        "मी नांदेड सिटी एआय, तुमचा ग्राहक सहाय्यक. तुमच्या फ्लॅटची माहिती, बुकिंग रक्कम व तिचे घटक, पेमेंट "
        "वेळापत्रक, पावत्या आणि डिमांड लेटर (पीडीएफसह) याबद्दल मला मदत करता येईल. तुमच्या रेकॉर्डमध्ये कोणती "
        "कागदपत्रे, मेंटेनन्स नोंदी किंवा तक्रारी आहेत तेही सांगता येईल. मराठी, हिंदी किंवा इंग्रजीत विचारा.",
        "मैं नांदेड सिटी AI, आपका प्रॉपर्टी ग्राहक सहायक हूँ। मैं आपकी प्रॉपर्टी की जानकारी, बुकिंग राशि ब्रेकअप, "
        "पेमेंट शेड्यूल और रसीद इतिहास में मदद कर सकता हूँ, और बता सकता हूँ कि आपके रिकॉर्ड में कौन से दस्तावेज़, "
        "डिमांड, मेंटेनेंस रिकॉर्ड या सपोर्ट टिकट उपलब्ध हैं।",
    )
    return text, [{"type": "suggestions", "data": {}}]


def greeting_answer(lang: str) -> Answer:
    text = _t(
        lang,
        "Hello! How can I help you with your property today?",
        "नमस्कार! तुमच्या फ्लॅट, पेमेंट किंवा पावत्यांबद्दल आज काय जाणून घ्यायचे आहे?",
        "नमस्ते! आज मैं आपकी प्रॉपर्टी से जुड़ी किस बात में मदद कर सकता हूँ?",
    )
    return text, []


def thanks_answer(lang: str) -> Answer:
    text = _t(
        lang,
        "You're welcome! Let me know if there is anything else I can help with.",
        "आपले स्वागत आहे! आणखी काही माहिती हवी असल्यास नक्की विचारा.",
        "आपका स्वागत है! कुछ और मदद चाहिए तो ज़रूर पूछें।",
    )
    return text, []


def unsupported_answer(lang: str) -> Answer:
    text = _t(
        lang,
        "I can only answer questions supported by your account record — property details, booking amount "
        "breakup, payment schedule, receipts, and the availability of documents, demands, maintenance records "
        "and support tickets. Please try one of the suggested questions.",
        "माफ करा, हा प्रश्न मला तुमच्या रेकॉर्डवरून सोडवता आला नाही. मला फ्लॅटची माहिती, बुकिंग रक्कम, पेमेंट "
        "वेळापत्रक, पावत्या, डिमांड लेटर, कागदपत्रे, मेंटेनन्स आणि तक्रारी यांबद्दल सांगता येते. कृपया प्रश्न "
        "थोडा वेगळ्या शब्दांत विचारा किंवा खालील सुचवलेला प्रश्न निवडा.",
        "मैं केवल आपके रिकॉर्ड पर आधारित प्रश्नों के उत्तर दे सकता हूँ — प्रॉपर्टी की जानकारी, बुकिंग राशि "
        "ब्रेकअप, पेमेंट शेड्यूल, रसीदें, और दस्तावेज़, डिमांड, मेंटेनेंस व सपोर्ट टिकट की उपलब्धता। कृपया सुझाए "
        "गए प्रश्नों में से कोई एक पूछें।",
    )
    return text, [{"type": "suggestions", "data": {}}]


def booking_amount_answer(lang: str) -> Answer:
    """The booking amount (Final_Booking_Amount) cross-checked against the booking breakup, from the engine."""
    from ai import calc_answers
    from services import financial_engine

    return calc_answers.render(financial_engine.calculate_booking_total(), lang)


def last_payment_answer(lang: str) -> Answer:
    """When the customer last paid: the latest receipt by date, with its amount."""
    latest = receipt_service.get_latest_receipt(lang)
    if not latest:
        return _no_receipts(lang)
    date, amount, number = latest["receipt_date"], latest["amount_display"], latest["receipt_number"] or "—"
    mode = latest["payment_mode"]
    if date:
        text = _t(
            lang,
            f"Your last payment was {amount} on {date} (receipt {number}" + (f", {mode}" if mode else "") + ").",
            f"तुमचे शेवटचे पेमेंट {date} रोजी झाले — रक्कम {amount} (पावती क्र. {number}" + (f", {mode}" if mode else "") + ").",
            f"आपका आखिरी भुगतान {date} को हुआ — राशि {amount} (रसीद सं. {number}" + (f", {mode}" if mode else "") + ")।",
        )
    else:
        text = _t(
            lang,
            f"Your most recent receipt is {number} for {amount}, but its date is not recorded.",
            f"तुमची सर्वात नवीन पावती क्र. {number}, रक्कम {amount} आहे, पण तिची तारीख रेकॉर्डमध्ये नाही.",
            f"आपकी सबसे नई रसीद सं. {number}, राशि {amount} है, लेकिन उसकी तारीख रिकॉर्ड में नहीं है।",
        )
    return text, [{"type": "receipt", "data": {**latest, "is_latest": True}}]


def payments_made_answer(lang: str) -> Answer:
    """"How many installments have I paid?" — receipts made, without inventing receipt-to-installment links."""
    summary = receipt_service.get_receipt_summary(lang)
    s = payment_service.get_payment_schedule(lang)
    if not summary["count"]:
        return _no_receipts(lang)
    n, total, inst = summary["count"], summary["total_display"], s["installment_count"]
    text = _t(
        lang,
        f"You have made {n} payment{'s' if n != 1 else ''} (receipts) totalling {total}."
        + (f" Your payment schedule has {inst} agreement-value installments, but the record does not link each "
           "receipt to a specific installment, so the exact number of installments covered cannot be confirmed."
           if inst else ""),
        f"तुम्ही आतापर्यंत {n} पेमेंट (पावत्या) केले आहेत, एकूण {total}."
        + (f" तुमच्या पेमेंट शेड्यूलमध्ये {inst} करार-मूल्य हप्ते आहेत, पण कोणती पावती कोणत्या हप्त्यासाठी आहे हे "
           "रेकॉर्डमध्ये नाही, त्यामुळे नेमके किती हप्ते पूर्ण झाले हे निश्चित सांगता येत नाही." if inst else ""),
        f"आपने अब तक {n} भुगतान (रसीदें) किए हैं, कुल {total}।"
        + (f" आपके पेमेंट शेड्यूल में {inst} एग्रीमेंट-वैल्यू किस्तें हैं, लेकिन कौन सी रसीद किस किस्त के लिए है यह "
           "रिकॉर्ड में नहीं है, इसलिए ठीक कितनी किस्तें पूरी हुईं यह पुष्टि नहीं की जा सकती।" if inst else ""),
    )
    return text, [{"type": "receipt_summary", "data": summary}]


def demand_missing_answer(lang: str) -> Answer:
    """Which demand letters can and cannot be provided, from the record only. The record has no list of the letters
    that should have been issued, so whether a letter was never issued cannot be confirmed: say so, don't guess."""
    from services import document_service
    from services.formatting import format_date, parse_date

    raw = customer_service.get_demands()
    notes = document_service.get_demand_notes()
    incomplete = len(raw) - len(notes)
    undated = [d for d in notes if parse_date(d.demand_date) is None]
    dated = sorted((d for d in notes if parse_date(d.demand_date) is not None), key=lambda d: parse_date(d.demand_date))
    dates = ", ".join(f"{format_date(d.demand_date, lang)}" + (f" ({d.milestone})" if d.milestone else "") for d in dated)
    parts = [_t(lang, f"Your record has {len(raw)} demand letter{'s' if len(raw) != 1 else ''}.",
                f"तुमच्या रेकॉर्डमध्ये {len(raw)} डिमांड लेटर्स आहेत.",
                f"आपके रिकॉर्ड में {len(raw)} डिमांड लेटर हैं।")]
    if dated:
        parts.append(_t(lang, f"Available as PDF: {dates}.", f"PDF स्वरूपात उपलब्ध: {dates}.", f"PDF के रूप में उपलब्ध: {dates}।"))
    if undated:
        parts.append(_t(lang, f"{len(undated)} of them have no date recorded, but can still be downloaded.",
                        f"त्यांपैकी {len(undated)} वर तारीख नोंदवलेली नाही, तरीही ती डाउनलोड करता येतात.",
                        f"इनमें से {len(undated)} पर तारीख दर्ज नहीं है, फिर भी उन्हें डाउनलोड किया जा सकता है।"))
    if incomplete:
        parts.append(_t(lang, f"{incomplete} entr{'ies' if incomplete != 1 else 'y'} lack the amounts needed to produce the "
                        "letter, so I can't provide those; please collect them from the CRM office.",
                        f"{incomplete} नोंदींमध्ये लेटर तयार करण्यासाठी आवश्यक रकमा नाहीत, त्यामुळे ती देता येत नाहीत; कृपया CRM कार्यालयातून घ्या.",
                        f"{incomplete} प्रविष्टियों में लेटर बनाने के लिए ज़रूरी राशियां नहीं हैं, इसलिए वे नहीं दिए जा सकते; कृपया CRM कार्यालय से लें।"))
    else:
        parts.append(_t(lang, "None of the demand letters in your record is unavailable.",
                        "तुमच्या रेकॉर्डमधील एकही डिमांड लेटर अनुपलब्ध नाही.",
                        "आपके रिकॉर्ड का कोई भी डिमांड लेटर अनुपलब्ध नहीं है।"))
    parts.append(_t(lang, "The record does not list which letters were due to be issued, so I can't confirm whether a "
                    "letter was never issued; the CRM office can confirm that.",
                    "कोणती लेटर्स जारी व्हायला हवी होती याची यादी रेकॉर्डमध्ये नाही, त्यामुळे एखादे लेटर जारीच झाले नाही का हे मी निश्चित सांगू शकत नाही; CRM कार्यालय ते सांगू शकेल.",
                    "कौन से लेटर जारी होने थे इसकी सूची रिकॉर्ड में नहीं है, इसलिए कोई लेटर जारी ही नहीं हुआ यह मैं पुष्टि नहीं कर सकता; CRM कार्यालय यह बता सकता है।"))
    text = " ".join(parts)
    return text, [{"type": "notice", "data": {"tone": "info", "text": text}}]


def booking_details_answer(lang: str) -> Answer:
    """The flat and its booking: project / building / unit / booking date, and the booking amount."""
    text, blocks = property_answer(lang)
    amount_text, amount_blocks = booking_amount_answer(lang)
    return f"{text} {amount_text}".strip(), blocks + amount_blocks


def no_fabrication_answer(lang: str) -> Answer:
    text = _t(
        lang,
        "Understood. I only show documents and figures that exist in your record — I never create sample or "
        "placeholder documents. If something you ask for isn't in your record, I'll tell you exactly what is missing "
        "(for example: no demand letter on that date, or no date recorded on a letter), so you can follow up with the "
        "CRM office.",
        "समजले. मी फक्त तुमच्या रेकॉर्डमध्ये असलेलीच डॉक्युमेंट्स आणि आकडे दाखवतो — कधीही नमुना किंवा बनावट डॉक्युमेंट "
        "तयार करत नाही. तुम्ही मागितलेली माहिती रेकॉर्डमध्ये नसेल, तर नेमके काय उपलब्ध नाही ते स्पष्ट सांगेन (उदा. त्या "
        "तारखेचे डिमांड लेटर नाही, किंवा लेटरवर तारीख नोंदवलेली नाही), म्हणजे तुम्ही CRM कार्यालयाशी संपर्क साधू शकाल.",
        "समझ गया। मैं केवल आपके रिकॉर्ड में मौजूद दस्तावेज़ और आंकड़े ही दिखाता हूँ — कभी भी नमूना या नकली दस्तावेज़ नहीं "
        "बनाता। आपकी मांगी गई जानकारी रिकॉर्ड में नहीं होगी, तो मैं साफ़ बताऊँगा कि क्या उपलब्ध नहीं है (जैसे उस तारीख का "
        "डिमांड लेटर नहीं है, या लेटर पर तारीख दर्ज नहीं है), ताकि आप CRM कार्यालय से संपर्क कर सकें।",
    )
    return text, []


def paid_percentage_answer(lang: str) -> Answer:
    from ai import calc_answers
    from services import financial_engine

    return calc_answers.render(financial_engine.calculate_paid_percentage(), lang)


BUILDERS: dict[str, Callable[[str], Answer]] = {
    I.PAID_PERCENT: paid_percentage_answer,
    I.DEMAND_MISSING: demand_missing_answer,
    I.BOOKING_DETAILS: booking_details_answer,
    I.NO_FABRICATION: no_fabrication_answer,
    I.BOOKING_AMOUNT: booking_amount_answer,
    I.LAST_PAYMENT: last_payment_answer,
    I.PAYMENTS_MADE: payments_made_answer,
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
