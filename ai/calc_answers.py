"""Words for the financial calculation engine's results, in English, Marathi and Hindi.

Every answer built here states the result, the calculation status (Verified / Partial / Unavailable), the formula,
the records used and any missing data. The card shows each amount that went into the result. Amounts come only from
``services.financial_engine``; nothing is computed here.
"""
from __future__ import annotations

import re
from decimal import Decimal
from typing import Any, Optional

from services import financial_engine as fe
from services.date_query import parse_date_query
from services.formatting import format_date, format_inr

Answer = tuple[str, list[dict[str, Any]]]


def _t(lang: str, en: str, mr: str, hi: str) -> str:
    return {"en": en, "mr": mr, "hi": hi}.get(lang, en)


def _pct(value: Optional[Decimal]) -> str:
    return "—" if value is None else f"{value:.2f}%"


def money(value: Optional[Decimal]) -> str:
    """₹1,25,000.00 — always with paise for calculated figures."""
    if value is None:
        return "—"
    text = format_inr(value)
    return text if "." in text else f"{text}.00"


def _amount(line: fe.Line) -> str:
    if line.unit == "percent":
        return _pct(line.amount)
    if line.unit == "count":
        return str(line.amount)
    return money(line.amount)


STATUS = {
    fe.VERIFIED: ("Verified", "पडताळलेली", "सत्यापित"),
    fe.PARTIAL: ("Partial", "अंशतः पडताळलेली", "आंशिक रूप से सत्यापित"),
    fe.UNAVAILABLE: ("Unavailable", "काढता येत नाही", "उपलब्ध नहीं"),
}

TITLES = {
    "total_receipts": ("Total paid (receipts)", "एकूण भरलेली रक्कम (पावत्या)", "कुल भुगतान (रसीदें)"),
    "latest_receipts": ("Latest receipts total", "नवीनतम पावत्यांची बेरीज", "नवीनतम रसीदों का योग"),
    "booking_total": ("Total booking amount", "एकूण बुकिंग रक्कम", "कुल बुकिंग राशि"),
    "total_payable": ("Total payable", "एकूण देय रक्कम", "कुल देय राशि"),
    "outstanding_balance": ("Outstanding amount", "थकबाकी रक्कम", "बकाया राशि"),
    "next_due": ("Next payment", "पुढील पेमेंट", "अगला भुगतान"),
    "paid_percentage": ("Percentage paid", "भरलेली टक्केवारी", "भुगतान का प्रतिशत"),
    "demand_total": ("Demanded amount", "डिमांड रक्कम", "डिमांड राशि"),
    "payment_schedule": ("Payment schedule total", "पेमेंट शेड्यूलची बेरीज", "पेमेंट शेड्यूल का योग"),
    "gst": ("GST calculation", "जीएसटी गणना", "जीएसटी गणना"),
    "recorded_gst": ("GST in your booking", "तुमच्या बुकिंगमधील जीएसटी", "आपकी बुकिंग में जीएसटी"),
    "percentage_of": ("Percentage calculation", "टक्केवारी गणना", "प्रतिशत गणना"),
    "comparison": ("Comparison", "तुलना", "तुलना"),
}

LINES = {
    "receipt": ("Receipt", "पावती", "रसीद"),
    "total": ("Total", "एकूण", "कुल"),
    "component": ("", "", ""),
    "breakup_total": ("Total of breakup components", "बुकिंग घटकांची बेरीज", "बुकिंग घटकों का योग"),
    "booking_amount": ("Booking amount (recorded)", "बुकिंग रक्कम (नोंदवलेली)", "बुकिंग राशि (दर्ज)"),
    "booking_total": ("Booking amount", "बुकिंग रक्कम", "बुकिंग राशि"),
    "schedule_total": ("Payment schedule total", "पेमेंट शेड्यूलची बेरीज", "पेमेंट शेड्यूल का योग"),
    "payable": ("Total payable", "एकूण देय", "कुल देय"),
    "total_payable": ("Total payable", "एकूण देय", "कुल देय"),
    "recorded_receipts": ("Receipts recorded", "नोंदवलेल्या पावत्या", "दर्ज रसीदें"),
    "total_receipts": ("Total paid (receipts)", "एकूण भरलेले (पावत्या)", "कुल भुगतान (रसीदें)"),
    "credited": ("Payments credited", "जमा झालेली पेमेंट्स", "जमा भुगतान"),
    "outstanding": ("Outstanding", "थकबाकी", "बकाया"),
    "installment_amount": ("Installments (amount)", "हप्ते (रक्कम)", "किस्तें (राशि)"),
    "installment_gst": ("GST on installments", "हप्त्यांवरील जीएसटी", "किस्तों पर जीएसटी"),
    "installments_through": ("Installments up to this one (amount + GST)", "या हप्त्यापर्यंतचे हप्ते (रक्कम + जीएसटी)",
                             "इस किस्त तक की किस्तें (राशि + जीएसटी)"),
    "remaining_on_installment": ("Remaining on this installment", "या हप्त्याची उरलेली रक्कम", "इस किस्त की शेष राशि"),
    "paid_percent": ("Paid", "भरलेले", "भुगतान"),
    "remaining_percent": ("Not yet covered by receipts", "पावत्यांनी न भरलेला भाग", "रसीदों से शेष भाग"),
    "demand_amount": ("Demand", "डिमांड", "डिमांड"),
    "demand_gst": ("GST on demand", "डिमांडवरील जीएसटी", "डिमांड पर जीएसटी"),
    "demand_total": ("Demanded amount", "डिमांड रक्कम", "डिमांड राशि"),
    "schedule_entry": ("", "", ""),
    "taxable": ("Taxable amount", "करपात्र रक्कम", "कर योग्य राशि"),
    "agreement_value": ("Agreement value", "करार मूल्य", "एग्रीमेंट वैल्यू"),
    "rate": ("Rate", "दर", "दर"),
    "gst": ("GST", "जीएसटी", "जीएसटी"),
    "gst_component": ("", "", ""),
    "gst_included": ("GST included", "समाविष्ट जीएसटी", "शामिल जीएसटी"),
    "result": ("Result", "उत्तर", "परिणाम"),
    "difference": ("Difference", "फरक", "अंतर"),
    "share": ("Second as a share of the first", "पहिल्याच्या तुलनेत दुसरी", "पहले के मुकाबले दूसरा"),
}

FORMULAS = {
    "sum_receipts": ("Total paid = sum of receipt amounts", "एकूण भरलेले = सर्व पावत्यांच्या रकमांची बेरीज",
                     "कुल भुगतान = सभी रसीदों की राशियों का योग"),
    "booking_recorded": ("Booking amount = Final booking amount in your record, checked against the sum of the "
                         "breakup components", "बुकिंग रक्कम = रेकॉर्डमधील अंतिम बुकिंग रक्कम, बुकिंग घटकांच्या "
                         "बेरजेशी तपासलेली", "बुकिंग राशि = रिकॉर्ड में दर्ज अंतिम बुकिंग राशि, बुकिंग घटकों के योग से जांची गई"),
    "booking_breakup_sum": ("Booking amount = sum of the breakup components", "बुकिंग रक्कम = बुकिंग घटकांची बेरीज",
                            "बुकिंग राशि = बुकिंग घटकों का योग"),
    "payable": ("Total payable = booking amount, checked against the payment schedule (amount + GST)",
                "एकूण देय = बुकिंग रक्कम, पेमेंट शेड्यूलशी (रक्कम + जीएसटी) तपासलेली",
                "कुल देय = बुकिंग राशि, पेमेंट शेड्यूल (राशि + जीएसटी) से जांची गई"),
    "outstanding": ("Outstanding = verified total payable − verified payments credited",
                    "थकबाकी = पडताळलेली एकूण देय रक्कम − पडताळलेली जमा पेमेंट्स",
                    "बकाया = सत्यापित कुल देय − सत्यापित जमा भुगतान"),
    "outstanding_installments": (
        "Outstanding = installments (amount + GST) − all recorded receipts, not below zero; other charges not included",
        "थकबाकी = हप्ते (रक्कम + जीएसटी) − सर्व नोंदवलेल्या पावत्या, शून्याखाली नाही; इतर शुल्क समाविष्ट नाहीत",
        "बकाया = किस्तें (राशि + जीएसटी) − सभी दर्ज रसीदें, शून्य से कम नहीं; अन्य शुल्क शामिल नहीं"),
    "next_due": (
        "Next payment = the first installment, in schedule order, that the total of your receipts does not fully cover",
        "पुढील पेमेंट = शेड्यूलच्या क्रमाने, पावत्यांच्या एकूण रकमेने पूर्ण न भरलेला पहिला हप्ता",
        "अगला भुगतान = शेड्यूल के क्रम में, रसीदों के कुल से पूरी न भरी गई पहली किस्त"),
    "paid_percent": ("Percentage paid = receipts ÷ total payable × 100; not yet covered = 100 − percentage paid",
                     "भरलेली टक्केवारी = पावत्या ÷ एकूण देय × 100; उरलेला भाग = 100 − भरलेली टक्केवारी",
                     "भुगतान प्रतिशत = रसीदें ÷ कुल देय × 100; शेष भाग = 100 − भुगतान प्रतिशत"),
    "sum_demands": ("Demanded amount = sum of (demand amount + GST) of each letter",
                    "डिमांड रक्कम = प्रत्येक लेटरची (डिमांड रक्कम + जीएसटी) बेरीज",
                    "डिमांड राशि = हर लेटर की (डिमांड राशि + जीएसटी) का योग"),
    "sum_schedule": ("Scheduled amount = sum of (amount + GST) of each schedule entry",
                     "शेड्यूल रक्कम = प्रत्येक नोंदीची (रक्कम + जीएसटी) बेरीज",
                     "शेड्यूल राशि = हर प्रविष्टि की (राशि + जीएसटी) का योग"),
    "gst": ("GST = taxable amount × rate ÷ 100", "जीएसटी = करपात्र रक्कम × दर ÷ 100", "जीएसटी = कर योग्य राशि × दर ÷ 100"),
    "sum_gst": ("GST = sum of the GST components recorded in your booking breakup",
                "जीएसटी = बुकिंग तपशीलातील जीएसटी घटकांची बेरीज", "जीएसटी = बुकिंग ब्रेकअप में दर्ज जीएसटी घटकों का योग"),
    "percentage_of": ("Result = amount × rate ÷ 100", "उत्तर = रक्कम × दर ÷ 100", "परिणाम = राशि × दर ÷ 100"),
    "compare": ("Difference = first − second; share = second ÷ first × 100",
                "फरक = पहिली − दुसरी; टक्केवारी = दुसरी ÷ पहिली × 100", "अंतर = पहला − दूसरा; प्रतिशत = दूसरा ÷ पहला × 100"),
}

SOURCES = {
    "receipts": ("receipt records", "पावत्यांच्या नोंदी", "रसीद रिकॉर्ड"),
    "booking_breakup": ("booking breakup components", "बुकिंग घटक", "बुकिंग घटक"),
    "booking_amount": ("final booking amount", "अंतिम बुकिंग रक्कम", "अंतिम बुकिंग राशि"),
    "payment_schedule": ("payment schedule entries", "पेमेंट शेड्यूल नोंदी", "पेमेंट शेड्यूल प्रविष्टियां"),
    "demands": ("demand letters", "डिमांड लेटर्स", "डिमांड लेटर"),
}

WARNINGS = {
    "receipt_status_unverified": (
        "Based on the available receipt records without status verification: the record does not mark receipts as "
        "cancelled, reversed or bounced.",
        "टीप: पावती रद्द झाली किंवा चेक बाउन्स झाला याची माहिती रेकॉर्डमध्ये नसते, त्यामुळे ही रक्कम उपलब्ध "
        "पावत्यांवर आधारित आहे.",
        "नोट: रसीद रद्द हुई या चेक बाउंस हुआ, यह जानकारी रिकॉर्ड में नहीं होती, इसलिए यह राशि उपलब्ध रसीदों पर "
        "आधारित है।"),
    "duplicate_receipts_removed": ("A repeated receipt number was counted once.", "पुनरावृत्त पावती क्रमांक एकदाच मोजला.",
                                   "दोहराया गया रसीद नंबर एक बार ही गिना गया।"),
    "voided_receipts_excluded": ("Receipts recorded as cancelled or reversed were left out.",
                                 "रद्द / उलट म्हणून नोंदवलेल्या पावत्या वगळल्या.", "रद्द / उलटी दर्ज रसीदें छोड़ दी गईं।"),
    "possible_duplicate_receipts": (
        "Some receipts share the same date, amount and cheque number; they are counted separately — please confirm "
        "they are separate payments.",
        "काही पावत्यांची तारीख, रक्कम आणि चेक क्रमांक सारखे आहेत; त्या वेगवेगळ्या मोजल्या आहेत — त्या स्वतंत्र पेमेंट्स "
        "आहेत याची खात्री करा.",
        "कुछ रसीदों की तारीख, राशि और चेक नंबर एक जैसे हैं; उन्हें अलग-अलग गिना गया है — कृपया पुष्टि करें कि वे अलग "
        "भुगतान हैं।"),
    "receipts_without_amount": ("Some receipt entries have no amount and were not counted (not taken as zero).",
                                "काही पावत्यांवर रक्कम नाही, त्या मोजल्या नाहीत (शून्य मानल्या नाहीत).",
                                "कुछ रसीदों पर राशि नहीं है, उन्हें गिना नहीं गया (शून्य नहीं माना)।"),
    "undated_receipts_not_in_period": ("Receipts without a date could not be placed in the period.",
                                       "तारीख नसलेल्या पावत्या कालावधीत धरता आल्या नाहीत.",
                                       "बिना तारीख वाली रसीदें अवधि में नहीं गिनी जा सकीं।"),
    "no_receipts": ("Your record has no receipt records.", "तुमच्या रेकॉर्डमध्ये पावत्यांच्या नोंदी नाहीत.",
                    "आपके रिकॉर्ड में रसीद रिकॉर्ड नहीं हैं।"),
    "no_receipts_in_period": ("No receipt falls in this period.", "या कालावधीत कोणतीही पावती नाही.",
                              "इस अवधि में कोई रसीद नहीं है।"),
    "breakup_mismatch": ("The recorded booking amount differs from the sum of the breakup components.",
                         "नोंदवलेली बुकिंग रक्कम बुकिंग घटकांच्या बेरजेपेक्षा वेगळी आहे.",
                         "दर्ज बुकिंग राशि बुकिंग घटकों के योग से अलग है।"),
    "breakup_unavailable": ("No booking breakup is recorded to cross-check it.", "तपासण्यासाठी बुकिंग तपशील नोंदवलेला नाही.",
                            "जांचने के लिए बुकिंग ब्रेकअप दर्ज नहीं है।"),
    "breakup_total_rows_skipped": ("Total rows in the breakup were not added again.", "तपशीलातील एकूण-रकमेच्या ओळी पुन्हा जोडल्या नाहीत.",
                                   "ब्रेकअप की कुल-राशि वाली पंक्तियां दोबारा नहीं जोड़ी गईं।"),
    "booking_amount_not_recorded": ("The final booking amount is not recorded; the breakup sum is used.",
                                    "अंतिम बुकिंग रक्कम नोंदवलेली नाही; घटकांची बेरीज वापरली आहे.",
                                    "अंतिम बुकिंग राशि दर्ज नहीं है; घटकों का योग लिया गया है।"),
    "booking_amount_unavailable": ("Your booking amount is not available in your record.",
                                   "तुमची बुकिंग रक्कम रेकॉर्डमध्ये उपलब्ध नाही.", "आपकी बुकिंग राशि रिकॉर्ड में उपलब्ध नहीं है।"),
    "schedule_unavailable": ("No payment schedule is recorded to cross-check it.", "तपासण्यासाठी पेमेंट शेड्यूल नोंदवलेले नाही.",
                             "जांचने के लिए पेमेंट शेड्यूल दर्ज नहीं है।"),
    "schedule_mismatch": ("The payment schedule total differs from the booking amount.",
                          "पेमेंट शेड्यूलची बेरीज बुकिंग रकमेपेक्षा वेगळी आहे.", "पेमेंट शेड्यूल का योग बुकिंग राशि से अलग है।"),
    "payable_unavailable": ("The total payable amount is not available.", "एकूण देय रक्कम उपलब्ध नाही.", "कुल देय राशि उपलब्ध नहीं है।"),
    "payable_not_verified": ("The total payable amount could not be verified.", "एकूण देय रक्कम पडताळता आली नाही.",
                             "कुल देय राशि सत्यापित नहीं हो सकी।"),
    "no_payment_allocation": ("Receipts are not allocated to installments or charges.",
                              "पावत्या हप्त्यांना किंवा शुल्कांना जोडलेल्या नाहीत.", "रसीदें किस्तों या शुल्कों से जुड़ी नहीं हैं।"),
    "no_ledger_adjustments": ("The record has no ledger of adjustments, interest, refunds or credits.",
                              "रेकॉर्डमध्ये समायोजन, व्याज, परतावा किंवा क्रेडिट यांचे लेजर नाही.",
                              "रिकॉर्ड में समायोजन, ब्याज, रिफंड या क्रेडिट का लेजर नहीं है।"),
    "other_charges_excluded": (
        "Only the agreement-value installments are counted; other charges (stamp duty, registration, maintenance and "
        "similar) are not included.",
        "फक्त करार मूल्याचे हप्ते मोजले आहेत; इतर शुल्क (स्टॅम्प ड्युटी, नोंदणी, देखभाल इत्यादी) समाविष्ट नाहीत.",
        "केवल एग्रीमेंट वैल्यू की किस्तें गिनी गई हैं; अन्य शुल्क (स्टाम्प ड्यूटी, रजिस्ट्रेशन, मेंटेनेंस आदि) शामिल नहीं हैं।"),
    "no_receipts_counted_as_unpaid": ("Your record has no receipts, so no installment is counted as paid.",
                                      "तुमच्या रेकॉर्डमध्ये पावत्या नाहीत, त्यामुळे कोणताही हप्ता भरलेला मानलेला नाही.",
                                      "आपके रिकॉर्ड में रसीदें नहीं हैं, इसलिए कोई किस्त भरी हुई नहीं मानी गई।"),
    "next_due_date_not_recorded": ("No due date is recorded for this installment yet; it falls due at its milestone.",
                                   "या हप्त्याची देय तारीख अजून नोंदवलेली नाही; तो टप्पा पूर्ण झाल्यावर देय होईल.",
                                   "इस किस्त की देय तिथि अभी दर्ज नहीं है; यह चरण पूरा होने पर देय होगी।"),
    "percentage_inputs_missing": ("The amounts needed for the percentage are not available.",
                                  "टक्केवारीसाठी आवश्यक रकमा उपलब्ध नाहीत.", "प्रतिशत के लिए ज़रूरी राशियां उपलब्ध नहीं हैं।"),
    "no_demands": ("Your record has no demand letters.", "तुमच्या रेकॉर्डमध्ये डिमांड लेटर्स नाहीत.",
                   "आपके रिकॉर्ड में डिमांड लेटर नहीं हैं।"),
    "no_dated_demands": ("None of your demand letters has a date, so the latest cannot be identified.",
                         "कोणत्याही डिमांड लेटरवर तारीख नाही, त्यामुळे नवीनतम ओळखता येत नाही.",
                         "किसी भी डिमांड लेटर पर तारीख नहीं है, इसलिए नवीनतम पहचाना नहीं जा सकता।"),
    "no_demands_in_period": ("No demand letter is dated in this period.", "या कालावधीत कोणतेही डिमांड लेटर नाही.",
                             "इस अवधि का कोई डिमांड लेटर नहीं है।"),
    "undated_demands_not_in_period": ("Demand letters without a date could not be placed in the period.",
                                      "तारीख नसलेली डिमांड लेटर्स कालावधीत धरता आली नाहीत.",
                                      "बिना तारीख वाले डिमांड लेटर अवधि में नहीं गिने जा सके।"),
    "duplicate_demands_removed": ("A repeated demand number was counted once.", "पुनरावृत्त डिमांड क्रमांक एकदाच मोजला.",
                                  "दोहराया गया डिमांड नंबर एक बार ही गिना गया।"),
    "revised_demands_latest_only": ("Where a letter was revised for the same installment, only the latest is counted.",
                                    "एकाच हप्त्यासाठी सुधारित लेटर असल्यास फक्त नवीनतम मोजले.",
                                    "एक ही किस्त के संशोधित लेटर में केवल नवीनतम गिना गया।"),
    "demands_without_amount": ("Some demand entries have no amount and were not counted.",
                               "काही डिमांड नोंदींवर रक्कम नाही, त्या मोजल्या नाहीत.", "कुछ डिमांड प्रविष्टियों पर राशि नहीं है, उन्हें गिना नहीं गया।"),
    "demand_gst_missing": ("GST is not recorded on some demand letters.", "काही डिमांड लेटर्सवर जीएसटी नोंदवलेला नाही.",
                           "कुछ डिमांड लेटर पर जीएसटी दर्ज नहीं है।"),
    "no_schedule": ("Your record has no payment schedule.", "तुमच्या रेकॉर्डमध्ये पेमेंट शेड्यूल नाही.",
                    "आपके रिकॉर्ड में पेमेंट शेड्यूल नहीं है।"),
    "installment_payment_status_unavailable": (
        "Which installments are paid cannot be determined: receipts are not allocated to installments.",
        "कोणते हप्ते भरले आहेत हे ठरवता येत नाही: पावत्या हप्त्यांना जोडलेल्या नाहीत.",
        "कौन सी किस्तें भरी गई हैं यह तय नहीं हो सकता: रसीदें किस्तों से जुड़ी नहीं हैं।"),
    "blank_due_dates_not_in_period": ("Schedule entries without a due date were not placed in the period (not assumed).",
                                      "देय तारीख नसलेल्या नोंदी कालावधीत धरल्या नाहीत (गृहीत धरल्या नाहीत).",
                                      "बिना देय तिथि वाली प्रविष्टियां अवधि में नहीं गिनी गईं (मानी नहीं गईं)।"),
    "schedule_entries_without_amount": ("Some schedule entries have no amount.", "काही शेड्यूल नोंदींवर रक्कम नाही.",
                                        "कुछ शेड्यूल प्रविष्टियों पर राशि नहीं है।"),
    "taxable_amount_unavailable": ("The taxable amount is not available.", "करपात्र रक्कम उपलब्ध नाही.", "कर योग्य राशि उपलब्ध नहीं है।"),
    "gst_rate_not_recorded": ("No GST rate is recorded, so none is assumed; tell me the rate to calculate with it.",
                              "जीएसटी दर नोंदवलेला नाही, त्यामुळे गृहीत धरलेला नाही; दर सांगितल्यास त्यानुसार गणना करेन.",
                              "जीएसटी दर दर्ज नहीं है, इसलिए माना नहीं गया; दर बताएं तो उससे गणना करूंगा।"),
    "base_includes_gst": ("That amount already includes GST, so GST is not applied to it again.",
                          "या रकमेत जीएसटी आधीच समाविष्ट आहे, त्यामुळे त्यावर पुन्हा जीएसटी लावला नाही.",
                          "इस राशि में जीएसटी पहले से शामिल है, इसलिए उस पर दोबारा जीएसटी नहीं लगाया।"),
    "rate_given_by_customer": ("The rate is the one you gave; it is not read from your record.",
                               "हा दर तुम्ही सांगितलेला आहे; तो रेकॉर्डमधून घेतलेला नाही.", "यह दर आपकी बताई हुई है; रिकॉर्ड से नहीं ली गई।"),
    "gst_not_recorded": ("No GST components are recorded in your booking breakup.", "तुमच्या बुकिंग तपशीलात जीएसटी घटक नाहीत.",
                         "आपके बुकिंग ब्रेकअप में जीएसटी घटक दर्ज नहीं हैं।"),
    "base_unavailable": ("The amount to apply the percentage to is not available.", "टक्केवारी लावायची रक्कम उपलब्ध नाही.",
                         "जिस राशि पर प्रतिशत लगाना है वह उपलब्ध नहीं है।"),
    "comparison_inputs_missing": ("One of the amounts to compare is not available.", "तुलनेसाठी एक रक्कम उपलब्ध नाही.",
                                  "तुलना की एक राशि उपलब्ध नहीं है।"),
    "difference_not_a_balance": ("The difference compares two figures; it is not a confirmed outstanding balance.",
                                 "हा फरक दोन आकड्यांची तुलना आहे; ती निश्चित थकबाकी नाही.",
                                 "यह अंतर दो आंकड़ों की तुलना है; यह पुष्ट बकाया राशि नहीं है।"),
}


# What the outstanding calculation needs and the record lacks (short form, for "Missing from the record: ...").
MISSING = {
    "no_installments": ("installment entries in the payment schedule", "पेमेंट शेड्यूलमधील हप्त्यांच्या नोंदी",
                        "पेमेंट शेड्यूल में किस्तों की प्रविष्टियां"),
    "no_receipts": ("receipt records", "पावत्यांच्या नोंदी", "रसीद रिकॉर्ड"),
    "payable_not_verified": ("a verified total payable amount", "पडताळलेली एकूण देय रक्कम", "सत्यापित कुल देय राशि"),
    "receipt_status_unverified": ("the status of each receipt (cancelled, reversed or bounced payments)",
                                  "प्रत्येक पावतीची स्थिती (रद्द झालेली किंवा बाउन्स झालेली पेमेंट्स)",
                                  "हर रसीद की स्थिति (रद्द, उलटे या बाउंस हुए भुगतान)"),
    "no_payment_allocation": ("which installment or charge each payment was credited to",
                              "कोणते पेमेंट कोणत्या हप्त्यासाठी किंवा शुल्कासाठी जमा केले",
                              "कौन सा भुगतान किस किस्त या शुल्क में जमा हुआ"),
    "no_ledger_adjustments": ("ledger entries for adjustments, interest, refunds and credits",
                              "समायोजन, व्याज, परतावा व क्रेडिट यांच्या खाते-नोंदी (लेजर)",
                              "समायोजन, ब्याज, रिफंड और क्रेडिट की लेजर प्रविष्टियां"),
}


def _warning_text(calc: fe.Calculation, lang: str) -> str:
    return " ".join(_t(lang, *WARNINGS[w]) for w in calc.warnings if w in WARNINGS)


def _line_label(line: fe.Line, lang: str) -> str:
    base = _t(lang, *LINES.get(line.key, (line.key, line.key, line.key)))
    if line.key in ("component", "schedule_entry", "gst_component"):
        return line.ref or "—"
    bits = [base]
    if line.ref and line.key in ("receipt", "demand_amount", "demand_gst"):
        bits.append(line.ref)
    if line.date and line.key in ("receipt", "demand_amount", "schedule_entry"):
        bits.append(f"({format_date(line.date, lang)})")
    return " ".join(b for b in bits if b)


def _sources_text(calc: fe.Calculation, lang: str) -> str:
    parts = [f"{n} {_t(lang, *SOURCES[k])}" for k, n in calc.sources.items() if n and k in SOURCES]
    return ", ".join(parts)


def _period_text(calc: fe.Calculation, lang: str) -> str:
    return calc.period.describe(lang) if calc.period is not None else ""


def card(calc: fe.Calculation, lang: str, title: Optional[str] = None, max_rows: int = 40,
         detailed: bool = False) -> dict[str, Any]:
    """A facts card: each amount used (with + − ÷ =), then formula, sources, status and notes in the footer."""
    lines = calc.lines
    if calc.name == "booking_total" and not detailed:
        # The total is the answer; the components only cross-check it (all shown on "calculation details").
        lines = [l for l in lines if l.key in ("booking_amount", "breakup_total", "total")]
        lines = sorted(lines, key=lambda l: l.key != "booking_amount")
        for l in lines:
            l.op = None
        if lines:
            lines[0] = fe.Line(lines[0].key, lines[0].amount, "=", lines[0].ref)
        gst = calc.extra.get("gst")
        if gst:
            lines = lines + [fe.Line("gst_included", gst)]
    if len(lines) > max_rows:
        lines = lines[: max_rows - 1] + [lines[-1]]
    rows = [{"label": _line_label(line, lang), "value": _amount(line), "emphasis": line.op == "=",
             "op": line.op if line.op in ("+", "−", "÷", "×", "=") else None} for line in lines]
    status = _t(lang, *STATUS[calc.status])
    footer = [f"{_t(lang, 'Status', 'स्थिती', 'स्थिति')}: {status}"]
    if calc.formula:
        footer.append(f"{_t(lang, 'Formula', 'सूत्र', 'सूत्र')}: {_t(lang, *FORMULAS[calc.formula])}")
    sources = _sources_text(calc, lang)
    if sources:
        footer.append(f"{_t(lang, 'Records used', 'वापरलेल्या नोंदी', 'प्रयुक्त रिकॉर्ड')}: {sources}")
    period = _period_text(calc, lang)
    if period:
        footer.append(f"{_t(lang, 'Period', 'कालावधी', 'अवधि')}: {period}")
    notes = _warning_text(calc, lang)
    if notes:
        footer.append(notes)
    heading = title or _t(lang, *TITLES.get(calc.name, (calc.name, calc.name, calc.name)))
    data = {"title": heading, "rows": rows, "note": " · ".join(footer), "status": calc.status, "status_label": status,
            "calc": calc_spec(calc)}
    if calc.name in ("total_receipts", "latest_receipts"):
        items = [l.ref for l in calc.lines if l.key == "receipt" and l.ref]
        if items:
            data["ref"] = {"entity_type": "receipt_list", "items": items}
    return {"type": "facts", "data": data}


def calc_spec(calc: fe.Calculation) -> dict[str, Any]:
    """What to recompute for "show me the calculation details" (recomputed from the record, never replayed)."""
    spec: dict[str, Any] = {"name": calc.name}
    if calc.period is not None:
        spec["period"] = [calc.period.day, calc.period.month, calc.period.year]
    for key in ("requested", "latest", "rate", "base", "pair"):
        if key in calc.extra:
            spec[key] = calc.extra[key]
    return spec


def _status_sentence(calc: fe.Calculation, lang: str) -> str:
    status = _t(lang, *STATUS[calc.status])
    return _t(lang, f"Calculation status: {status}.", f"गणनेची स्थिती: {status}.", f"गणना की स्थिति: {status}।")


def _equation(calc: fe.Calculation, lang: str, limit: int = 6) -> str:
    """"₹A + ₹B + ₹C = ₹X" when short, otherwise "sum of N amounts (shown below) = ₹X"; "₹X × 8% = ₹Y" etc."""
    total = next((l for l in calc.lines if l.op == "="), None)
    if total is None:
        return ""
    if calc.formula in ("gst", "percentage_of", "compare", "paid_percent"):
        first = next(l for l in calc.lines if l.op is None)
        second = next(l for l in calc.lines if l.op in ("×", "−", "÷"))
        tail = " × 100" if calc.formula == "paid_percent" else ""
        return f"{_amount(first)} {second.op} {_amount(second)}{tail} = {_amount(total)}"
    if not calc.formula.startswith("sum_") or calc.name == "booking_total":
        return ""
    addends = [l for l in calc.lines if l.op in (None, "+") and l.key not in ("total", "remaining_percent")]
    if not addends:
        return ""
    if len(addends) <= limit:
        def one(l: fe.Line) -> str:
            return f"{_amount(l)} ({l.ref})" if l.key == "receipt" and l.ref else _amount(l)
        return " + ".join(one(l) for l in addends) + f" = {_amount(total)}"
    return _t(lang, f"sum of {len(addends)} amounts (each shown below) = {_amount(total)}",
              f"{len(addends)} रकमांची बेरीज (प्रत्येक खाली दाखवली आहे) = {_amount(total)}",
              f"{len(addends)} राशियों का योग (हर एक नीचे दिखाई गई) = {_amount(total)}")


def _details_text(calc: fe.Calculation, lang: str) -> str:
    """Every amount in words, then the arithmetic, for "show me the calculation details"."""
    parts = [f"{_line_label(l, lang)}: {_amount(l)}" for l in calc.lines if l.op != "="]
    total = next((l for l in calc.lines if l.op == "="), None)
    text = "; ".join(parts)
    if total is not None:
        eq = _equation(calc, lang, limit=0) if calc.formula in ("gst", "percentage_of", "compare", "paid_percent") else ""
        text += f". {eq}" if eq else f"; {_line_label(total, lang)} = {_amount(total)}"
    return text


# --- answers -------------------------------------------------------------------------------------------------


def receipts_total_answer(lang: str, message: str = "", detailed: bool = False) -> Answer:
    period = parse_date_query(message) if message else None
    calc = fe.calculate_total_receipts(period)
    return render(calc, lang, detailed)


def render(calc: fe.Calculation, lang: str, detailed: bool = False) -> Answer:
    """The answer for one calculation: headline, equation, status and notes, plus its card."""
    builder = _HEADLINES.get(calc.name, _generic_headline)
    text = builder(calc, lang)
    eq = _details_text(calc, lang) if detailed else _equation(calc, lang)
    if eq and calc.ok:
        text += " " + _t(lang, f"Calculation: {eq}.", f"गणना: {eq}.", f"गणना: {eq}।")
    formula = _t(lang, *FORMULAS[calc.formula]) if calc.formula and calc.ok else ""
    if formula and detailed:
        text += " " + _t(lang, f"Formula: {formula}.", f"सूत्र: {formula}.", f"सूत्र: {formula}।")
    if calc.name != "outstanding_balance" or calc.ok:
        text += " " + _status_sentence(calc, lang)
        notes = _warning_text(calc, lang)
        if notes:
            text += " " + notes
    return text.strip(), [card(calc, lang, detailed=detailed)]


def _generic_headline(calc: fe.Calculation, lang: str) -> str:
    title = _t(lang, *TITLES.get(calc.name, (calc.name,) * 3))
    if not calc.ok:
        return _t(lang, f"{title}: this cannot be calculated accurately from your record.",
                  f"{title}: तुमच्या रेकॉर्डवरून याची अचूक गणना करता येत नाही.",
                  f"{title}: आपके रिकॉर्ड से इसकी सही गणना नहीं हो सकती।")
    value = _pct(calc.value) if calc.unit == "percent" else money(calc.value)
    return f"{title}: {value}."


def _receipts_headline(calc: fe.Calculation, lang: str) -> str:
    if not calc.ok:
        if "no_receipts" in calc.warnings:
            return _t(lang, "Your record has no receipt records, so the total paid cannot be calculated (it is not "
                      "assumed to be zero).",
                      "तुमच्या रेकॉर्डमध्ये पावत्यांच्या नोंदी नाहीत, त्यामुळे एकूण भरलेली रक्कम काढता येत नाही (ती शून्य मानलेली नाही).",
                      "आपके रिकॉर्ड में रसीद रिकॉर्ड नहीं हैं, इसलिए कुल भुगतान की गणना नहीं हो सकती (इसे शून्य नहीं माना गया)।")
        return _generic_headline(calc, lang)
    n = calc.sources.get("receipts", 0)
    period = _period_text(calc, lang)
    if calc.name == "latest_receipts":
        asked = calc.extra.get("requested", n)
        short = _t(lang, f" (your record has only {n})", f" (रेकॉर्डमध्ये फक्त {n} आहेत)", f" (रिकॉर्ड में केवल {n} हैं)") if n < asked else ""
        return _t(lang, f"The total of your latest {n} receipts{short} is {money(calc.value)}.",
                  f"तुमच्या नवीनतम {n} पावत्यांची{short} एकूण रक्कम {money(calc.value)} आहे.",
                  f"आपकी नवीनतम {n} रसीदों का{short} कुल योग {money(calc.value)} है।")
    if period:
        return _t(lang, f"Based on your available receipt records, you paid {money(calc.value)} in {period} ({n} receipts).",
                  f"उपलब्ध पावत्यांच्या नोंदींनुसार तुम्ही {period} मध्ये {money(calc.value)} भरले ({n} पावत्या).",
                  f"उपलब्ध रसीद रिकॉर्ड के अनुसार आपने {period} में {money(calc.value)} का भुगतान किया ({n} रसीदें)।")
    return _t(lang, f"Based on your available receipt records, your total paid amount is {money(calc.value)} ({n} receipts).",
              f"उपलब्ध पावत्यांच्या नोंदींनुसार तुमची एकूण भरलेली रक्कम {money(calc.value)} आहे ({n} पावत्या).",
              f"उपलब्ध रसीद रिकॉर्ड के अनुसार आपकी कुल भुगतान राशि {money(calc.value)} है ({n} रसीदें)।")


def _booking_headline(calc: fe.Calculation, lang: str) -> str:
    if not calc.ok:
        return _t(lang, *WARNINGS["booking_amount_unavailable"])
    gst, ex = calc.extra.get("gst"), calc.extra.get("excluding_gst")
    text = _t(lang, f"Your total booking amount is {money(calc.value)}.", f"तुमची एकूण बुकिंग रक्कम {money(calc.value)} आहे.",
              f"आपकी कुल बुकिंग राशि {money(calc.value)} है।")
    breakup, n = calc.extra.get("breakup_total"), calc.extra.get("components")
    if calc.formula == "booking_recorded" and breakup is not None:
        if calc.status == fe.VERIFIED:
            text += " " + _t(lang, f"It is the final booking amount in your record and matches the sum of the {n} "
                             "booking breakup components.",
                             f"ही तुमच्या रेकॉर्डमधील अंतिम बुकिंग रक्कम आहे आणि {n} बुकिंग घटकांच्या बेरजेशी जुळते.",
                             f"यह आपके रिकॉर्ड की अंतिम बुकिंग राशि है और {n} बुकिंग घटकों के योग से मेल खाती है।")
        else:
            text += " " + _t(lang, f"The booking breakup components add up to {money(breakup)} instead.",
                             f"बुकिंग घटकांची बेरीज मात्र {money(breakup)} येते.",
                             f"बुकिंग घटकों का योग {money(breakup)} आता है।")
    if gst and ex is not None and calc.status == fe.VERIFIED:
        text += " " + _t(lang, f"It includes GST of {money(gst)} ({money(ex)} before GST).",
                         f"यात {money(gst)} जीएसटी समाविष्ट आहे (जीएसटीपूर्वी {money(ex)}).",
                         f"इसमें {money(gst)} जीएसटी शामिल है (जीएसटी से पहले {money(ex)})।")
    return text


def _outstanding_headline(calc: fe.Calculation, lang: str) -> str:
    """Outstanding on installments: installments (amount + GST) − receipts; ₹0 with the excess when receipts are more."""
    paid: fe.Calculation = calc.extra.get("paid")
    inst = calc.extra.get("installments")
    n_inst = calc.extra.get("installment_count", 0)
    if calc.ok:
        n = paid.sources.get("receipts", 0)
        basis = _t(lang, f"Your {n_inst} installments total {money(inst)} (amount + GST) and your {n} receipts total "
                   f"{money(paid.value)}.",
                   f"तुमच्या {n_inst} हप्त्यांची एकूण रक्कम {money(inst)} (रक्कम + जीएसटी) आहे आणि {n} पावत्यांची एकूण रक्कम "
                   f"{money(paid.value)} आहे.",
                   f"आपकी {n_inst} किस्तों का कुल {money(inst)} (राशि + जीएसटी) है और {n} रसीदों का कुल {money(paid.value)} है।")
        excess = calc.extra.get("excess")
        if excess is not None:
            return basis + " " + _t(
                lang, f"Your receipts are {money(excess)} more than the installments total, so no amount is outstanding "
                f"on your installments ({money(calc.value)}).",
                f"तुमच्या पावत्या हप्त्यांच्या एकूण रकमेपेक्षा {money(excess)} ने जास्त आहेत, त्यामुळे हप्त्यांवर कोणतीही "
                f"थकबाकी नाही ({money(calc.value)}).",
                f"आपकी रसीदें किस्तों के कुल से {money(excess)} अधिक हैं, इसलिए किस्तों पर कोई बकाया नहीं है "
                f"({money(calc.value)})।")
        return basis + " " + _t(lang, f"Your outstanding amount on installments is {money(calc.value)}.",
                                f"तुमची हप्त्यांवरील थकबाकी रक्कम {money(calc.value)} आहे.",
                                f"आपकी किस्तों पर बकाया राशि {money(calc.value)} है।")
    text = _t(lang, "Your outstanding amount on installments cannot be calculated from your record.",
              "तुमच्या रेकॉर्डवरून हप्त्यांवरील थकबाकी रक्कम काढता येत नाही.",
              "आपके रिकॉर्ड से किस्तों पर बकाया राशि की गणना नहीं हो सकती।")
    missing = [MISSING[w] for w in calc.warnings if w in MISSING]
    if missing:
        text += " " + _t(lang, "Missing from the record: ", "रेकॉर्डमध्ये ही माहिती नाही: ", "रिकॉर्ड में यह जानकारी नहीं है: ") + \
            "; ".join(_t(lang, *m) for m in missing) + _t(lang, ".", ".", "।")
    available = []
    if inst is not None:
        available.append(_t(lang, f"installments {money(inst)} (amount + GST)", f"हप्ते {money(inst)} (रक्कम + जीएसटी)",
                            f"किस्तें {money(inst)} (राशि + जीएसटी)"))
    if paid is not None and paid.value is not None:
        n = paid.sources.get("receipts", 0)
        available.append(_t(lang, f"receipts recorded {money(paid.value)} ({n} receipts)",
                            f"नोंदवलेल्या {n} पावत्यांची रक्कम {money(paid.value)}",
                            f"दर्ज रसीदें {money(paid.value)} ({n} रसीदें)"))
    if available:
        text += " " + _t(lang, "Available details: ", "उपलब्ध तपशील: ", "उपलब्ध विवरण: ") + "; ".join(available) + "."
    text += " " + _t(lang, "The CRM office can give you the confirmed balance from your ledger.",
                     "नेमक्या थकबाकीसाठी कृपया ग्राहक सेवा (सीआरएम) कार्यालयाकडून तुमचे खाते-विवरण (लेजर) घ्या.",
                     "सटीक बकाया राशि के लिए कृपया ग्राहक सेवा (सीआरएम) कार्यालय से अपना खाता-विवरण (लेजर) लें।")
    text += " " + _status_sentence(calc, lang)
    return text


def _next_due_headline(calc: fe.Calculation, lang: str) -> str:
    """The first installment the receipts don't fully cover: its number, stage, due date and what is left on it."""
    if not calc.ok:
        return _t(lang, "Your record has no installments in its payment schedule, so the next payment cannot be found.",
                  "तुमच्या रेकॉर्डच्या पेमेंट शेड्यूलमध्ये हप्ते नाहीत, त्यामुळे पुढील पेमेंट सांगता येत नाही.",
                  "आपके रिकॉर्ड के पेमेंट शेड्यूल में किस्तें नहीं हैं, इसलिए अगला भुगतान नहीं बताया जा सकता।")
    x = calc.extra
    e = x["entry"]
    if e is None:
        return _t(lang, f"Your receipts ({money(x['paid'])}) cover all {x['count']} installments, so no installment "
                  "payment remains.",
                  f"तुमच्या पावत्या ({money(x['paid'])}) सर्व {x['count']} हप्ते भरून काढतात, त्यामुळे कोणताही हप्ता बाकी नाही.",
                  f"आपकी रसीदें ({money(x['paid'])}) सभी {x['count']} किस्तें पूरी करती हैं, इसलिए कोई किस्त बाकी नहीं है।")
    stage = (e.milestone or e.description or "").strip() or "—"
    n, count = x["number"], x["count"]
    if e.due_date:
        when = format_date(e.due_date, lang)
        text = _t(lang, f"Your next payment is due on {when}: installment {n} of {count}, “{stage}”.",
                  f"तुमचे पुढील पेमेंट {when} रोजी देय आहे: {count} पैकी हप्ता {n}, “{stage}”.",
                  f"आपका अगला भुगतान {when} को देय है: {count} में से किस्त {n}, “{stage}”।")
    else:
        text = _t(lang, f"Your next payment is installment {n} of {count}, “{stage}”; no due date is recorded for it yet.",
                  f"तुमचे पुढील पेमेंट {count} पैकी हप्ता {n}, “{stage}” आहे; त्याची देय तारीख अजून नोंदवलेली नाही.",
                  f"आपका अगला भुगतान {count} में से किस्त {n}, “{stage}” है; इसकी देय तिथि अभी दर्ज नहीं है।")
    if calc.value < x["installment"] and not x["covered"]:
        text += " " + _t(lang, f"{money(calc.value)} of its {money(x['installment'])} is still to be paid — your receipts "
                         f"({money(x['paid'])}) cover part of it.",
                         f"त्याच्या {money(x['installment'])} पैकी {money(calc.value)} भरायचे बाकी आहेत — तुमच्या पावत्या "
                         f"({money(x['paid'])}) याचा काही भाग भरून काढतात.",
                         f"इसके {money(x['installment'])} में से {money(calc.value)} अभी भरना बाकी है — आपकी रसीदें "
                         f"({money(x['paid'])}) इसका कुछ हिस्सा पूरा करती हैं।")
    elif calc.value < x["installment"]:
        text += " " + _t(lang, f"{money(calc.value)} of its {money(x['installment'])} is still to be paid — your receipts "
                         f"({money(x['paid'])}) cover the {x['covered']} installments before it and part of this one.",
                         f"त्याच्या {money(x['installment'])} पैकी {money(calc.value)} भरायचे बाकी आहेत — तुमच्या पावत्या "
                         f"({money(x['paid'])}) आधीचे {x['covered']} हप्ते आणि याचा काही भाग भरून काढतात.",
                         f"इसके {money(x['installment'])} में से {money(calc.value)} अभी भरना बाकी है — आपकी रसीदें "
                         f"({money(x['paid'])}) इससे पहले की {x['covered']} किस्तें और इसका कुछ हिस्सा पूरा करती हैं।")
    else:
        text += " " + _t(lang, f"Amount: {money(calc.value)}. Your receipts ({money(x['paid'])}) cover the "
                         f"{x['covered']} installments before it.",
                         f"रक्कम: {money(calc.value)}. तुमच्या पावत्या ({money(x['paid'])}) आधीचे {x['covered']} हप्ते "
                         "भरून काढतात.",
                         f"राशि: {money(calc.value)}। आपकी रसीदें ({money(x['paid'])}) इससे पहले की {x['covered']} "
                         "किस्तें पूरी करती हैं।")
    return text


def _percentage_headline(calc: fe.Calculation, lang: str) -> str:
    if not calc.ok:
        return _generic_headline(calc, lang)
    paid, payable = calc.extra["paid"], calc.extra["payable"]
    return _t(lang, f"Your recorded receipts ({money(paid)}) are {_pct(calc.value)} of your total payable "
              f"({money(payable)}); {_pct(100 - calc.value)} is not yet covered by receipts.",
              f"तुमच्या नोंदवलेल्या पावत्यांची रक्कम ({money(paid)}) एकूण देय रकमेच्या ({money(payable)}) "
              f"{_pct(calc.value)} आहे; उरलेला भाग {_pct(100 - calc.value)} आहे.",
              f"आपकी दर्ज रसीदों की राशि ({money(paid)}) कुल देय राशि ({money(payable)}) का {_pct(calc.value)} है; "
              f"बाकी हिस्सा {_pct(100 - calc.value)} है।")


def _demand_headline(calc: fe.Calculation, lang: str) -> str:
    period = _period_text(calc, lang)
    if not calc.ok:
        return _generic_headline(calc, lang)
    if not calc.extra.get("count"):
        return _t(lang, f"No demand letter is dated in {period}, so there is no demanded amount for it.",
                  f"{period} मध्ये कोणतेही डिमांड लेटर नाही, त्यामुळे त्या कालावधीची डिमांड रक्कम नाही.",
                  f"{period} का कोई डिमांड लेटर नहीं है, इसलिए उस अवधि की डिमांड राशि नहीं है।")
    rows = calc.extra["rows"]
    if calc.extra.get("single"):
        r = rows[0]
        when = format_date(r.date, lang) or _t(lang, "with no date", "तारीख नसलेले", "बिना तारीख")
        gst = f" ({money(r.amount)} + {_t(lang, 'GST', 'जीएसटी', 'जीएसटी')} {money(r.gst)})" if r.gst is not None else ""
        return _t(lang, f"This is a single demand letter: dated {when} — {r.milestone or '—'} — for {money(r.total)}{gst}.",
                  f"यात एकच डिमांड लेटर येते: दिनांक {when} ({r.milestone or '—'}), रक्कम {money(r.total)}{gst}.",
                  f"यह एक ही डिमांड लेटर है: दिनांक {when} — {r.milestone or '—'} — राशि {money(r.total)}{gst}।")
    scope = _t(lang, f" in {period}", f" ({period})", f" ({period})") if period else ""
    return _t(lang, f"This is the sum of {len(rows)} demand letters{scope}: {money(calc.value)} "
              f"({money(calc.extra['amount'])} + GST {money(calc.extra['gst'])}).",
              f"{len(rows)} डिमांड लेटरची{scope} एकूण रक्कम {money(calc.value)} आहे "
              f"({money(calc.extra['amount'])} + जीएसटी {money(calc.extra['gst'])}).",
              f"यह {len(rows)} डिमांड लेटर का{scope} योग है: {money(calc.value)} "
              f"({money(calc.extra['amount'])} + जीएसटी {money(calc.extra['gst'])})।")


def _schedule_headline(calc: fe.Calculation, lang: str) -> str:
    if not calc.ok:
        return _generic_headline(calc, lang)
    e = calc.extra
    period = _period_text(calc, lang)
    if period:
        return _t(lang, f"{e['matched']} schedule entries are due in {period}, totalling {money(calc.value)} (amount + GST).",
                  f"{period} मध्ये {e['matched']} शेड्यूल नोंदी देय आहेत, एकूण {money(calc.value)} (रक्कम + जीएसटी).",
                  f"{period} में {e['matched']} शेड्यूल प्रविष्टियां देय हैं, कुल {money(calc.value)} (राशि + जीएसटी)।")
    return _t(lang, f"Your payment schedule totals {money(calc.value)} (amount + GST) across {e['entries']} entries: "
              f"{e['installments']} installments and {e['charges']} other charges.",
              f"तुमच्या पेमेंट शेड्यूलची एकूण रक्कम {money(calc.value)} (रक्कम + जीएसटी) आहे, {e['entries']} नोंदी: "
              f"{e['installments']} हप्ते आणि {e['charges']} इतर शुल्क.",
              f"आपके पेमेंट शेड्यूल का कुल {money(calc.value)} (राशि + जीएसटी) है, {e['entries']} प्रविष्टियां: "
              f"{e['installments']} किस्तें और {e['charges']} अन्य शुल्क।")


def _comparison_headline(calc: fe.Calculation, lang: str) -> str:
    a, b = calc.extra["a"], calc.extra["b"]
    na, nb = (_t(lang, *TITLES.get(x.name, (x.name,) * 3)) for x in (a, b))
    if not calc.ok:
        return _t(lang, f"{na} and {nb} cannot both be calculated from your record, so they can't be compared.",
                  f"{na} आणि {nb} दोन्ही रेकॉर्डवरून काढता येत नाहीत, त्यामुळे तुलना करता येत नाही.",
                  f"{na} और {nb} दोनों रिकॉर्ड से नहीं निकल सकते, इसलिए तुलना नहीं हो सकती।")
    diff, share = calc.value, calc.extra.get("share")
    if diff == 0:
        return _t(lang, f"{na}: {money(a.value)}. {nb}: {money(b.value)}. The two amounts are equal.",
                  f"{na}: {money(a.value)}. {nb}: {money(b.value)}. दोन्ही रकमा समान आहेत.",
                  f"{na}: {money(a.value)}। {nb}: {money(b.value)}। दोनों राशियाँ बराबर हैं।")
    rel = _t(lang, "more than", "जास्त", "अधिक") if diff < 0 else _t(lang, "less than", "कमी", "कम")
    return _t(lang, f"{na}: {money(a.value)}. {nb}: {money(b.value)}. {nb} is {money(abs(diff))} {rel} {na}"
              + (f" ({_pct(share)} of it)." if share is not None else "."),
              f"{na}: {money(a.value)}. {nb}: {money(b.value)}. {nb} ही {na}पेक्षा {money(abs(diff))} ने {rel} आहे"
              + (f" ({_pct(share)})." if share is not None else "."),
              f"{na}: {money(a.value)}। {nb}: {money(b.value)}। {nb}, {na} से {money(abs(diff))} {rel} है"
              + (f" ({_pct(share)})।" if share is not None else "।"))


def _gst_headline(calc: fe.Calculation, lang: str) -> str:
    if calc.name == "recorded_gst":
        if not calc.ok:
            return _t(lang, *WARNINGS["gst_not_recorded"])
        rates = ", ".join(f"{k}: {_pct(v)}" for k, v in calc.extra.get("implied_rates", {}).items())
        text = _t(lang, f"The GST recorded in your booking breakup totals {money(calc.value)}.",
                  f"तुमच्या बुकिंग तपशीलात नोंदवलेला एकूण जीएसटी {money(calc.value)} आहे.",
                  f"आपके बुकिंग ब्रेकअप में दर्ज कुल जीएसटी {money(calc.value)} है।")
        if rates:
            text += " " + _t(lang, f"Rates implied by the recorded amounts (GST ÷ base): {rates}.",
                             f"नोंदवलेल्या रकमांवरून दिसणारे दर (जीएसटी ÷ मूळ रक्कम): {rates}.",
                             f"दर्ज राशियों से निकलने वाली दरें (जीएसटी ÷ मूल राशि): {rates}।")
        return text
    if not calc.ok:
        return _t(lang, "GST can't be calculated here.", "येथे जीएसटीची गणना करता येत नाही.", "यहां जीएसटी की गणना नहीं हो सकती।")
    return _t(lang, f"GST works out to {money(calc.value)}.", f"जीएसटी {money(calc.value)} येतो.", f"जीएसटी {money(calc.value)} बनता है।")


def _percentage_of_headline(calc: fe.Calculation, lang: str) -> str:
    if not calc.ok:
        return _generic_headline(calc, lang)
    base = next(l for l in calc.lines if l.op is None)
    rate = next(l for l in calc.lines if l.key == "rate")
    name = _t(lang, *TITLES.get(base.key, LINES.get(base.key, (base.key,) * 3)))
    return _t(lang, f"{_pct(rate.amount)} of your {name.lower()} ({money(base.amount)}) is {money(calc.value)}.",
              f"तुमच्या {name} ({money(base.amount)}) चे {_pct(rate.amount)} म्हणजे {money(calc.value)}.",
              f"आपकी {name} ({money(base.amount)}) का {_pct(rate.amount)} = {money(calc.value)}।")


_HEADLINES = {
    "total_receipts": _receipts_headline,
    "latest_receipts": _receipts_headline,
    "booking_total": _booking_headline,
    "outstanding_balance": _outstanding_headline,
    "next_due": _next_due_headline,
    "paid_percentage": _percentage_headline,
    "demand_total": _demand_headline,
    "payment_schedule": _schedule_headline,
    "comparison": _comparison_headline,
    "gst": _gst_headline,
    "recorded_gst": _gst_headline,
    "percentage_of": _percentage_of_headline,
}


# --- picking the calculation for a question ---------------------------------------------------------------------

_LATEST = re.compile(r"\b(latest|last|recent|newest|most recent)\b|नवीनतम|शेवटच|सर्वात नवीन|सबसे नई|सबसे नया|आखिरी|ताज़ा|ताजा", re.I)
_RATE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent\b|per cent\b|टक्के|प्रतिशत|टक्का|फीसदी)", re.I)
_GST = re.compile(r"\bgst\b|जीएसटी", re.I)
_PAID_WORD = re.compile(r"\b(paid|payments?|receipts?)\b|भरले|भरलेली|भरलेल|पावत्या|पावती|भुगतान|रसीद|जमा", re.I)
_BOOKING_WORD = re.compile(r"\b(booking|property cost|flat cost|total cost)\b|बुकिंग", re.I)
_DEMAND_WORD = re.compile(r"\bdemand|डिमांड|मागणी|मांग", re.I)
_AGREEMENT_WORD = re.compile(r"\bagreement value\b|करार मूल्य|एग्रीमेंट वैल्यू|अ‍ॅग्रीमेंट", re.I)


def demand_total_answer(message: str, lang: str, detailed: bool = False) -> Answer:
    period = parse_date_query(message)
    latest = bool(_LATEST.search(message)) and period is None
    calc = fe.calculate_demand_total(period=period, latest=latest)
    if latest:
        calc.extra["latest"] = True
    return render(calc, lang, detailed)


def _amount_named(message: str) -> list[fe.Calculation]:
    found = []
    for rx, fn in ((_BOOKING_WORD, fe.calculate_booking_total), (_DEMAND_WORD, fe.calculate_demand_total),
                   (_PAID_WORD, fe.calculate_total_receipts)):
        m = rx.search(message)
        if m:
            found.append((m.start(), fn()))
    return [c for _, c in sorted(found, key=lambda x: x[0])]


def compare_answer(message: str, lang: str, detailed: bool = False) -> Answer:
    named = _amount_named(message)
    if len(named) < 2:
        named = [fe.calculate_booking_total(), fe.calculate_total_receipts()]
    calc = fe.compare_financial_amounts(named[0], named[1])
    calc.extra["pair"] = [named[0].name, named[1].name]
    return render(calc, lang, detailed)


def percentage_answer(message: str, lang: str, detailed: bool = False) -> Optional[Answer]:
    """"18% GST on my agreement value", "10% of my booking amount": a rate the customer gives, on a recorded amount."""
    m = _RATE.search(message)
    if not m:
        return None
    rate = Decimal(m.group(1))
    if _GST.search(message):
        if _AGREEMENT_WORD.search(message):
            from services.customer_service import load_record

            item = next((i for i in load_record().booking_amount_breakup
                         if i.particular.strip().lower() == "agreement value"), None)
            calc = fe.calculate_gst(item.amount if item else None, rate, "agreement_value")
        else:
            booking = fe.calculate_booking_total()
            calc = fe.calculate_gst(booking.value, rate, "booking_total", tax_inclusive=True)
        calc.extra["rate"] = str(rate)
        return render(calc, lang, detailed)
    named = _amount_named(message) or [fe.calculate_booking_total()]
    calc = fe.calculate_percentage_of(named[0], rate)
    calc.extra.update(rate=str(rate), base=named[0].name)
    return render(calc, lang, detailed)


def recompute(spec: dict[str, Any]) -> Optional[fe.Calculation]:
    """The calculation named by a card's spec, recomputed from the current record."""
    from services.date_query import DateQuery

    name = spec.get("name")
    period = DateQuery(*spec["period"]) if spec.get("period") else None
    if name == "total_receipts":
        return fe.calculate_total_receipts(period)
    if name == "latest_receipts":
        return fe.calculate_latest_receipts(int(spec.get("requested") or 3))
    if name == "booking_total":
        return fe.calculate_booking_total()
    if name == "total_payable":
        return fe.calculate_total_payable()
    if name == "outstanding_balance":
        return fe.calculate_outstanding_balance()
    if name == "next_due":
        return fe.calculate_next_due()
    if name == "paid_percentage":
        return fe.calculate_paid_percentage()
    if name == "demand_total":
        return fe.calculate_demand_total(period=period, latest=bool(spec.get("latest")))
    if name == "payment_schedule":
        return fe.calculate_payment_schedule(period)
    if name == "recorded_gst":
        return fe.recorded_gst()
    if name == "comparison":
        makers = {"booking_total": fe.calculate_booking_total, "total_receipts": fe.calculate_total_receipts,
                  "demand_total": fe.calculate_demand_total}
        a, b = spec.get("pair") or ["booking_total", "total_receipts"]
        return fe.compare_financial_amounts(makers[a](), makers[b]())
    return None


def details_answer(spec: Optional[dict[str, Any]], lang: str) -> Answer:
    """"Show me the calculation details": the last calculation, recomputed now, with every amount spelt out."""
    calc = recompute(spec) if spec else None
    if calc is None:
        text = _t(lang, "There is no earlier calculation in this conversation to show. Ask me for one — for example "
                  "\"How much have I paid so far?\" — and then ask for its details.",
                  "या संभाषणात दाखवण्यासाठी आधीची कोणतीही गणना नाही. आधी एखादी गणना विचारा — उदा. \"मी आतापर्यंत किती भरले?\" "
                  "— आणि मग तिचा तपशील विचारा.",
                  "इस बातचीत में दिखाने के लिए पहले की कोई गणना नहीं है। पहले कोई गणना पूछें — जैसे \"मैंने अब तक कितना भुगतान "
                  "किया?\" — फिर उसका विवरण पूछें।")
        return text, []
    return render(calc, lang, detailed=True)
