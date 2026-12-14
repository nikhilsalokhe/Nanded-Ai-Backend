"""Lightweight, deterministic language detection for Marathi, Hindi and English,
including Romanized (Latin-script) Marathi and Hindi."""
from __future__ import annotations

import re
from dataclasses import dataclass

SUPPORTED = ("mr", "hi", "en")

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_LATIN_WORD = re.compile(r"[a-zA-Z]{2,}")

# Devanagari marker words / characters.
_MR_DEVA = (
    "आहे", "आहेत", "माझा", "माझी", "माझे", "माझ्या", "तुमच्या", "तुमचा", "तुमची", "दाखवा", "द्या", "सांगा",
    "किती", "कधी", "काय", "मध्ये", "नाही", "पावती", "पावत्या", "हप्ता", "हप्ते", "माहिती", "आणि", "कोणता",
    "कोणत्या", "मला", "करा", "पहा", "पाठवा", "उघडा", "भरले", "शिल्लक", "थकबाकी", "दस्तऐवज", "कागदपत्र", "तक्रार", "ळ", "ऱ्", "चा ", "ची ", "चे ",
)
_HI_DEVA = (
    "है", "हैं", "मेरा", "मेरी", "मेरे", "मुझे", "आपके", "आपका", "आपकी", "दिखाइए", "दिखाओ", "दीजिए", "बताइए",
    "बताओ", "कितने", "कितनी", "कितना", "कब", "क्या", "में", "नहीं", "रसीद", "किस्त", "जानकारी", "और",
    "कौन", "कौनसा", "करो", "करें", "कीजिए", "भेजो", "भेजिए", "खोलो", "खोलिए", "भुगतान", "बकाया", "दस्तावेज", "दस्तावेज़", "शिकायत", "का ", "की ", "के ",
)

# Romanized marker words (whole words only).
_MR_ROMAN = {
    "majha", "majhi", "majhe", "majhya", "maza", "mazi", "maze", "mazya", "maja", "tumcha", "tumchi", "tumche",
    "tumchya", "dakhva", "dakhava", "dakhwa", "dakhvaa", "dakhav", "dya", "dyaa", "sanga", "sangaa", "aahe",
    "ahe", "aahet", "ahet", "kiti", "kadhi", "keva", "kay", "madhye", "madhe", "pavti", "pavati", "mahiti",
    "ani", "konta", "kontya", "kuthla", "mala", "amhala", "bharle", "bharla", "bharlele", "pahije", "zala",
    "jhala", "chi", "cha", "che", "chya", "shillak", "thakbaki", "kagadpatra", "dastaivaj", "takrar", "hapta",
    "hapte", "nahi", "aamhi", "tumhi", "kasa", "kashi", "sangu", "shakta", "shakto",
}
_HI_ROMAN = {
    "mera", "meri", "mere", "mujhe", "aap", "aapka", "aapki", "aapke", "apka", "apki", "dikhao", "dikhaiye",
    "dikhaye", "dikhayen", "dikha", "batao", "bataiye", "bataye", "dijiye", "dijie", "hai", "hain", "kitna",
    "kitni", "kitne", "kab", "kya", "mein", "kaun", "kaunsa", "konsa", "rasid", "raseed", "kist", "kisht",
    "jankari", "jaankari", "aur", "chahiye", "hua", "hui", "bhugtan", "chukaya", "bhara", "baki", "bakaya",
    "dastavej", "shikayat", "ka", "ki", "ke", "nahin", "kaise", "sakte", "sakta",
}
# Words shared by both — ignored for scoring.
_SHARED = {"nahi", "baki"}


@dataclass(frozen=True)
class DetectedLanguage:
    code: str | None  # "mr" | "hi" | "en" | None when there is no linguistic signal
    romanized: bool = False
    ambiguous: bool = False  # Devanagari text with no clear Marathi/Hindi marker


def detect_language(text: str) -> DetectedLanguage:
    if not text or not text.strip():
        return DetectedLanguage(None)

    deva_chars = len(_DEVANAGARI.findall(text))
    latin_words = [w.lower() for w in _LATIN_WORD.findall(text)]

    if deva_chars and deva_chars >= sum(len(w) for w in latin_words) * 0.5:
        padded = f" {text} "
        mr = sum(padded.count(m) for m in _MR_DEVA)
        hi = sum(padded.count(m) for m in _HI_DEVA)
        if mr > hi:
            return DetectedLanguage("mr")
        if hi > mr:
            return DetectedLanguage("hi")
        # Tie: Marathi-specific letters decide, otherwise Hindi (the more common default).
        if "ळ" in text or "ऱ" in text:
            return DetectedLanguage("mr")
        return DetectedLanguage("hi", ambiguous=True)

    if not latin_words:
        return DetectedLanguage(None)

    words = set(latin_words)
    mr = len((words & _MR_ROMAN) - _SHARED)
    hi = len((words & _HI_ROMAN) - _SHARED)
    if mr == 0 and hi == 0:
        return DetectedLanguage("en")
    if mr >= hi:
        return DetectedLanguage("mr", romanized=True)
    return DetectedLanguage("hi", romanized=True)


def resolve_language(text: str, selected: str, previous: str | None) -> DetectedLanguage:
    """Pick the reply language.

    - An explicit selector choice (mr/hi/en) wins.
    - In auto mode the detected language is used; when the message carries no
      language signal (e.g. only numbers), the conversation's previous language is kept.
    """
    detected = detect_language(text)
    if selected in SUPPORTED:
        return DetectedLanguage(selected, romanized=detected.romanized and detected.code == selected)
    if detected.ambiguous and previous in ("mr", "hi"):
        return DetectedLanguage(previous)  # a short Devanagari follow-up continues the conversation's language
    if detected.code:
        return DetectedLanguage(detected.code, detected.romanized)
    if previous in SUPPORTED:
        return DetectedLanguage(previous)
    return DetectedLanguage("en")
