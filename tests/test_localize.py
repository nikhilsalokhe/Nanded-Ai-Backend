"""Readable Marathi / Hindi: the record's English (charges, milestones, payment modes, notes) is shown in Devanagari,
numbers and links are never changed, English answers are untouched, and mixed Marathi-English questions work."""
from __future__ import annotations

import asyncio
import re

import pytest
from fastapi.testclient import TestClient

import ai.chat_service as chat_service
from ai import intents as I
from ai.llm_client import LLMUnavailable
from main import app
from services import localize

client = TestClient(app)
LATIN = re.compile(r"[A-Za-z]{2,}")
ID_KEYS = localize._SKIP_KEYS


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    async def unavailable(*_a, **_k):
        raise LLMUnavailable("test")

    monkeypatch.setattr(chat_service, "chat_completion", unavailable)
    localize._cache.clear()
    localize._failed.clear()


def ask(message, language="auto"):
    r = client.post("/api/chat", json={"message": message, "language": language})
    assert r.status_code == 200, r.text
    return r.json()


def latin_in_cards(value, key=None, out=None):
    out = [] if out is None else out
    if key in ID_KEYS:
        return out
    if isinstance(value, dict):
        for k, v in value.items():
            latin_in_cards(v, k, out)
    elif isinstance(value, list):
        for v in value:
            latin_in_cards(v, key, out)
    elif isinstance(value, str) and LATIN.search(value):
        out.append(f"{key}={value}")
    return out


@pytest.mark.parametrize("english,mr,hi", [
    ("Stamp-duty", "मुद्रांक शुल्क", "स्टाम्प ड्यूटी"),
    ("GST on Club Membeship", "जीएसटी (क्लब सदस्यत्व शुल्क)", "जीएसटी (क्लब सदस्यता शुल्क)"),
    ("Cheque", "चेक", "चेक"),
    ("Demand Draft", "डिमांड ड्राफ्ट", "डिमांड ड्राफ्ट"),
    ("On completion of 5th slab of the building in which the said Apartment Unit is located",
     "5वा स्लॅब पूर्ण झाल्यावर", "5वां स्लैब पूरा होने पर"),
    ("On completion of the staircases, lobbies upto the floor level of the Unit",
     "जिने व मजल्यापर्यंतच्या लॉबी पूर्ण झाल्यावर", "सीढ़ियां और मंज़िल तक की लॉबी पूरा होने पर"),
    ("Before execution of Agreement (Booking amount)", "करार होण्यापूर्वी (बुकिंग रक्कम)", "एग्रीमेंट से पहले (बुकिंग राशि)"),
    ("On receipt of Occupation Certificate", "भोगवटा प्रमाणपत्र मिळाल्यावर", "अधिभोग प्रमाणपत्र मिलने पर"),
    ("Advance", "आगाऊ रक्कम", "अग्रिम राशि"),
])
def test_record_vocabulary(english, mr, hi):
    assert localize.translate_known(english, "mr") == mr
    assert localize.translate_known(english, "hi") == hi


def test_unknown_or_english_is_not_guessed():
    assert localize.translate_known("Something the glossary has never seen", "mr") is None
    assert localize.translate_known("Cheque", "en") is None


@pytest.mark.parametrize("question", ["पेमेंट शेड्यूल दाखवा", "बुकिंग रकमेचा तपशील दाखवा", "माझ्या सगळ्या पावत्या दाखवा",
                                      "माझे शेवटचे पेमेंट कधी झाले?"])
def test_marathi_cards_have_no_english_record_words(question):
    r = ask(question)
    assert r["language"] == "mr"
    assert not LATIN.findall(r["answer"]), r["answer"]
    # With the model offline only free-text receipt notes the glossary does not know may keep their English.
    assert [x for x in latin_in_cards(r["blocks"]) if not x.startswith("narration=")] == []


def test_free_text_notes_use_the_model_translation(monkeypatch):
    async def translate(messages, **_kw):
        import json
        texts = json.loads(messages[-1]["content"])
        return json.dumps({"translations": [f"नोंद {' '.join(re.findall(r'[0-9]+', t))}".strip() for t in texts]},
                          ensure_ascii=False)

    monkeypatch.setattr(chat_service, "chat_completion", translate)
    r = ask("माझ्या सगळ्या पावत्या दाखवा")
    assert latin_in_cards(r["blocks"]) == []


def test_hindi_schedule_is_in_devanagari():
    r = ask("मेरा पेमेंट शेड्यूल दिखाइए", "hi")
    assert r["language"] == "hi"
    assert latin_in_cards(r["blocks"]) == []


def test_amounts_dates_and_links_are_unchanged():
    en = ask("Show my receipts", "en")["blocks"][0]["data"]["receipts"]
    mr = ask("माझ्या पावत्या दाखवा", "mr")["blocks"][0]["data"]["receipts"]
    assert [(r["receipt_number"], r["amount_display"]) for r in en] == [(r["receipt_number"], r["amount_display"]) for r in mr]


def test_english_and_romanized_replies_are_untouched():
    r = ask("Show my payment schedule", "en")
    assert any(LATIN.search(e["title"] or "") for e in r["blocks"][0]["data"]["entries"])
    rom = ask("Maza payment schedule dakhva")
    assert rom["romanized"] is True
    assert localize.translate_known("Stamp-duty", "mr") not in str(rom["blocks"])


@pytest.mark.parametrize("question,intent", [
    ("माझा last payment कधी झाला?", I.LAST_PAYMENT),
    ("माझे booking amount किती आहे?", I.BOOKING_AMOUNT),
    ("माझी outstanding रक्कम सांगा", I.BALANCE),
    ("माझ्या सगळ्या receipts दाखवा", I.RECEIPTS),
    ("payment schedule दाखवा", I.SCHEDULE),
])
def test_mixed_marathi_english_questions(question, intent):
    r = ask(question)
    assert r["intent"] == intent
    assert r["language"] == "mr"
    assert not LATIN.findall(r["answer"]), r["answer"]


def test_model_translation_kept_only_when_numbers_survive():
    replies = {"translations": ["फ्लॅट (16वा स्लॅब पूर्ण झाल्यावर)", "भगिनी निवेदिता बँक", "चुकीचे भाषांतर"]}

    async def fake(_messages, **_kw):
        import json
        return json.dumps(replies, ensure_ascii=False)

    texts = ["Flat (On Completion of 16th Slab)", "Bhagini Nivedita Bank", "18th slab payment", "N116211484947442"]
    asyncio.run(localize._translate_free_text(texts, "mr", fake))
    assert localize._cache[(texts[0], "mr")] == "फ्लॅट (16वा स्लॅब पूर्ण झाल्यावर)"
    assert localize._cache[(texts[1], "mr")] == "भगिनी निवेदिता बँक"
    assert (texts[2], "mr") not in localize._cache  # lost the number 18: original English is kept
    assert (texts[3], "mr") not in localize._cache  # a reference code is never translated


def test_model_abbreviations_are_converted():
    async def fake(_messages, **_kw):
        return '{"translations": ["सॅनिटरी फिटिंग व GST पेमेंट"]}'

    asyncio.run(localize._translate_free_text(["Sanitary Fitting & GST Payment"], "mr", fake))
    assert localize._cache[("Sanitary Fitting & GST Payment", "mr")] == "सॅनिटरी फिटिंग व जीएसटी पेमेंट"
