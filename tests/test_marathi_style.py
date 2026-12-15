"""Marathi communication: language detection, one set of words (डिमांड लेटर, हप्ता, ग्राहक सेवा), ordinal words,
gender-neutral assistant phrases, natural sentences, and a self-contained "first payment" question after a follow-up."""
from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

import ai.chat_service as chat_service
from ai import prompts
from ai.language import detect_language
from ai.llm_client import LLMUnavailable
from main import app
from services import localize
from services.formatting import ordinal, slab_ordinal

client = TestClient(app)
LATIN = re.compile(r"[A-Za-z]{2,}")


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    async def unavailable(*_a, **_k):
        raise LLMUnavailable("test")

    monkeypatch.setattr(chat_service, "chat_completion", unavailable)
    localize._cache.clear()
    localize._failed.clear()


def ask(message, language="auto", conversation_id=None):
    body = {"message": message, "language": language}
    if conversation_id:
        body["conversation_id"] = conversation_id
    r = client.post("/api/chat", json=body)
    assert r.status_code == 200, r.text
    return r.json()


@pytest.mark.parametrize("text,code", [
    ("नमस्कार", "mr"),
    ("नमस्ते", "hi"),
    ("जीएसटी का लावला जातो?", "mr"),
    ("पुढचा हप्ता कधी भरायचा आहे?", "mr"),
    ("मी ती डाउनलोड करू शकतो का?", "mr"),
    ("GST क्यों लगाया जाता है?", "hi"),
    ("मेरा आखिरी भुगतान कब हुआ?", "hi"),
    ("मुझे रसीद चाहिए", "hi"),
])
def test_marathi_and_hindi_are_told_apart(text, code):
    assert detect_language(text).code == code


def test_ordinals():
    assert [ordinal(n, "mr") for n in (1, 2, 3, 4)] == ["पहिला", "दुसरा", "तिसरा", "चौथा"]
    assert [ordinal(n, "hi") for n in (1, 3)] == ["पहली", "तीसरी"]
    assert ordinal(25, "mr") == "25वा" and ordinal(22, "en") == "22nd" and ordinal(11, "en") == "11th"
    assert [slab_ordinal(n, "mr") for n in (1, 2, 3, 4, 5)] == ["1ला", "2रा", "3रा", "4था", "5वा"]
    assert [slab_ordinal(n, "hi") for n in (1, 2, 5)] == ["पहला", "दूसरा", "5वां"]


def test_compound_receipt_note_is_translated_item_by_item():
    note = "Flat (Pre execution, Post execution, Pinth, 1st slab, 3rd Slab and Lift wells part)"
    mr = localize.translate_known(note, "mr")
    assert mr == "फ्लॅट (करारापूर्वी, करारानंतर, प्लिंथ, 1ला स्लॅब, 3रा स्लॅब आणि लिफ्ट वेलचा भाग)"
    assert not LATIN.search(localize.translate_known(note, "hi"))
    assert localize.translate_known("Flat (Pre execution, something unknown)", "mr") is None  # left to the model


def test_greeting_is_answered_in_marathi():
    r = ask("नमस्कार")
    assert r["language"] == "mr"
    assert "नमस्कार" in r["answer"]


def test_gst_total_in_marathi():
    r = ask("जीएसटी किती आहे?")
    assert r["language"] == "mr"
    assert "एकूण" in r["answer"] and "जीएसटी" in r["answer"]
    assert not LATIN.findall(r["answer"]), r["answer"]


def test_demand_letters_use_one_word():
    r = ask("माझी डिमांड लेटर दाखवा")
    assert "डिमांड नोट" not in r["answer"]
    assert "डिमांड लेटर" in r["answer"]
    assert "आहे/आहेत" not in r["answer"]


def test_installment_uses_ordinal_words():
    r = ask("माझा तिसरा हप्ता किती आहे?")
    assert "#" not in r["answer"], r["answer"]


def test_unit_number_sentence():
    r = ask("माझा युनिट नंबर काय आहे?")
    assert "फ्लॅट (युनिट) क्रमांक" in r["answer"], r["answer"]


def test_first_payment_after_last_payment_is_a_new_question():
    last = ask("माझे शेवटचे पेमेंट कधी झाले?")
    first = ask("माझे पहिले पेमेंट कधी झाले?", conversation_id=last["conversation_id"])
    assert first["answer"] != last["answer"]
    nums = lambda t: set(re.findall(r"\d{5,}", t))  # receipt numbers
    assert not (nums(last["answer"]) and nums(last["answer"]) == nums(first["answer"])), first["answer"]


@pytest.mark.parametrize("message", ["मदत", "धन्यवाद", "माझी जुनी तक्रार दाखवा", "माझा पासवर्ड सांगा"])
def test_assistant_has_no_grammatical_gender(message):
    r = ask(message)
    assert not re.search(r"शकतो|शकते|करतो|करते(?! वेळी)", r["answer"]), r["answer"]


def test_no_latin_crm_in_marathi():
    for message in ("माझा पासवर्ड सांगा", "माझी तक्रार दाखवा"):
        assert "CRM" not in ask(message)["answer"]


def test_marathi_style_guide_reaches_the_model():
    text = prompts.language_instruction("mr", romanized=False)
    assert "डिमांड लेटर" in text and "तुम्ही" in text and "मला दाखवता येईल" in text
    assert "pavti" in prompts.language_instruction("mr", romanized=True)
    assert "डिमांड लेटर" not in prompts.language_instruction("hi", romanized=False)


@pytest.mark.parametrize("note", [
    "Part of Before & After Execution of Agreement",
    "Flat(Before Execution,After Execution,Plinth,1st Slab,3rd Slab,9th Slab and Part of Lift Wells)",
    "Stamp Duty and Registration Charges Recieved",
    "Towards the completion of 11th & 14th slab.",
    "Towards the completion of 18th slab & completion of walls & internal plaster.",
    "On Completion of Doors & Window, External plaster, elevation, Staircase lobby, Enterance lobby, Lift, "
    "part payment of waterpump",
    "At the time of poss & OTM",
])
def test_real_receipt_notes_translate_without_the_model(note):
    for lang in ("mr", "hi"):
        out = localize.translate_known(note, lang)
        assert out and not LATIN.search(out), (lang, out)


def test_first_payment_answers_the_earliest_receipt():
    r = ask("माझे पहिले पेमेंट कधी झाले?")
    assert "पहिली पावती" in r["answer"], r["answer"]


def test_marathi_why_question_is_an_explanation():
    assert chat_service.is_explanatory("जीएसटी का लावला जातो?")
    assert chat_service.is_explanatory("stamp duty ka ghetla")
    assert not chat_service.is_explanatory("जीएसटी किती आहे?")


@pytest.mark.parametrize("before,after", [
    ("तुमच्या पावत्यांबद्दल मी मदत करू शकतो.", "तुमच्या पावत्यांबद्दल मला मदत करता येईल."),
    ("मी हवामानाबद्दल माहिती देऊ शकत नाही.", "मला हवामानाबद्दल माहिती देता येत नाही."),
    ("मी पावती दाखवू शकते.", "मला पावती दाखवता येईल."),
    ("तुम्ही पीडीएफ डाउनलोड करू शकता.", "तुम्ही पीडीएफ डाउनलोड करू शकता."),  # the customer's verb is left alone
])
def test_ai_replies_are_made_gender_neutral(before, after):
    from ai.language import gender_neutral_marathi
    assert gender_neutral_marathi(before) == after


def test_style_examples_carry_no_figures():
    for romanized in (False, True):
        assert not re.search(r"₹\s?\d", prompts.language_instruction("mr", romanized=romanized))
