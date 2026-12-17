"""Conversation memory: follow-ups ("it", "the second one"), editing a sent message, isolation."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import ai.chat_service as chat_service
from ai.llm_client import LLMUnavailable
from config import settings
from main import app
from tests.mongo_fixtures import PROJECT

pytestmark = pytest.mark.real_auth


@pytest.fixture(autouse=True)
def no_llm(monkeypatch):
    async def _down(*_a, **_k):
        raise LLMUnavailable("offline in tests")
    monkeypatch.setattr(chat_service, "chat_completion", _down)


@pytest.fixture
def c() -> TestClient:
    client = TestClient(app)
    client.post("/api/auth/verify-property", json={"project": PROJECT, "building": "A", "floor": "01st Floor", "unit": "A-101"})
    assert client.post("/api/auth/verify-otp", json={"otp": settings.demo_otp}).status_code == 200
    return client


class Chat:
    def __init__(self, client: TestClient):
        self.c, self.id, self.last = client, None, None

    def say(self, message: str, language: str = "auto") -> dict:
        body = {"message": message, "language": language}
        if self.id:
            body["conversation_id"] = self.id
        r = self.c.post("/api/chat", json=body)
        assert r.status_code == 200, r.text
        self.last = r.json()
        self.id = self.last["conversation_id"]
        return self.last


def doc_items(body: dict) -> list[dict]:
    return [i for b in body["blocks"] if b["type"] == "documents" for i in b["data"]["items"]]


def receipt_no(body: dict) -> str:
    cards = [b["data"]["receipt_number"] for b in body["blocks"] if b["type"] == "receipt"]
    return cards[0] if cards else doc_items(body)[0]["number"]


# Receipts in the test record, newest first: 500103 (20 Mar), 500102 (15 Feb), 500101 (10 Jan)


def test_latest_receipt_then_download_it(c):
    chat = Chat(c)
    assert receipt_no(chat.say("Show my latest receipt")) == "500103"
    body = chat.say("Download it")
    [item] = doc_items(body)
    assert item["number"] == "500103"
    assert item["url"] == "/api/receipts/500103/download"
    assert item["demonstration_copy"] is True
    r = c.get(item["url"])
    assert r.status_code == 200 and r.headers["content-disposition"] == 'attachment; filename="Receipt_500103.pdf"'


def test_field_questions_about_it(c):
    chat = Chat(c)
    chat.say("Show my latest receipt")
    assert "20 Mar 2024" in chat.say("What is its date?")["answer"]
    assert "Cheque" in chat.say("How was it paid?")["answer"]
    assert "Other Bank" in chat.say("Which bank was it?")["answer"]


def test_ordinals_refer_to_list_shown(c):
    chat = Chat(c)
    listing = chat.say("Show all my receipts")
    assert any(b["type"] == "receipts" for b in listing["blocks"])
    assert receipt_no(chat.say("Open the second one")) == "500102"
    assert receipt_no(chat.say("Download it")) == "500102"
    assert receipt_no(chat.say("previous one")) == "500101"
    assert receipt_no(chat.say("next one")) == "500102"
    assert "only 3" in chat.say("show the fifth one")["answer"]


def test_download_all_from_list(c):
    chat = Chat(c)
    chat.say("Show all my receipts")
    assert [i["number"] for i in doc_items(chat.say("download them all as pdf"))] == ["500103", "500102", "500101"]


def test_new_subject_is_not_hijacked(c):
    chat = Chat(c)
    chat.say("Show my latest receipt")
    body = chat.say("Show my first receipt")
    assert receipt_no(body) == "500101"
    body = chat.say("What is my total GST?")
    assert body["intent"] != "receipt_followup"


def test_installment_followup(c):
    chat = Chat(c)
    body = chat.say("How much is the third installment?")
    assert "₹3,00,000" in body["answer"]
    assert "₹15,000" in chat.say("What about GST?")["answer"]
    assert "Jan 2024" in chat.say("When is it due?")["answer"]


def test_demand_followup(c):
    chat = Chat(c)
    body = chat.say("Show my demand notes")
    [item] = doc_items(body)
    assert item["demonstration_copy"] is True
    body = chat.say("download it")
    assert doc_items(body)[0]["url"] == item["url"]
    pdf = c.get(item["url"])
    assert pdf.status_code == 200
    assert "15 Feb 2024" in chat.say("what is its due date?")["answer"]


def test_next_payment_after_a_list_is_a_new_question(c):
    # "next" here means the next payment, not the next item of the list just shown.
    chat = Chat(c)
    chat.say("Show my demand notes")
    body = chat.say("What is my next payment date?")
    assert body["intent"] == "next_due"
    assert "Which one do you mean" not in body["answer"]
    assert body["answer"].startswith("Your next payment is due on 14 Jan 2024: installment 4 of 4")


def test_marathi_and_hindi_followups(c):
    chat = Chat(c)
    chat.say("माझी शेवटची पावती दाखवा")
    body = chat.say("ती डाउनलोड करा")
    assert body["language"] == "mr" and doc_items(body)[0]["number"] == "500103"
    chat2 = Chat(c)
    chat2.say("मेरी सभी रसीदें दिखाइए")
    assert receipt_no(chat2.say("दूसरी वाली दिखाइए")) == "500102"


def test_context_survives_greeting(c):
    chat = Chat(c)
    chat.say("Show my latest receipt")
    chat.say("thanks")
    assert doc_items(chat.say("download it"))[0]["number"] == "500103"


def test_edit_reprocesses_and_recalculates_context(c):
    """The prompt's example: edit to "Show my second receipt", then "Download it" gives the second receipt."""
    chat = Chat(c)
    first = chat.say("Show my latest receipt")
    chat.say("Download it")
    conv = c.get(f"/api/conversations/{chat.id}").json()
    assert len(conv["messages"]) == 4
    user_msg = conv["messages"][0]

    r = c.patch(f"/api/conversations/{chat.id}/messages/{user_msg['id']}",
                json={"content": "Show my second receipt"})
    assert r.status_code == 200, r.text
    conv = r.json()
    assert [m["role"] for m in conv["messages"]] == ["user", "assistant"]  # later turns belonged to the old question
    assert conv["messages"][0]["content"] == "Show my second receipt"
    assert conv["messages"][0]["edited_at"] is not None
    assert conv["messages"][0]["id"] == user_msg["id"]
    new_answer = conv["messages"][1]
    assert new_answer["content"] != first["answer"]
    assert receipt_no(new_answer) == "500102"

    assert doc_items(chat.say("Download it"))[0]["number"] == "500102"


def test_edit_middle_message_uses_earlier_context(c):
    chat = Chat(c)
    chat.say("Show all my receipts")
    chat.say("open the first one")
    conv = c.get(f"/api/conversations/{chat.id}").json()
    second_user = conv["messages"][2]
    conv = c.patch(f"/api/conversations/{chat.id}/messages/{second_user['id']}", json={"content": "open the third one"}).json()
    assert receipt_no(conv["messages"][-1]) == "500101"


def test_edit_rejects_assistant_or_unknown_message(c):
    chat = Chat(c)
    chat.say("hello")
    conv = c.get(f"/api/conversations/{chat.id}").json()
    assistant = conv["messages"][1]["id"]
    assert c.patch(f"/api/conversations/{chat.id}/messages/{assistant}", json={"content": "x"}).status_code == 404
    assert c.patch(f"/api/conversations/{chat.id}/messages/nope", json={"content": "x"}).status_code == 404


def test_conversation_crud(c):
    created = c.post("/api/conversations")
    assert created.status_code == 201
    cid = created.json()["id"]
    chat = Chat(c)
    chat.id = cid
    chat.say("Show my latest receipt")
    listed = c.get("/api/conversations").json()["conversations"]
    assert listed[0]["id"] == cid and listed[0]["title"] == "Show my latest receipt"
    assert listed[0]["message_count"] == 2
    assert c.delete(f"/api/conversations/{cid}").status_code == 204
    assert c.get(f"/api/conversations/{cid}").status_code == 404


def test_new_conversation_has_no_context(c):
    chat = Chat(c)
    chat.say("Show my latest receipt")
    other = Chat(c)
    body = other.say("Download it")
    assert not doc_items(body) or len(doc_items(body)) > 1  # no single receipt is assumed


def test_stored_messages_record_context(mongo, c):
    chat = Chat(c)
    chat.say("Show my latest receipt")
    doc = mongo[settings.mongodb_database][settings.conversations_collection].find_one({"_id": chat.id})
    assert doc["sale_id"] == 5001
    assert doc["active_context"]["entity_type"] == "receipt"
    assert doc["active_context"]["entity_id"] == "500103"
    m = doc["messages"][1]
    assert {"id", "role", "content", "created_at", "context", "intent"} <= set(m)


def test_long_history_is_summarised():
    from services.conversation_service import RECENT_TURNS, _history
    msgs = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(30)]
    h = _history(msgs)
    assert len(h) == RECENT_TURNS + 1
    assert h[0]["content"].startswith("(Earlier in this conversation")
    assert "m0" in h[0]["content"]
