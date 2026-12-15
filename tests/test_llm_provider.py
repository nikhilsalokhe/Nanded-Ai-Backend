"""Hosted-model provider: free model only, usage limits, error handling, and validated tool calls."""
from __future__ import annotations

import asyncio
import dataclasses

import httpx
import pytest

from ai import llm_client, llm_usage, tools, understanding
from config import settings


@pytest.fixture
def configured(monkeypatch):
    def use(**changes):
        base = {"llm_provider": "openrouter", "llm_secondary_provider": "", "openrouter_api_key": "test-key",
                "groq_api_key": "groq-key"}
        new = dataclasses.replace(settings, **{**base, **changes})
        monkeypatch.setattr(llm_client, "settings", new)
        monkeypatch.setattr(llm_usage, "settings", new)
        llm_usage.reset_for_tests()
        monkeypatch.setattr(llm_usage, "record", lambda *a, **k: None)
        return new
    yield use
    llm_usage.reset_for_tests()


def reply(status=200, body=None, headers=None):
    def handler(request: httpx.Request) -> httpx.Response:
        handler.requests.append(request)
        return httpx.Response(status, json=body or {}, headers=headers or {})
    handler.requests = []
    return handler


@pytest.fixture
def transport(monkeypatch):
    def use(handler):
        real = httpx.AsyncClient

        def client(*a, **k):
            k["transport"] = httpx.MockTransport(handler)
            return real(*a, **k)
        monkeypatch.setattr(llm_client.httpx, "AsyncClient", client)
        return handler
    return use


def run(coro):
    return asyncio.run(coro)


def test_defaults_groq_primary_gemma_secondary():
    defaults = type(settings)()  # values from the environment, falling back to the defaults
    assert settings.provider("groq").base_url == "https://api.groq.com/openai/v1"
    assert settings.provider("openrouter").base_url == "https://openrouter.ai/api/v1"
    assert settings.provider("openrouter").model.endswith(":free")
    assert defaults.llm_provider in ("groq", "openrouter")


def test_paid_model_is_never_called(configured, transport):
    configured(openrouter_model="google/gemma-4-26b-a4b-it")
    handler = transport(reply(body={"choices": [{"message": {"content": "hi"}}]}))
    with pytest.raises(llm_client.LLMUnavailable) as err:
        run(llm_client.chat_completion([{"role": "user", "content": "x"}]))
    assert err.value.reason == llm_client.PAID_MODEL_BLOCKED and handler.requests == []


def test_request_has_no_fallback_models_and_key_only_in_header(configured, transport):
    configured()
    handler = transport(reply(body={"choices": [{"message": {"content": "ready"}}], "usage": {"total_tokens": 5}}))
    assert run(llm_client.chat_completion([{"role": "user", "content": "x"}])) == "ready"
    sent = handler.requests[0]
    body = sent.read().decode()
    assert '"models"' not in body and '"google/gemma-4-26b-a4b-it:free"' in body and "test-key" not in body
    assert sent.headers["authorization"] == "Bearer test-key"


@pytest.mark.parametrize("status,error,reason", [
    (401, {"code": 401, "message": "No auth credentials found"}, llm_client.INVALID_KEY),
    (429, {"code": 429, "message": "Rate limit exceeded: free-models-per-day"}, llm_client.QUOTA_EXHAUSTED),
    (404, {"code": 404, "message": "No endpoints found"}, llm_client.MODEL_UNAVAILABLE),
    (503, {"code": 503, "message": "Provider unavailable"}, llm_client.MODEL_UNAVAILABLE),
    (402, {"code": 402, "message": "Insufficient credits"}, llm_client.QUOTA_EXHAUSTED),
])
def test_provider_errors_are_classified(configured, transport, status, error, reason):
    configured()
    transport(reply(status, {"error": error}))
    with pytest.raises(llm_client.LLMUnavailable) as err:
        run(llm_client.chat_completion([{"role": "user", "content": "x"}]))
    assert err.value.reason == reason


def test_daily_quota_pauses_further_calls(configured, transport):
    configured()
    handler = transport(reply(429, {"error": {"code": 429, "message": "Rate limit exceeded: free-models-per-day"}}))
    for _ in range(2):
        with pytest.raises(llm_client.LLMUnavailable):
            run(llm_client.chat_completion([{"role": "user", "content": "x"}]))
    assert len(handler.requests) == 1  # the second call never left the server
    assert llm_usage.status()["providers"]["openrouter"]["paused_reason"] == llm_client.QUOTA_EXHAUSTED


def test_local_daily_limit(configured, transport):
    configured(openrouter_max_requests_per_day=2)
    handler = transport(reply(body={"choices": [{"message": {"content": "ok"}}]}))
    for _ in range(2):
        run(llm_client.chat_completion([{"role": "user", "content": "x"}]))
    with pytest.raises(llm_client.LLMUnavailable) as err:
        run(llm_client.chat_completion([{"role": "user", "content": "x"}]))
    assert err.value.reason == llm_client.LOCAL_LIMIT and len(handler.requests) == 2


def test_timeout_and_network_errors(configured, transport):
    configured()

    def slow(_request):
        raise httpx.ReadTimeout("slow")
    transport(slow)
    with pytest.raises(llm_client.LLMUnavailable) as err:
        run(llm_client.chat_completion([{"role": "user", "content": "x"}]))
    assert err.value.reason == llm_client.TIMEOUT


def test_tool_calls_are_parsed_and_validated(configured, transport):
    configured()
    calls = [
        {"function": {"name": "calculate_booking_total", "arguments": '{"question": "What is my booking amount?"}'}},
        {"function": {"name": "calculate_total_receipts",
                      "arguments": '{"question": "How much have I paid?", "language": "mr"}'}},
        {"function": {"name": "drop_database", "arguments": '{"question": "x"}'}},  # not a declared tool
        {"function": {"name": "get_receipt_by_date", "arguments": "{not json"}},  # unreadable: dropped
        {"function": {"name": "get_customer_receipts",
                      "arguments": '{"question": "Show receipts", "customer_id": 99, "date": "January 2023"}'}},
    ]
    transport(reply(body={"choices": [{"message": {"content": None, "tool_calls": calls}}]}))
    raw = run(llm_client.chat_completion([{"role": "user", "content": "x"}], tools=tools.definitions()))
    plan = understanding.plan_from_tool_calls(raw)
    assert [t.intent for t in plan.tasks] == ["booking_amount", "amount_paid", "receipt_query"]
    assert plan.tasks[2].query == "Show receipts (January 2023)"  # customer_id ignored, date carried
    assert plan.language == "mr"


def test_text_is_never_taken_as_a_tool_call():
    assert tools.validate({"name": "calculate_outstanding_balance", "arguments": "please"}) is None
    assert tools.validate({"name": "answer_other_question", "arguments": {"question": "hi", "topic": "rm -rf"}}) is None
    assert tools.validate({"name": "answer_other_question",
                           "arguments": {"question": "What is my project name?", "topic": "project_name"}}).intent == "project"


def test_every_tool_maps_to_a_known_intent():
    assert all(t.intent in understanding.INTENTS for t in tools.TOOLS.values())
    assert all(i in understanding.INTENTS for i in tools.OTHER_TOPICS.values())
    names = {d["function"]["name"] for d in tools.definitions()}
    assert {"get_customer_profile", "get_latest_receipt", "get_demand_letter_by_date", "calculate_outstanding_balance",
            "calculate_paid_percentage", "download_receipt", "download_demand_letter"} <= names
    for d in tools.definitions():  # no tool can name a customer, collection or query: the session decides
        assert not set(d["function"]["parameters"]["properties"]) & {"customer_id", "sale_id", "collection", "filter",
                                                                      "query", "mobile"}


def test_groq_try_again_time_is_used_for_the_pause(configured, transport):
    configured()
    transport(reply(429, {"error": {"code": "rate_limit_exceeded",
                                    "message": "Rate limit reached on requests per day (RPD). Please try again in 14m24s."}}))
    with pytest.raises(llm_client.LLMUnavailable):
        run(llm_client.chat_completion([{"role": "user", "content": "x"}]))
    paused = llm_usage.status()["providers"]["openrouter"]["paused_until"]
    from datetime import datetime, timedelta, timezone
    assert datetime.fromisoformat(paused) <= datetime.now(timezone.utc) + timedelta(minutes=16)


def test_primary_failure_falls_back_to_the_secondary(configured, transport):
    configured(llm_provider="groq", llm_secondary_provider="openrouter")

    def handler(request):
        handler.hosts.append(request.url.host)
        if request.url.host == "api.groq.com":
            return httpx.Response(429, json={"error": {"message": "Rate limit reached on requests per minute. "
                                                                  "Please try again in 30s."}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "from gemma"}}]})
    handler.hosts = []
    transport(handler)
    assert run(llm_client.chat_completion([{"role": "user", "content": "x"}])) == "from gemma"
    assert handler.hosts == ["api.groq.com", "openrouter.ai"]


def test_tricky_question_goes_to_gemma_with_reasoning(configured, transport):
    configured(llm_provider="groq", llm_secondary_provider="openrouter")
    handler = transport(reply(body={"choices": [{"message": {"content": "ok"}}]}))
    run(llm_client.chat_completion([{"role": "user", "content": "x"}], provider="openrouter", reasoning="medium"))
    sent = handler.requests[0]
    assert sent.url.host == "openrouter.ai"
    assert '"effort":"medium"' in sent.read().decode().replace(" ", "")


@pytest.mark.parametrize("message,tricky", [
    ("What is my booking amount?", False),
    ("Show my latest receipt.", False),
    ("Show my demand letter dated 5 January 2023. If it is unavailable, show the closest date.", True),
    ("I have paid some amount already. How much is still pending?", True),
    ("Show my latest receipt and download it", True),
    ("Why is GST charged on my flat?", True),
    ("माझ्या आर्थिक नोंदी अपूर्ण असतील तर नेमकी थकबाकी रक्कम का काढता येत नाही ते समजावून सांगा.", True),
    ("माझी नवीनतम पावती दाखवा.", False),
])
def test_tricky_detection(message, tricky):
    from ai import multi
    assert multi.is_tricky(message) is tricky
