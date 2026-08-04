import asyncio

from utils.llm_client import OpenRouterClient, _clamp, _extract_json, _news_sentiment_schema
from utils.store import Store


def make_client(api_key=None):
    return OpenRouterClient(store=Store(":memory:"), api_key=api_key)


def run(coro):
    return asyncio.run(coro)


# ── Disabled client: every method is a safe no-op ──
def test_disabled_without_api_key():
    client = make_client(api_key=None)
    assert client.enabled is False
    assert run(client.call_json("t", "s", "u", lambda x: x)) is None
    assert run(client.call_json_self_consistent("t", "s", "u", lambda x: x, lambda a, b: True)) is None
    assert run(client.classify_news_sentiment(["headline"])) is None


def test_disabled_client_never_writes_llm_calls():
    client = make_client(api_key=None)
    run(client.call_json("t", "s", "u", lambda x: x))
    assert client.store.count_llm_calls_today() == 0


def test_enabled_with_api_key():
    client = make_client(api_key="fake-key-123")
    assert client.enabled is True


def test_health_snapshot_disabled():
    client = make_client(api_key=None)
    health = client.health()
    assert health == {
        "enabled": False, "calls_today": 0,
        "daily_limit_hint": 1000, "circuit_tripped": [],
        "account_blocked": False, "account_block_reason": "",
    }


# ── Budget ──
def test_budget_reflects_store_count():
    client = make_client(api_key="fake-key")
    assert run(client.remaining_budget()) == 1000
    client.store.add_llm_call("model-a", "news_sentiment", True)
    assert run(client.remaining_budget()) == 999
    assert run(client.has_budget(reserve=999)) is True
    assert run(client.has_budget(reserve=1000)) is False


# ── Circuit breaker ──
def test_circuit_breaker_trips_after_n_failures():
    client = make_client(api_key="fake-key")
    assert client._is_circuit_open("bad-model") is False
    for _ in range(3):
        client._record_result("bad-model", False)
    assert client._is_circuit_open("bad-model") is True
    assert "bad-model" in client.circuit_status()


def test_circuit_breaker_resets_on_success():
    client = make_client(api_key="fake-key")
    client._record_result("flaky-model", False)
    client._record_result("flaky-model", False)
    client._record_result("flaky-model", True)   # resets fail count
    client._record_result("flaky-model", False)
    client._record_result("flaky-model", False)
    assert client._is_circuit_open("flaky-model") is False  # only 2 consecutive since reset


# ── JSON parsing / schema helpers (no network) ──
def test_extract_json_plain():
    assert _extract_json('{"a": 1}') == {"a": 1}


def test_extract_json_strips_markdown_fence():
    assert _extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_extract_json_malformed_returns_none():
    assert _extract_json("not json at all") is None
    assert _extract_json(None) is None
    assert _extract_json("") is None


def test_clamp_bounds_values():
    assert _clamp(5.0) == 1.0
    assert _clamp(-5.0) == -1.0
    assert _clamp(0.3) == 0.3
    assert _clamp("garbage") == 0.0
    assert _clamp(None) == 0.0


def test_news_sentiment_schema_clamps_out_of_range():
    result = _news_sentiment_schema({"Bitcoin surges": 5.0, "Market crashes": -99})
    assert result == {"Bitcoin surges": 1.0, "Market crashes": -1.0}


def test_news_sentiment_schema_rejects_non_dict():
    assert _news_sentiment_schema(["not", "a", "dict"]) is None
    assert _news_sentiment_schema({}) is None


# ── call_json integration: fallback chain, circuit breaker, budget skip ──
# _chat_completion is monkeypatched directly -- no real network in these tests.
def test_call_json_falls_through_to_next_model_on_malformed_json():
    client = make_client(api_key="fake-key")
    client._model_cache["fast"] = (float("inf"), ["flaky-model", "good-model"])
    calls = []

    async def fake_chat(model, system, user, timeout=20.0):
        calls.append(model)
        return "not json at all" if model == "flaky-model" else '{"ok": true}'
    client._chat_completion = fake_chat

    result = run(client.call_json("t", "s", "u", lambda p: p if p.get("ok") else None, tier="fast"))
    assert result == {"ok": True}
    assert calls == ["flaky-model", "good-model"]
    assert client._fail_counts.get("flaky-model", 0) == 1


def test_call_json_skips_circuit_tripped_model():
    client = make_client(api_key="fake-key")
    client._model_cache["fast"] = (float("inf"), ["bad-model", "good-model"])
    client._tripped_until["bad-model"] = float("inf")   # permanently open for this test

    async def fake_chat(model, system, user, timeout=20.0):
        assert model != "bad-model", "circuit-tripped model must never be called"
        return '{"ok": true}'
    client._chat_completion = fake_chat

    result = run(client.call_json("t", "s", "u", lambda p: p if p.get("ok") else None, tier="fast"))
    assert result == {"ok": True}


def test_call_json_skips_http_when_budget_exhausted():
    client = make_client(api_key="fake-key")
    for i in range(1000):
        client.store.add_llm_call(f"m{i}", "x", True)   # exhaust the daily hint budget

    called = False

    async def fake_chat(*args, **kwargs):
        nonlocal called
        called = True
        return "{}"
    client._chat_completion = fake_chat
    client._model_cache["fast"] = (float("inf"), ["model-a"])

    assert run(client.call_json("t", "s", "u", lambda p: p, tier="fast")) is None
    assert called is False


def test_call_json_returns_none_when_all_models_fail():
    client = make_client(api_key="fake-key")
    client._model_cache["fast"] = (float("inf"), ["m1", "m2"])

    async def always_bad(*args, **kwargs):
        return "not json"
    client._chat_completion = always_bad

    assert run(client.call_json("t", "s", "u", lambda p: p, tier="fast")) is None
    assert client._fail_counts["m1"] == 1 and client._fail_counts["m2"] == 1


def test_model_pool_uses_env_override(monkeypatch):
    client = make_client(api_key="fake-key")
    monkeypatch.setenv("OPENROUTER_COUNCIL_MODELS", "m1, m2, m3")
    assert run(client.model_pool(max_models=2)) == ["m1", "m2"]


def test_call_json_model_pins_single_model():
    client = make_client(api_key="fake-key")
    called = []

    async def fake_chat(model, system, user, timeout=20.0):
        called.append(model)
        return '{"ok": true}'
    client._chat_completion = fake_chat

    result = run(client.call_json_model("council", "model-a", "s", "u",
                                        lambda p: p if p.get("ok") else None))
    assert result == {"ok": True}
    assert called == ["model-a"]


def test_call_json_model_fallback_replaces_bad_model():
    client = make_client(api_key="fake-key")
    called = []

    async def fake_chat(model, system, user, timeout=20.0):
        called.append(model)
        return "not json" if model == "bad-model" else '{"ok": true}'
    client._chat_completion = fake_chat

    packed = run(client.call_json_model_fallback(
        task="council",
        models=["bad-model", "good-model"],
        system="s",
        user="u",
        schema_validator=lambda p: p if p.get("ok") else None,
        max_attempts=2,
    ))

    assert packed["result"] == {"ok": True}
    assert packed["model"] == "good-model"
    assert called == ["bad-model", "good-model"]
    assert packed["attempts"] == [
        {"model": "bad-model", "ok": False, "reason": "invalid_json"},
        {"model": "good-model", "ok": True, "reason": "ok"},
    ]
