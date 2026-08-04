import asyncio

import numpy as np

from utils.hypothesis_search import (
    HypothesisSearch, build_and_verify, conditions_fingerprint,
    random_candidate, render_strategy_text,
)


def run(coro):
    return asyncio.run(coro)


# ── Round-trip property test: this is the load-bearing guarantee ──
def test_random_candidate_round_trips_for_many_seeds():
    rng = np.random.default_rng(123)
    for _ in range(300):
        candidate = random_candidate(rng)
        verified = build_and_verify(candidate)
        assert verified is not None, \
            f"round-trip failed for {candidate} -> {render_strategy_text(candidate)!r}"
        assert verified["action"] == candidate["action"]
        assert conditions_fingerprint(verified["conditions"]) == \
            conditions_fingerprint(candidate["conditions"])


def test_render_strategy_text_rsi():
    candidate = {"action": "buy", "conditions": [
        {"metric": "rsi", "timeframe": "4h", "operator": "lt", "value": 30.0}]}
    text = render_strategy_text(candidate)
    assert "RSI(4h)" in text and "<" in text and "30.0" in text


def test_render_strategy_text_price_vs_ema_single_relation():
    candidate = {"action": "buy", "conditions": [
        {"metric": "price_vs_ema", "timeframe": "1h", "period": 50, "relation": "above"}]}
    verified = build_and_verify(candidate)
    assert verified["conditions"] == [
        {"metric": "price_vs_ema", "timeframe": "1h", "period": 50, "relation": "above"}]


def test_render_strategy_text_ema_cross_forces_4h_regardless():
    candidate = {"action": "sell", "conditions": [
        {"metric": "ema_cross", "timeframe": "4h", "relation": "death_cross"}]}
    verified = build_and_verify(candidate)
    assert verified["conditions"][0]["timeframe"] == "4h"


def test_render_strategy_text_sell_action():
    candidate = {"action": "sell", "conditions": [
        {"metric": "macd", "timeframe": "1h", "relation": "bearish"}]}
    verified = build_and_verify(candidate)
    assert verified["action"] == "sell"


def test_build_and_verify_rejects_empty_conditions():
    assert build_and_verify({"action": "buy", "conditions": []}) is None


# ── Random search (always available, zero LLM dependency) ──
def test_random_batch_returns_deduplicated_candidates():
    batch = HypothesisSearch(backtester=None).random_batch(10, seed=42)
    assert 0 < len(batch) <= 10
    fingerprints = {conditions_fingerprint(c["conditions"]) + (c["action"],) for c in batch}
    assert len(fingerprints) == len(batch)


def test_random_batch_is_deterministic_for_a_given_seed():
    a = HypothesisSearch(backtester=None).random_batch(5, seed=7)
    b = HypothesisSearch(backtester=None).random_batch(5, seed=7)
    assert [c["raw"] for c in a] == [c["raw"] for c in b]


# ── search(): gating logic with a stub backtester (no CPU/network cost) ──
class FakeBacktester:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def run_walk_forward(self, strategy, symbols):
        self.calls.append((strategy, symbols))
        return self.results.pop(0) if self.results else None


def _wf_report(passed, test_pf=1.5, test_trades=15, train_pf=1.2, train_trades=20):
    return {
        "train": {"profit_factor": train_pf, "trades": train_trades},
        "test": {"profit_factor": test_pf, "trades": test_trades},
        "passed": passed,
        "symbols": ["BTC/USDT"],
    }


def _verified_candidates(n):
    return [build_and_verify(random_candidate(np.random.default_rng(i))) for i in range(n)]


def test_search_returns_only_passing_candidates_without_llm():
    fake_bt = FakeBacktester([_wf_report(True), _wf_report(False), _wf_report(True)])
    search = HypothesisSearch(fake_bt, llm_client=None)
    search.random_batch = lambda n, seed=None: _verified_candidates(3)

    passing = run(search.search(["BTC/USDT"], {}, n_candidates=3))
    assert len(passing) == 2
    assert all(p["source"] == "random" for p in passing)
    assert all("strategy_text" in p and "walk_forward" in p and "strategy" in p for p in passing)
    assert len(fake_bt.calls) == 3   # every verified candidate was backtested


def test_search_never_calls_backtester_when_no_candidates_verify():
    class NoisyBacktester:
        def run_walk_forward(self, strategy, symbols):
            raise AssertionError("should not be called with zero candidates")

    search = HypothesisSearch(NoisyBacktester(), llm_client=None)
    search.random_batch = lambda n, seed=None: []
    assert run(search.search(["BTC/USDT"], {}, n_candidates=3)) == []


def test_llm_batch_empty_without_llm_client():
    search = HypothesisSearch(backtester=None, llm_client=None)
    assert run(search.llm_batch({}, 3)) == []


# ── llm_batch: schema validation, clamping, grounding (no real network) ──
class FakeLLMClient:
    def __init__(self, response):
        self.response = response
        self.calls = []

    async def call_json(self, task, system, user, schema_validator, tier="fast", max_models=3):
        self.calls.append({"task": task, "tier": tier, "user": user})
        try:
            return schema_validator(self.response)
        except Exception:
            return None


def test_llm_batch_returns_round_trip_verified_candidates():
    response = [
        {"action": "buy", "conditions": [
            {"metric": "rsi", "timeframe": "1h", "operator": "lt", "value": 25}]},
        {"action": "sell", "conditions": [
            {"metric": "macd", "timeframe": "4h", "relation": "bearish"}]},
    ]
    llm = FakeLLMClient(response)
    result = run(HypothesisSearch(backtester=None, llm_client=llm).llm_batch({}, n=2))
    assert len(result) == 2
    assert llm.calls[0]["tier"] == "capable"


def test_llm_batch_discards_invalid_metric_but_keeps_valid_sibling():
    response = [{"action": "buy", "conditions": [
        {"metric": "made_up_indicator", "timeframe": "1h", "value": 5},   # bogus -> dropped
        {"metric": "rsi", "timeframe": "1h", "operator": "lt", "value": 30},
    ]}]
    llm = FakeLLMClient(response)
    result = run(HypothesisSearch(backtester=None, llm_client=llm).llm_batch({}, n=1))
    assert len(result) == 1
    assert result[0]["conditions"] == [
        {"metric": "rsi", "timeframe": "1h", "operator": "lt", "value": 30.0}]


def test_llm_batch_clamps_out_of_range_rsi_value():
    response = [{"action": "buy", "conditions": [
        {"metric": "rsi", "timeframe": "1h", "operator": "lt", "value": 500}]}]
    llm = FakeLLMClient(response)
    result = run(HypothesisSearch(backtester=None, llm_client=llm).llm_batch({}, n=1))
    assert result[0]["conditions"][0]["value"] == 100.0


def test_llm_batch_empty_when_llm_returns_none():
    class NoResultLLM:
        async def call_json(self, *a, **kw):
            return None
    result = run(HypothesisSearch(backtester=None, llm_client=NoResultLLM()).llm_batch({}, n=3))
    assert result == []


def test_llm_batch_grounds_prompt_in_real_profile_data_not_recalled_facts():
    llm = FakeLLMClient([])
    profile = {("BTC/USDT", "trend_pullback"): {"trades": 20, "profit_factor": 0.5}}
    run(HypothesisSearch(backtester=None, llm_client=llm).llm_batch(profile, n=2))
    assert "BTC/USDT" in llm.calls[0]["user"]
    assert "trend_pullback" in llm.calls[0]["user"]
