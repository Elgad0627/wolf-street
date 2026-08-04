import asyncio

from agents.gatekeeper import GatekeeperAgent, _validate_gatekeeper_response


def run(coro):
    return asyncio.run(coro)


class FakeLLM:
    enabled = True

    def __init__(self, response=None, raises=False):
        self.response = response
        self.raises = raises
        self.calls = []

    async def call_json(self, task, system, user, schema_validator, tier="capable", max_models=2):
        self.calls.append({
            "task": task,
            "system": system,
            "user": user,
            "tier": tier,
            "max_models": max_models,
        })
        if self.raises:
            raise RuntimeError("llm down")
        return schema_validator(self.response) if self.response is not None else None


def candidate():
    return {
        "symbol": "BTC/USDT",
        "action": "buy",
        "source": "strategy_b",
        "exit_model": "fixed_grid",
        "confidence": 0.82,
    }


def context(news_score=0.0, news_impact="neutral", chart_trends=None):
    chart_trends = chart_trends or {"4h": "bullish", "1h": "bullish", "15m": "neutral"}
    return {
        "news_report": {
            "available": True,
            "sentiment": news_score,
            "score": news_score,
            "impact": news_impact,
            "top_headline": "test headline",
        },
        "chart": {
            tf: {"trend": trend, "score": 0.5 if trend == "bullish" else -0.5 if trend == "bearish" else 0.0}
            for tf, trend in chart_trends.items()
        },
    }


def test_schema_maps_reject_to_veto_and_clamps():
    parsed = _validate_gatekeeper_response({
        "verdict": "reject_trade",
        "confidence": 2.5,
        "reason": "bad fakeout",
        "risk_flags": ["late", "news shock"],
    })
    assert parsed["verdict"] == "VETO"
    assert parsed["confidence"] == 1.0
    assert parsed["risk_flags"] == ["late", "news shock"]


def test_gatekeeper_confident_veto_blocks(monkeypatch):
    monkeypatch.setenv("GATEKEEPER_ENABLED", "1")
    monkeypatch.setenv("GATEKEEPER_MIN_VETO_CONFIDENCE", "0.65")
    llm = FakeLLM({"verdict": "VETO", "confidence": 0.9, "reason": "news shock"})
    gate = GatekeeperAgent(llm)

    result = run(gate.allow({**candidate(), "trend_4h": "UP"}, context()))

    assert result["allowed"] is False
    assert result["decision"] == "VETO"
    assert result["fail_open"] is False
    assert "news shock" in result["reason"]
    assert llm.calls and llm.calls[0]["task"] == "strategy_b_gatekeeper"


def test_gatekeeper_low_confidence_veto_allows(monkeypatch):
    monkeypatch.setenv("GATEKEEPER_ENABLED", "1")
    monkeypatch.setenv("GATEKEEPER_MIN_VETO_CONFIDENCE", "0.65")
    llm = FakeLLM({"verdict": "VETO", "confidence": 0.4, "reason": "not sure"})
    gate = GatekeeperAgent(llm)

    result = run(gate.allow({**candidate(), "trend_4h": "UP"}, context()))

    assert result["allowed"] is True
    assert result["decision"] == "ALLOW"
    assert result["fail_open"] is False
    assert result["confidence"] == 0.4


def test_gatekeeper_unavailable_llm_fail_open(monkeypatch):
    monkeypatch.setenv("GATEKEEPER_ENABLED", "1")
    gate = GatekeeperAgent(None)

    result = run(gate.allow({**candidate(), "trend_4h": "UP"}, context()))

    assert result["allowed"] is True
    assert result["fail_open"] is True
    assert result["reason"] == "llm_unavailable_fail_open"


def test_gatekeeper_llm_exception_fail_open(monkeypatch):
    monkeypatch.setenv("GATEKEEPER_ENABLED", "1")
    gate = GatekeeperAgent(FakeLLM(raises=True))

    result = run(gate.allow({**candidate(), "trend_4h": "UP"}, context()))

    assert result["allowed"] is True
    assert result["fail_open"] is True
    assert result["reason"] == "llm_exception_fail_open"


def test_gatekeeper_sends_sanity_check_to_llm(monkeypatch):
    monkeypatch.setenv("GATEKEEPER_ENABLED", "1")
    llm = FakeLLM({"verdict": "ALLOW", "confidence": 0.7, "reason": "neutral news, aligned"})
    gate = GatekeeperAgent(llm)

    ctx = context(news_score=0.0)
    ctx["market_brief"] = {"schema_version": 1, "candidate": {"symbol": "BTC/USDT"}}

    result = run(gate.allow({**candidate(), "trend_4h": "UP"}, ctx))

    assert result["allowed"] is True
    assert result["sanity_check"]["news_bias"] == "neutral"
    assert llm.calls
    assert '"sanity_check"' in llm.calls[0]["user"]
    assert '"market_brief"' in llm.calls[0]["user"]
    assert "structured snapshot" in llm.calls[0]["system"]


def test_gatekeeper_hard_vetoes_strong_adverse_news(monkeypatch):
    monkeypatch.setenv("GATEKEEPER_ENABLED", "1")
    gate = GatekeeperAgent(None)

    result = run(gate.allow({**candidate(), "trend_4h": "UP"}, context(news_score=-0.6, news_impact="panic")))

    assert result["allowed"] is False
    assert result["decision"] == "VETO"
    assert "strong_adverse_news" in result["reason"]


def test_gatekeeper_hard_vetoes_chart_context_against_trade(monkeypatch):
    monkeypatch.setenv("GATEKEEPER_ENABLED", "1")
    gate = GatekeeperAgent(None)

    result = run(gate.allow(
        {**candidate(), "trend_4h": "UP"},
        context(chart_trends={"4h": "bearish", "1h": "bearish", "15m": "bearish"}),
    ))

    assert result["allowed"] is False
    assert result["decision"] == "VETO"
    assert "chart_context_strongly_against_long" in result["reason"]


def test_gatekeeper_hard_vetoes_unconfirmed_4h_opposition(monkeypatch):
    monkeypatch.setenv("GATEKEEPER_ENABLED", "1")
    monkeypatch.setenv("GATEKEEPER_VETO_UNCONFIRMED_4H_OPPOSITION", "1")
    gate = GatekeeperAgent(None)

    result = run(gate.allow(
        {**candidate(), "trend_4h": "UP"},
        context(chart_trends={"4h": "bearish", "1h": "neutral", "15m": "neutral"}),
    ))

    assert result["allowed"] is False
    assert result["decision"] == "VETO"
    assert result["sanity_check"]["aligned_timeframes"] == []
    assert "chart_context_strongly_against_long_4h" in result["reason"]
