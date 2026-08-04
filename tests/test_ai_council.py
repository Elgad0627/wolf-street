import asyncio

from agents.ai_council import AICouncilAgent


def run(coro):
    return asyncio.run(coro)


def vote(bias, confidence=0.8, permission="normal", playbook="trend_pullback"):
    return {
        "persona": "tester",
        "market_bias": bias,
        "confidence": confidence,
        "news_score": 0.2 if bias == "bullish" else -0.2 if bias == "bearish" else 0,
        "trade_permission": permission,
        "preferred_playbook": playbook,
        "thesis": f"{bias} thesis",
        "invalidation": "if price rejects",
        "avoid_conditions": ["thin liquidity"],
    }


def trade_vote(verdict, confidence=0.8, direction="buy"):
    return {
        "persona": "tester",
        "verdict": verdict,
        "confidence": confidence,
        "suggested_direction": direction,
        "reason": f"{verdict} because structure is clear",
        "risk_flags": ["near liquidity"],
        "invalidation": "invalid if 1h closes against setup",
    }


class FakeLLM:
    enabled = True

    def __init__(self, votes):
        self.votes = votes
        self.calls = []

    async def model_pool(self, tier="capable", max_models=5):
        return list(self.votes.keys())[:max_models]

    async def call_json_model(self, task, model, system, user, schema_validator, timeout=20.0):
        self.calls.append((task, model))
        return schema_validator(self.votes[model])


class FakeFallbackLLM(FakeLLM):
    async def call_json_model_fallback(self, task, models, system, user, schema_validator,
                                       timeout=20.0, max_attempts=4):
        attempts = []
        for model in models[:max_attempts]:
            self.calls.append((task, model))
            raw = self.votes.get(model)
            parsed = raw if isinstance(raw, dict) else None
            validated = schema_validator(parsed) if parsed is not None else None
            attempts.append({
                "model": model,
                "ok": bool(validated),
                "reason": "ok" if validated else "invalid_json",
            })
            if validated:
                return {"result": validated, "model": model, "attempts": attempts, "error": None}
        return {"result": None, "model": None, "attempts": attempts, "error": "no_valid_model"}


def test_council_builds_bullish_consensus(monkeypatch):
    monkeypatch.setenv("AI_COUNCIL_ENABLED", "1")
    monkeypatch.setenv("AI_COUNCIL_CAN_VETO", "1")
    llm = FakeLLM({
        "m1": vote("bullish"),
        "m2": vote("bullish", 0.7, playbook="breakout"),
        "m3": vote("neutral", 0.4),
    })
    council = AICouncilAgent(llm)

    result = run(council.deliberate([], {}, {}, None, {}))

    assert result["consensus"]["market_bias"] == "bullish"
    assert result["consensus"]["trade_permission"] == "normal"
    assert result["market_decision"]["mode"] == "ONLY_LONG"
    assert result["consensus"]["vote_count"] == 3
    assert len(llm.calls) == 3


def test_council_stand_down_vetoes_trade(monkeypatch):
    monkeypatch.setenv("AI_COUNCIL_ENABLED", "1")
    monkeypatch.setenv("AI_COUNCIL_CAN_VETO", "1")
    llm = FakeLLM({
        "m1": vote("risk_off", 0.9, permission="stand_down", playbook="none"),
        "m2": vote("risk_off", 0.8, permission="stand_down", playbook="none"),
        "m3": vote("neutral", 0.5, permission="cautious", playbook="none"),
    })
    council = AICouncilAgent(llm)

    result = run(council.deliberate([], {}, {}, None, {}))

    assert result["consensus"]["market_bias"] == "risk_off"
    assert result["consensus"]["trade_permission"] == "stand_down"
    assert result["market_decision"]["mode"] == "NO_TRADE"
    assert council.vetoes({"action": "buy"}, result) is True


def test_council_does_not_hard_block_on_manually_resumed_loss_guard(monkeypatch):
    monkeypatch.setenv("AI_COUNCIL_ENABLED", "1")
    monkeypatch.setenv("AI_COUNCIL_CAN_VETO", "1")
    v1 = vote("risk_off", 0.9, permission="stand_down", playbook="none")
    v1["market_mode"] = "NO_TRADE"
    v1["thesis"] = "Desk loss guard active after consecutive losing trades."
    v1["avoid_conditions"] = ["desk loss guard active", "loss streak"]
    v2 = dict(v1)
    llm = FakeLLM({"m1": v1, "m2": v2})
    council = AICouncilAgent(llm)
    loss_streak = {
        "streak_len": 4,
        "desk_loss_guard": {
            "active": False,
            "hard_block": False,
            "acknowledged_by_manual_resume": True,
        },
    }

    result = run(council.deliberate([], {}, {}, loss_streak, {}, min_confidence=40))

    assert result["consensus"]["trade_permission"] == "cautious"
    assert result["market_decision"]["mode"] == "WAIT"
    assert council.vetoes({"action": "buy"}, result) is False


def test_council_explicit_short_mode_overrides_risk_off_label(monkeypatch):
    monkeypatch.setenv("AI_COUNCIL_ENABLED", "1")
    monkeypatch.setenv("AI_MARKET_MIN_CONFIDENCE", "40")
    short_vote = vote("risk_off", 0.8, permission="cautious", playbook="breakout")
    short_vote["market_mode"] = "ONLY_SHORT"
    llm = FakeLLM({"m1": short_vote, "m2": dict(short_vote)})
    council = AICouncilAgent(llm)

    result = run(council.deliberate([], {}, {}, None, {}, min_confidence=40))

    assert result["consensus"]["market_mode"] == "ONLY_SHORT"
    assert result["market_decision"]["mode"] == "ONLY_SHORT"


def test_council_does_not_veto_when_disabled(monkeypatch):
    monkeypatch.setenv("AI_COUNCIL_ENABLED", "1")
    monkeypatch.setenv("AI_COUNCIL_CAN_VETO", "0")
    council = AICouncilAgent(FakeLLM({"m1": vote("bearish", 0.9)}))
    result = {"consensus": {"market_bias": "bearish", "agreement": 0.9, "trade_permission": "normal"}}

    assert council.vetoes({"action": "buy"}, result) is False


def test_pretrade_validation_approves_with_quorum(monkeypatch):
    monkeypatch.setenv("AI_COUNCIL_ENABLED", "1")
    monkeypatch.setenv("AI_COUNCIL_MIN_TRADE_VOTES", "2")
    llm = FakeLLM({
        "m1": trade_vote("APPROVE"),
        "m2": trade_vote("APPROVE", 0.7),
        "m3": trade_vote("REJECT", 0.4),
    })
    council = AICouncilAgent(llm)

    result = run(council.validate_trade_candidate({"id": "c1", "symbol": "BTC/USDT", "action": "buy"}, {}))

    assert result["verdict"]["decision"] == "APPROVE_TRADE"
    assert result["verdict"]["approve_votes"] == 2
    assert result["verdict"]["reject_votes"] == 1


def test_pretrade_validation_partial_quorum_single_vote_decides(monkeypatch):
    """One real content-based vote beats zero: a partial outage of the free
    model pool must not turn into an automatic REJECT + cooldown."""
    monkeypatch.setenv("AI_COUNCIL_ENABLED", "1")
    monkeypatch.setenv("AI_COUNCIL_MIN_TRADE_VOTES", "2")
    llm = FakeLLM({"m1": trade_vote("APPROVE")})
    council = AICouncilAgent(llm)

    result = run(council.validate_trade_candidate({"id": "c1", "symbol": "BTC/USDT", "action": "buy"}, {}))

    assert result["verdict"]["decision"] == "APPROVE_TRADE"
    assert "partial_quorum" in result["verdict"]["reason"]


def test_pretrade_validation_partial_quorum_single_reject_still_rejects(monkeypatch):
    monkeypatch.setenv("AI_COUNCIL_ENABLED", "1")
    monkeypatch.setenv("AI_COUNCIL_MIN_TRADE_VOTES", "2")
    llm = FakeLLM({"m1": trade_vote("REJECT")})
    council = AICouncilAgent(llm)

    result = run(council.validate_trade_candidate({"id": "c1", "symbol": "BTC/USDT", "action": "buy"}, {}))

    assert result["verdict"]["decision"] == "REJECT_TRADE"
    assert "partial_quorum" in result["verdict"]["reason"]


def test_pretrade_validation_wait_market_is_not_auto_rejected(monkeypatch):
    """A WAIT MarketDecision (even risk HIGH) must reach the committee, not
    die on a deterministic gate — otherwise WAIT == NO_TRADE (audit 11.07)."""
    monkeypatch.setenv("AI_COUNCIL_ENABLED", "1")
    monkeypatch.setenv("AI_COUNCIL_MIN_TRADE_VOTES", "2")
    from utils.ai_pipeline import fallback_market_decision
    market_decision = fallback_market_decision("test_wait", ["BTC/USDT"], "WAIT")
    market_decision["risk_level"] = "HIGH"
    llm = FakeLLM({"m1": trade_vote("APPROVE"), "m2": trade_vote("APPROVE", 0.7)})
    council = AICouncilAgent(llm)

    result = run(council.validate_trade_candidate(
        {"id": "c1", "symbol": "BTC/USDT", "action": "buy"},
        {"market_decision": market_decision},
    ))

    assert result["verdict"]["decision"] == "APPROVE_TRADE"
    assert result["votes"], "committee must actually vote under WAIT"


def test_pretrade_validation_pivot_is_reject_not_search_bias(monkeypatch):
    monkeypatch.setenv("AI_COUNCIL_ENABLED", "1")
    monkeypatch.setenv("AI_COUNCIL_MIN_TRADE_VOTES", "2")
    llm = FakeLLM({
        "m1": trade_vote("PIVOT", direction="sell"),
        "m2": trade_vote("PIVOT", 0.7, direction="sell"),
        "m3": trade_vote("REJECT", 0.4, direction="hold"),
    })
    council = AICouncilAgent(llm)

    result = run(council.validate_trade_candidate({"id": "c1", "symbol": "BTC/USDT", "action": "buy"}, {}))

    assert result["verdict"]["decision"] == "REJECT_TRADE"
    assert result["verdict"]["suggested_direction"] == "sell"


def test_council_replaces_dead_model_with_fallback(monkeypatch):
    monkeypatch.setenv("AI_COUNCIL_ENABLED", "1")
    monkeypatch.setenv("AI_COUNCIL_ATTEMPTS_PER_SEAT", "3")
    llm = FakeFallbackLLM({
        "dead-model": None,
        "m2": vote("bullish"),
        "m3": vote("bullish", 0.7),
    })
    council = AICouncilAgent(llm)

    result = run(council.deliberate([], {}, {}, None, {}))

    assert result["consensus"]["market_bias"] == "bullish"
    assert len(result["votes"]) == 3
    assert result["votes"][0]["model"] == "m2"
    assert result["votes"][0]["attempts"][0]["model"] == "dead-model"
    assert result["votes"][0]["attempts"][0]["ok"] is False
