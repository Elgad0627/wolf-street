import pandas as pd

from agents.chief_trader import ChiefTradingAgent
from agents.playbook_engine import PlaybookEngine
from agents.risk_manager import RiskManagerAgent
from utils.ai_pipeline import fallback_market_decision
from utils.loss_streak import build_desk_loss_review, consecutive_losses_by_pair
from utils.stats import playbook_stats
from utils.store import Store
from utils.strategy_version import (
    ensure_strategy_version_state,
    trade_strategy_version,
    versioned_trades,
)


def _trade(pnl, version="v2_ai", playbook="trend_pullback", symbol="BTC/USDT", id_=1):
    trade = {
        "id": id_,
        "symbol": symbol,
        "playbook": playbook,
        "action": "buy",
        "regime": "trend_up",
        "close_reason": "stop_loss",
        "pnl": pnl,
    }
    if version is not None:
        trade["strategy_version"] = version
    return trade


def test_new_trade_records_current_strategy_version(monkeypatch):
    monkeypatch.setenv("STRATEGY_VERSION", "v3_test")
    ct = ChiefTradingAgent(RiskManagerAgent())
    decision = {
        "action": "buy",
        "symbol": "BTC/USDT",
        "ai_validation": {"decision": "APPROVE_TRADE"},
        "market_decision": fallback_market_decision("test", ["BTC/USDT"], "ONLY_LONG"),
    }

    trade = ct.execute_trade(decision, 50000, 500, [])

    assert trade["strategy_version"] == "v3_test"


def test_stats_and_loss_streak_ignore_legacy_and_other_versions(monkeypatch):
    monkeypatch.setenv("STRATEGY_VERSION", "v2_ai")
    trades = [
        _trade(10, version=None, id_=1),
        _trade(-10, version="v1_legacy", id_=2),
        _trade(-5, version="other", id_=3),
        _trade(10, version="v2_ai", id_=4),
        _trade(-5, version="v2_ai", id_=5),
        _trade(-5, version="v2_ai", id_=6),
    ]

    assert trade_strategy_version(trades[0]) == "v1_legacy"
    assert [t["id"] for t in versioned_trades(trades)] == [4, 5, 6]
    stats = playbook_stats(trades)
    assert stats["trend_pullback"]["trades"] == 3
    assert stats["trend_pullback"]["profit_factor"] == 1.0
    assert consecutive_losses_by_pair(trades) == {("BTC/USDT", "trend_pullback"): 2}
    assert build_desk_loss_review(trades) is None


def test_strategy_version_change_resets_guard_and_demotions(monkeypatch):
    monkeypatch.setenv("STRATEGY_VERSION", "v2_ai")
    store = Store(":memory:")
    store.set_meta("current_strategy_version", "v1_old")
    store.set_meta("playbook_demotions", {"trend_pullback": {"disabled": True}})
    store.set_meta("desk_loss_guard", {"active": True, "mode": "pause_new_entries"})
    state = {}

    changed = ensure_strategy_version_state(store, state)

    assert changed is True
    assert store.get_meta("current_strategy_version") == "v2_ai"
    assert store.get_meta("playbook_demotions") == {}
    assert store.get_meta("desk_loss_guard")["active"] is False
    assert state["playbook_demotions"] == {}


def _engine_decision(stats):
    df = pd.DataFrame({
        "open": [100.0] * 80,
        "high": [101.0] * 80,
        "low": [99.0] * 80,
        "close": [100.0] * 80,
        "volume": [1000.0] * 80,
    })
    e = PlaybookEngine()
    e.detect_regime = lambda df4: {"regime": "trend_up", "quality": 1.0}
    e.find_setup = lambda regime, df1: {
        "playbook": "trend_pullback",
        "direction": "buy",
        "quality": 0.8,
        "stop_anchor": 98.0,
    }
    e.check_trigger = lambda df15, direction: {"type": "structure_break"}
    e.on_cooldown = lambda symbol, closed: False
    return e.evaluate(
        "BTC/USDT",
        {"4h": df, "1h": df, "15m": df},
        {"available": False},
        [],
        playbook_stats=stats,
    )


def test_playbook_pf_policy_reduces_size_before_disabling():
    small_sample = {"trend_pullback": {"trades": 29, "profit_factor": 0.1}}
    reduced = {"trend_pullback": {"trades": 30, "profit_factor": 0.8}}

    assert _engine_decision(small_sample)["risk_multiplier"] == 1.0
    decision = _engine_decision(reduced)
    assert decision["action"] == "buy"
    assert decision["risk_multiplier"] == 0.5


def test_playbook_pf_policy_disables_only_after_large_bad_sample():
    stats = {"trend_pullback": {"trades": 50, "profit_factor": 0.69}}

    decision = _engine_decision(stats)

    assert decision["action"] == "hold"
    assert decision["hold_reason"] == "playbook_disabled"


def test_risk_manager_applies_risk_multiplier(monkeypatch):
    monkeypatch.setenv("PLAYBOOK_SIZE_MULTIPLIER_ENABLED", "1")
    rm = RiskManagerAgent()
    base = {
        "action": "buy",
        "symbol": "BTC/USDT",
        "price": 100.0,
        "balance": 10000.0,
        "atr": 1.0,
        "open_positions": [],
    }

    full = rm.analyze(base)
    half = rm.analyze({**base, "risk_multiplier": 0.5})

    assert full["status"] == "approved"
    assert half["status"] == "approved"
    assert half["risk_amount"] == round(full["risk_amount"] * 0.5, 2)
