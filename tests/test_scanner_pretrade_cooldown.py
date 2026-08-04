import asyncio
import time

import numpy as np
import pandas as pd

from agents.scanner import ScannerAgent
from utils.ai_pipeline import fallback_market_decision


def run(coro):
    return asyncio.run(coro)


def make_df(n=250):
    close = pd.Series(np.linspace(100, 110, n))
    return pd.DataFrame({
        "open": close,
        "high": close + 0.5,
        "low": close - 0.5,
        "close": close,
        "volume": pd.Series([100.0] * n),
    })


class FakeDataManager:
    mock_mode = False
    last_news_source = "test"

    def fetch_ohlcv(self, symbol, tf, limit=250):
        return make_df(limit)

    def fetch_ticker(self, symbol):
        return {"last": 105.0, "change": 0, "volume": 0}

    def fetch_news(self):
        return []


class FakeAnalyzer:
    def analyze(self, df):
        return {"score": 0, "signal": "neutral", "rsi": 50, "atr": 1.0}


class DisabledEngine:
    def evaluate(self, *args, **kwargs):
        raise AssertionError("PlaybookEngine must not be called by Strategy B scanner path")


class FakeRiskManager:
    def __init__(self, status="approved"):
        self.status = status
        self.proposals = []

    def analyze(self, proposal):
        self.proposals.append(proposal)
        if self.status != "approved":
            return {"status": "denied", "reason": "test_risk_denied"}
        return {
            "status": "approved",
            "stop_loss": proposal["stop_price"],
            "take_profit": 107.856,
            "tp1": 106.05,
            "tp2": 107.856,
            "tp3": None,
            "tp_grid": proposal["tp_grid"],
            "exit_model": "fixed_grid",
            "rr_ratio": 0.714,
            "risk_amount": 1.0,
            "leverage": 3,
            "position_size": 1.0,
            "position_value": 105.0,
            "margin": 35.0,
            "liq_price": 80.0,
            "atr": 1.0,
            "sl_distance": 4.0,
        }


class FakeChiefTrader:
    balance = 100.0
    daily_start_balance = 100.0

    def __init__(self, risk_manager=None):
        self.risk_manager = risk_manager or FakeRiskManager()
        self.executed = []
        self.store = None

    def ensure_daily_anchor(self):
        pass

    def execute_trade(self, decision, price, atr, open_positions, mood_label=None):
        trade = {
            "id": len(self.executed) + 1,
            "symbol": decision["symbol"],
            "action": decision["action"],
            "status": "open",
            "source": decision.get("source"),
            "playbook": decision.get("playbook"),
            "exit_model": decision.get("exit_model"),
        }
        self.executed.append((decision, price, atr, mood_label))
        return trade


class FakeStore:
    def __init__(self, meta=None):
        self.meta = dict(meta or {})

    def get_meta(self, key, default=None):
        return self.meta.get(key, default)

    def set_meta(self, key, value):
        self.meta[key] = value


class FakePositionManager:
    def __init__(self):
        self.open_positions = []
        self.closed_positions = []

    def add_position(self, trade):
        self.open_positions.append(trade)


class FakeGatekeeper:
    def __init__(self, allowed=True, fail_open=False):
        self.allowed = allowed
        self.fail_open = fail_open
        self.calls = []

    async def allow(self, candidate, context):
        self.calls.append((candidate, context))
        return {
            "allowed": self.allowed,
            "decision": "ALLOW" if self.allowed else "VETO",
            "fail_open": self.fail_open,
            "confidence": 0.8,
            "reason": "test_gate",
            "risk_flags": [],
        }


def b_candidate(symbol="TEST/USDT"):
    return {
        "symbol": symbol,
        "action": "buy",
        "direction": "LONG",
        "source": "strategy_b",
        "playbook": "strategy_b",
        "exit_model": "fixed_grid",
        "stop_price": 101.0,
        "tp_grid": [
            {"price": 106.05, "fraction": 0.40},
            {"price": 107.856, "fraction": 0.60},
        ],
        "confidence": 0.8,
        "score": 0.25,
        "trend_4h": "UP",
        "confirmed_4h": True,
    }


def make_scanner(chief=None, pm=None, gatekeeper=None, state=None):
    state = state or {}
    state.setdefault("market_decision", fallback_market_decision("legacy_no_trade", ["TEST/USDT"], "NO_TRADE"))
    chief = chief or FakeChiefTrader()
    pm = pm or FakePositionManager()
    return ScannerAgent(
        FakeDataManager(), FakeAnalyzer(), FakeAnalyzer(), FakeAnalyzer(),
        chief, pm, state,
        playbook_engine=DisabledEngine(),
        ai_council=None,
        gatekeeper=gatekeeper,
    ), chief, pm


def test_strategy_b_signal_executes_without_playbook_or_market_decision(monkeypatch):
    monkeypatch.setattr(
        "agents.scanner.strategy_b.evaluate_symbol",
        lambda symbol, df_1h, df_4h, price, **kwargs: (b_candidate(symbol), None),
    )
    gatekeeper = FakeGatekeeper(allowed=True)
    scanner, chief, pm = make_scanner(gatekeeper=gatekeeper)

    result = run(scanner._scan_symbol("TEST/USDT", {}))

    assert result["trade_opened"] is True
    assert result["decision"]["source"] == "strategy_b"
    assert result["decision"]["exit_model"] == "fixed_grid"
    assert len(pm.open_positions) == 1
    assert chief.executed
    assert gatekeeper.calls
    brief = gatekeeper.calls[0][1]["market_brief"]
    assert brief["candidate"]["symbol"] == "TEST/USDT"
    assert brief["risk"]["status"] == "approved"
    assert "market_context" in brief


def test_symbol_stop_cooldown_blocks_repeat_symbol(monkeypatch):
    monkeypatch.setattr(
        "agents.scanner.strategy_b.evaluate_symbol",
        lambda symbol, df_1h, df_4h, price, **kwargs: (b_candidate(symbol), None),
    )
    gatekeeper = FakeGatekeeper(allowed=True)
    chief = FakeChiefTrader()
    chief.store = FakeStore({
        "symbol_stop_cooldowns": {
            "TESTUSDT": {
                "symbol": "TEST/USDT",
                "blocked_until": time.time() + 3600,
                "blocked_until_utc": "2099-01-01 00:00:00",
            }
        }
    })
    scanner, chief, pm = make_scanner(chief=chief, gatekeeper=gatekeeper)

    result = run(scanner._scan_symbol("TEST/USDT", {}))

    assert result["trade_opened"] is False
    assert result["hold_reason"] == "symbol_stop_loss_cooldown"
    assert gatekeeper.calls == []
    assert chief.executed == []
    assert pm.open_positions == []


def test_gatekeeper_veto_blocks_execution(monkeypatch):
    monkeypatch.setattr(
        "agents.scanner.strategy_b.evaluate_symbol",
        lambda symbol, df_1h, df_4h, price, **kwargs: (b_candidate(symbol), None),
    )
    gatekeeper = FakeGatekeeper(allowed=False)
    scanner, chief, pm = make_scanner(gatekeeper=gatekeeper)

    result = run(scanner._scan_symbol("TEST/USDT", {}))

    assert result["trade_opened"] is False
    assert result["hold_reason"] == "ai_veto"
    assert pm.open_positions == []
    assert chief.executed == []


def test_missing_gatekeeper_is_fail_open(monkeypatch):
    monkeypatch.setattr(
        "agents.scanner.strategy_b.evaluate_symbol",
        lambda symbol, df_1h, df_4h, price, **kwargs: (b_candidate(symbol), None),
    )
    scanner, chief, pm = make_scanner(gatekeeper=None)

    result = run(scanner._scan_symbol("TEST/USDT", {}))

    assert result["trade_opened"] is True
    assert result["decision"]["gatekeeper"]["fail_open"] is True
    assert len(pm.open_positions) == 1


def test_risk_manager_receives_fixed_grid_contract(monkeypatch):
    candidate = b_candidate()
    monkeypatch.setattr(
        "agents.scanner.strategy_b.evaluate_symbol",
        lambda symbol, df_1h, df_4h, price, **kwargs: (candidate, None),
    )
    risk = FakeRiskManager()
    scanner, chief, pm = make_scanner(
        chief=FakeChiefTrader(risk),
        gatekeeper=FakeGatekeeper(allowed=True),
    )

    run(scanner._scan_symbol("TEST/USDT", {}))

    proposal = risk.proposals[-1]
    assert proposal["exit_model"] == "fixed_grid"
    assert proposal["tp_grid"] == candidate["tp_grid"]
    assert proposal["stop_price"] == candidate["stop_price"]
    assert proposal["risk_multiplier"] == 0.75


def test_strategy_b_short_uses_same_probation_risk_as_long():
    scanner, _, _ = make_scanner(gatekeeper=FakeGatekeeper(allowed=True))
    scanner._strategy_b_market_context = {
        "symbol": "BTC/USDT", "timeframe": "4h", "regime": "NEUTRAL", "available": True,
    }
    decision = b_candidate()
    decision.update({"action": "sell", "direction": "SHORT"})

    result = scanner._apply_strategy_b_profitability_rules(decision)

    assert result["risk_multiplier"] == 0.75
    assert result["strategy_b_risk_policy"]["direction"] == "SHORT"


def test_btc_bearish_regime_blocks_strategy_b_long(monkeypatch):
    monkeypatch.setattr(
        "agents.scanner.strategy_b.evaluate_symbol",
        lambda symbol, df_1h, df_4h, price, **kwargs: (b_candidate(symbol), None),
    )
    scanner, chief, pm = make_scanner(gatekeeper=FakeGatekeeper(allowed=True))
    scanner._strategy_b_market_context = {
        "symbol": "BTC/USDT", "timeframe": "4h", "regime": "BEARISH", "available": True,
    }

    result = run(scanner._scan_symbol("TEST/USDT", {}))

    assert result["trade_opened"] is False
    assert result["hold_reason"] == "strategy_b_btc_bearish_blocks_long"
    assert chief.executed == []


def test_ranked_execution_opens_only_highest_expectancy_candidate(monkeypatch):
    monkeypatch.setenv("B_MAX_NEW_TRADES_PER_SCAN", "1")
    scanner, chief, pm = make_scanner(gatekeeper=FakeGatekeeper(allowed=True))
    low = {
        "symbol": "LOW/USDT", "price": 105.0, "atr": 1.0, "trade_ready": True,
        "trade_opened": False, "decision": {**b_candidate("LOW/USDT"), "expected_value_r": 0.10},
        "opportunity_score": 0.10,
    }
    high = {
        "symbol": "HIGH/USDT", "price": 105.0, "atr": 1.0, "trade_ready": True,
        "trade_opened": False, "decision": {**b_candidate("HIGH/USDT"), "expected_value_r": 0.35},
        "opportunity_score": 0.35,
    }

    run(scanner._execute_ranked_candidates([high, low]))

    assert [row[0]["symbol"] for row in chief.executed] == ["HIGH/USDT"]
    assert high["selection_status"] == "selected_by_execution_quality"
    assert low["selection_status"] == "ranked_not_selected"
    assert len(pm.open_positions) == 1


def test_ranked_execution_rejects_stale_entry_and_tries_next(monkeypatch):
    monkeypatch.setenv("B_MAX_NEW_TRADES_PER_SCAN", "1")
    monkeypatch.setenv("B_MAX_ENTRY_DRIFT_PCT", "0.20")
    scanner, chief, pm = make_scanner(gatekeeper=FakeGatekeeper(allowed=True))
    stale = {
        "symbol": "STALE/USDT", "price": 100.0, "atr": 1.0, "trade_ready": True,
        "trade_opened": False, "decision": {**b_candidate("STALE/USDT"), "expected_value_r": 0.40},
        "opportunity_score": 0.40,
    }
    fresh = {
        "symbol": "FRESH/USDT", "price": 105.0, "atr": 1.0, "trade_ready": True,
        "trade_opened": False, "decision": {**b_candidate("FRESH/USDT"), "expected_value_r": 0.25},
        "opportunity_score": 0.25,
    }

    run(scanner._execute_ranked_candidates([stale, fresh]))

    assert stale["selection_status"] == "entry_drift_rejected"
    assert stale["hold_reason"] == "strategy_b_entry_drift"
    assert [row[0]["symbol"] for row in chief.executed] == ["FRESH/USDT"]


def test_ranked_execution_rechecks_drift_after_orderflow_confirmation(monkeypatch):
    monkeypatch.setenv("B_MAX_NEW_TRADES_PER_SCAN", "1")
    monkeypatch.setenv("B_MAX_ENTRY_DRIFT_PCT", "0.20")
    scanner, chief, pm = make_scanner(gatekeeper=FakeGatekeeper(allowed=True))

    class SequenceDataManager(FakeDataManager):
        def __init__(self):
            self.prices = iter((105.0, 105.3))

        def fetch_ticker(self, symbol):
            return {"last": next(self.prices), "change": 0, "volume": 0}

    class ConfirmingRaven:
        def assess_order_flow(self, symbol, decision, price):
            return {
                "trade_allowed": True,
                "reason": "orderflow_confirmed",
                "quality_score": 0.9,
            }

    scanner.dm = SequenceDataManager()
    scanner.raven = ConfirmingRaven()
    decision = {
        **b_candidate("TEST/USDT"),
        "level_quality": {"score": 0.8},
        "trigger_15m": {"score": 0.8},
        "raven_orderflow": {"trade_allowed": True, "quality_score": 0.9},
    }
    signal = {
        "symbol": "TEST/USDT",
        "price": 105.0,
        "atr": 1.0,
        "trade_ready": True,
        "trade_opened": False,
        "decision": decision,
        "opportunity_score": 0.5,
    }

    run(scanner._execute_ranked_candidates([signal]))

    assert signal["selection_status"] == "post_orderflow_drift_rejected"
    assert signal["hold_reason"] == "strategy_b_post_orderflow_drift"
    assert chief.executed == []
    assert pm.open_positions == []


def test_execution_quality_rejects_weak_combination(monkeypatch):
    monkeypatch.setenv("B_MIN_EXECUTION_QUALITY", "0.70")
    scanner, _, _ = make_scanner(gatekeeper=FakeGatekeeper(allowed=True))
    decision = {
        **b_candidate("AVAX/USDT"),
        "level_quality": {"score": 0.6491},
        "trigger_15m": {"score": 0.4594},
        "raven_orderflow": {"trade_allowed": True, "quality_score": 0.88},
    }

    result = scanner._apply_execution_quality(decision)

    assert result["selection_score"] < 0.70
    assert result["execution_quality"]["minimum"] == 0.70
    assert result["execution_quality"]["passed"] is False


def test_scan_rejects_candidate_below_execution_quality(monkeypatch):
    monkeypatch.setenv("B_MIN_EXECUTION_QUALITY", "0.70")
    candidate = {
        **b_candidate("AVAX/USDT"),
        "level_quality": {"score": 0.6491},
        "trigger_15m": {"score": 0.4594},
    }
    monkeypatch.setattr(
        "agents.scanner.strategy_b.evaluate_symbol",
        lambda symbol, df_1h, df_4h, price, **kwargs: (candidate, None),
    )
    scanner, chief, pm = make_scanner(gatekeeper=FakeGatekeeper(allowed=True))

    class WeakConfirmingRaven:
        def assess_order_flow(self, symbol, decision, price):
            return {
                "trade_allowed": True,
                "reason": "orderflow_confirmed",
                "quality_score": 0.88,
                "confidence_delta": 0.0,
            }

    scanner.raven = WeakConfirmingRaven()

    result = run(scanner._scan_symbol("AVAX/USDT", {}))

    assert result["trade_opened"] is False
    assert result["hold_reason"] == "strategy_b_execution_quality_below_min"
    assert result["decision"]["execution_quality"]["passed"] is False
    assert chief.executed == []
    assert pm.open_positions == []


def test_ranked_execution_rejects_weak_refreshed_quality(monkeypatch):
    monkeypatch.setenv("B_MAX_NEW_TRADES_PER_SCAN", "1")
    monkeypatch.setenv("B_MIN_EXECUTION_QUALITY", "0.70")
    scanner, chief, pm = make_scanner(gatekeeper=FakeGatekeeper(allowed=True))

    class WeakConfirmingRaven:
        def assess_order_flow(self, symbol, decision, price):
            return {
                "trade_allowed": True,
                "reason": "orderflow_confirmed",
                "quality_score": 0.82,
            }

    scanner.raven = WeakConfirmingRaven()
    decision = {
        **b_candidate("AVAX/USDT"),
        "level_quality": {"score": 0.62},
        "trigger_15m": {"score": 0.45},
        "raven_orderflow": {"trade_allowed": True, "quality_score": 0.9},
    }
    signal = {
        "symbol": "AVAX/USDT",
        "price": 105.0,
        "atr": 1.0,
        "trade_ready": True,
        "trade_opened": False,
        "decision": decision,
        "opportunity_score": 0.5,
    }

    run(scanner._execute_ranked_candidates([signal]))

    assert signal["selection_status"] == "entry_execution_quality_rejected"
    assert signal["hold_reason"] == "strategy_b_execution_quality_below_min"
    assert chief.executed == []
    assert pm.open_positions == []


def test_strategy_b_reject_reason_is_reported(monkeypatch):
    monkeypatch.setattr(
        "agents.scanner.strategy_b.evaluate_symbol",
        lambda symbol, df_1h, df_4h, price, **kwargs: (None, "no_level_nearby"),
    )
    scanner, chief, pm = make_scanner(gatekeeper=FakeGatekeeper(allowed=True))

    result = run(scanner._scan_symbol("TEST/USDT", {}))

    assert result["trade_opened"] is False
    assert result["hold_reason"] == "strategy_b_no_level_nearby"
    assert chief.executed == []
