from datetime import datetime, timedelta
from unittest.mock import patch

import numpy as np
import pandas as pd

from agents.playbook_engine import PlaybookEngine


def frame(closes, vols=None, spread=0.004):
    close = pd.Series(closes, dtype=float)
    open_ = close.shift(1).fillna(close.iloc[0])
    vol = pd.Series(vols, dtype=float) if vols is not None \
        else pd.Series(np.full(len(close), 1000.0))
    return pd.DataFrame({
        "open": open_,
        "high": pd.concat([open_, close], axis=1).max(axis=1) * (1 + spread),
        "low": pd.concat([open_, close], axis=1).min(axis=1) * (1 - spread),
        "close": close,
        "volume": vol,
    })


def engine():
    return PlaybookEngine()


# ── Regime ──
def test_regime_trend_up():
    df = frame(100 * 1.01 ** np.arange(120))
    result = engine().detect_regime(df)
    assert result["regime"] == "trend_up"
    assert result["adx"] > PlaybookEngine.ADX_TREND_MIN


def test_regime_trend_down():
    df = frame(100 * 0.99 ** np.arange(120))
    result = engine().detect_regime(df)
    assert result["regime"] == "trend_down"


def test_regime_range_on_oscillation():
    x = np.arange(160)
    df = frame(100 + 8 * np.sin(x / 2))  # fast oscillation: no direction persists
    result = engine().detect_regime(df)
    assert result["regime"] == "range"
    assert result["range_high"] > result["range_low"]


def test_regime_chop_when_volatility_dies():
    rng = np.random.default_rng(7)
    noisy = 100 + np.concatenate([
        rng.standard_normal(80) * 3.0,   # loud past
        rng.standard_normal(40) * 0.03,  # dead present
    ]).cumsum() * 0.1
    df = frame(noisy)
    result = engine().detect_regime(df)
    assert result["regime"] == "chop"


# ── Setup ──
def test_pullback_long_setup_detected():
    # 80 bars up, then a 3-bar controlled dip into the EMA21/EMA50 zone
    rise = list(100 * 1.005 ** np.arange(80))
    peak = rise[-1]
    dip = [peak * 0.99, peak * 0.97, peak * 0.952]  # into the lagging EMA21 zone
    vols = [1000.0] * 80 + [600.0, 550.0, 500.0]  # volume dries up on the dip
    df = frame(rise + dip, vols)
    setup = engine()._setup_trend_pullback(df, "buy")
    assert setup is not None
    assert setup["playbook"] == "trend_pullback"
    assert setup["direction"] == "buy"
    assert setup["quality"] >= PlaybookEngine.SETUP_QUALITY_GATE
    assert setup["stop_anchor"] < df["close"].iloc[-1]


def test_no_pullback_setup_when_structure_broken():
    # dip crashes far below EMA50 → structure broken, no setup
    rise = list(100 * 1.005 ** np.arange(80))
    crash = [rise[-1] * 0.9, rise[-1] * 0.85, rise[-1] * 0.8]
    df = frame(rise + crash)
    assert engine()._setup_trend_pullback(df, "buy") is None


# ── Trigger (hand-built 15m candles) ──
def candles(rows):
    return pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"])


def test_range_breakout_setup_detected_after_confirmed_expansion():
    base = [[100, 101.5, 98.5, 100 + 1.8 * np.sin(i / 3), 1000] for i in range(70)]
    breakout = [
        [103.0, 105.2, 102.8, 104.8, 1000],
        [104.8, 106.2, 104.6, 105.6, 1200],
        [105.6, 106.5, 104.9, 106.2, 2600],
    ]
    df = candles(base + breakout)
    regime = {"regime": "range", "range_high_prev": 105.0, "range_low_prev": 95.0}

    setup = engine()._setup_range_breakout(df, regime, "buy")

    assert setup is not None
    assert setup["playbook"] == "range_breakout"
    assert setup["direction"] == "buy"
    assert setup["quality"] >= PlaybookEngine.SETUP_QUALITY_GATE
    assert setup["stop_anchor"] < df["close"].iloc[-1]


def test_find_setup_selects_best_quality_candidate_not_first_match():
    e = engine()
    df = frame(np.linspace(100, 120, 80))
    weaker_pullback = {
        "playbook": "trend_pullback",
        "direction": "buy",
        "quality": 0.6,
        "stop_anchor": 115.0,
        "checklist": [],
    }
    stronger_breakout = {
        "playbook": "breakout_continuation",
        "direction": "buy",
        "quality": 1.0,
        "stop_anchor": 116.0,
        "checklist": [],
    }

    with patch.object(e, "_setup_trend_pullback", return_value=weaker_pullback), \
         patch.object(e, "_setup_breakout", return_value=stronger_breakout):
        setup = e.find_setup({"regime": "trend_up", "atr_rank": 80}, df)

    assert setup == stronger_breakout


def test_trigger_structure_break_long():
    rows = [[100, 100.4, 99.6, 100.1, 1000] for _ in range(10)]
    rows.append([100.1, 102.6, 100.0, 102.5, 1500])  # closes above all recent highs
    trigger = engine().check_trigger(candles(rows), "buy")
    assert trigger is not None and trigger["type"] == "structure_break"


def test_trigger_engulfing_long():
    rows = [[100, 103.5, 97.0, 103.0, 1000] for _ in range(9)]  # wide bars: no structure break
    rows.append([101.0, 101.2, 99.4, 99.5, 1000])   # red bar
    rows.append([99.4, 101.8, 99.3, 101.6, 1400])   # green engulfing, below prior highs
    trigger = engine().check_trigger(candles(rows), "buy")
    assert trigger is not None and trigger["type"] == "engulfing"


def test_no_trigger_on_quiet_bar():
    rows = [[100, 100.4, 99.6, 100.1, 1000] for _ in range(11)]
    assert engine().check_trigger(candles(rows), "buy") is None


# ── Cooldown ──
def test_cooldown_blocks_recent_symbol():
    recent = (datetime.now() - timedelta(minutes=10)).strftime("%Y-%m-%d %H:%M:%S")
    old = (datetime.now() - timedelta(hours=3)).strftime("%Y-%m-%d %H:%M:%S")
    e = engine()
    assert e.on_cooldown("BTC/USDT", [{"symbol": "BTC/USDT", "closed_at": recent}]) is True
    assert e.on_cooldown("BTC/USDT", [{"symbol": "BTC/USDT", "closed_at": old}]) is False
    assert e.on_cooldown("BTC/USDT", [{"symbol": "ETH/USDT", "closed_at": recent}]) is False


# ── Full evaluation: chop never trades ──
def test_evaluate_holds_in_chop_with_reason():
    rng = np.random.default_rng(3)
    noisy = 100 + np.concatenate([
        rng.standard_normal(80) * 3.0,
        rng.standard_normal(40) * 0.03,
    ]).cumsum() * 0.1
    dfs = {"4h": frame(noisy), "1h": frame(noisy), "15m": frame(noisy)}
    decision = engine().evaluate("BTC/USDT", dfs, {"available": False}, [])
    assert decision["action"] == "hold"
    assert decision["hold_reason"] is not None
    assert decision["regime"]["regime"] == "chop"


# ── Symbol/playbook exclusions (Raven review) ──
def test_evaluate_blocks_excluded_symbol_playbook_pair():
    df_trend = frame(100 * 1.01 ** np.arange(120))
    dfs = {"4h": df_trend, "1h": df_trend, "15m": df_trend}
    e = engine()
    fake_setup = {"playbook": "trend_pullback", "direction": "buy",
                  "quality": 0.8, "stop_anchor": float(df_trend["close"].iloc[-1]) * 0.97,
                  "checklist": []}
    fake_trigger = {"type": "structure_break", "close": 100.0}

    with patch.object(e, "find_setup", return_value=fake_setup), \
         patch.object(e, "check_trigger", return_value=fake_trigger):
        excluded = e.evaluate("BTC/USDT", dfs, {"available": False}, [],
                              symbol_exclusions={("BTC/USDT", "trend_pullback")})
        assert excluded["action"] == "hold"
        assert excluded["hold_reason"] == "symbol_playbook_excluded"

        # different symbol in the exclusion set -> not blocked by this check
        other_symbol = e.evaluate("BTC/USDT", dfs, {"available": False}, [],
                                  symbol_exclusions={("ETH/USDT", "trend_pullback")})
        assert other_symbol["hold_reason"] != "symbol_playbook_excluded"

        # no exclusions at all -> not blocked by this check
        no_exclusions = e.evaluate("BTC/USDT", dfs, {"available": False}, [])
        assert no_exclusions["hold_reason"] != "symbol_playbook_excluded"


def test_evaluate_excluded_carries_would_be_stop_for_shadow_tracking():
    df_trend = frame(100 * 1.01 ** np.arange(120))
    dfs = {"4h": df_trend, "1h": df_trend, "15m": df_trend}
    e = engine()
    fake_setup = {"playbook": "trend_pullback", "direction": "buy",
                  "quality": 0.8, "stop_anchor": float(df_trend["close"].iloc[-1]) * 0.97,
                  "checklist": []}
    fake_trigger = {"type": "structure_break", "close": 100.0}

    with patch.object(e, "find_setup", return_value=fake_setup), \
         patch.object(e, "check_trigger", return_value=fake_trigger):
        excluded = e.evaluate("BTC/USDT", dfs, {"available": False}, [],
                              symbol_exclusions={("BTC/USDT", "trend_pullback")})
        assert excluded["hold_reason"] == "symbol_playbook_excluded"
        assert excluded["would_be_stop"] is not None
        assert excluded["would_be_stop"] < float(df_trend["close"].iloc[-1])  # buy stop below price
        assert excluded["would_be_atr"] is not None and excluded["would_be_atr"] > 0


# ── Pending review_flag (soft pause ahead of the user's approve/reject) ──
def test_evaluate_pauses_on_pending_review_flag():
    df_trend = frame(100 * 1.01 ** np.arange(120))
    dfs = {"4h": df_trend, "1h": df_trend, "15m": df_trend}
    e = engine()
    fake_setup = {"playbook": "trend_pullback", "direction": "buy",
                  "quality": 0.8, "stop_anchor": float(df_trend["close"].iloc[-1]) * 0.97,
                  "checklist": []}
    fake_trigger = {"type": "structure_break", "close": 100.0}

    with patch.object(e, "find_setup", return_value=fake_setup), \
         patch.object(e, "check_trigger", return_value=fake_trigger):
        paused = e.evaluate("BTC/USDT", dfs, {"available": False}, [],
                            pending_review={("BTC/USDT", "trend_pullback")})
        assert paused["action"] == "hold"
        assert paused["hold_reason"] == "pending_review_flag"

        # different pair pending -> not paused
        other_pair = e.evaluate("BTC/USDT", dfs, {"available": False}, [],
                                pending_review={("ETH/USDT", "trend_pullback")})
        assert other_pair["hold_reason"] != "pending_review_flag"

        # nothing pending -> not paused
        no_pending = e.evaluate("BTC/USDT", dfs, {"available": False}, [])
        assert no_pending["hold_reason"] != "pending_review_flag"


# ── regime_allows_direction / news_vetoes (shared gate, also used by Flash) ──
def test_regime_allows_direction_trend():
    assert PlaybookEngine.regime_allows_direction({"regime": "trend_up"}, "buy") is True
    assert PlaybookEngine.regime_allows_direction({"regime": "trend_up"}, "sell") is False
    assert PlaybookEngine.regime_allows_direction({"regime": "trend_down"}, "sell") is True
    assert PlaybookEngine.regime_allows_direction({"regime": "trend_down"}, "buy") is False


def test_regime_allows_direction_range_and_chop():
    assert PlaybookEngine.regime_allows_direction({"regime": "range"}, "buy") is True
    assert PlaybookEngine.regime_allows_direction({"regime": "range"}, "sell") is True
    assert PlaybookEngine.regime_allows_direction({"regime": "chop"}, "buy") is False
    assert PlaybookEngine.regime_allows_direction({"regime": "chop"}, "sell") is False


def test_news_vetoes_strongly_adverse_sentiment():
    assert PlaybookEngine.news_vetoes({"available": True, "score": -0.5}, "buy") is True
    assert PlaybookEngine.news_vetoes({"available": True, "score": 0.5}, "sell") is True
    assert PlaybookEngine.news_vetoes({"available": True, "score": -0.5}, "sell") is False
    assert PlaybookEngine.news_vetoes({"available": True, "score": 0.1}, "buy") is False


def test_news_vetoes_nothing_when_unavailable():
    assert PlaybookEngine.news_vetoes({"available": False, "score": -0.9}, "buy") is False
