import numpy as np
import pandas as pd

from utils import strategy_rules as rules


def frame(closes):
    close = pd.Series(closes, dtype=float)
    open_ = close.shift(1).fillna(close.iloc[0])
    return pd.DataFrame({
        "open": open_,
        "high": pd.concat([open_, close], axis=1).max(axis=1) * 1.002,
        "low": pd.concat([open_, close], axis=1).min(axis=1) * 0.998,
        "close": close,
        "volume": np.full(len(close), 1000.0),
    })


# ── Parser v2 ──
def test_parser_legacy_strategy_still_works():
    s = rules.parse_strategy_text(
        "RSI < 35 AND price above EMA50 AND MACD bullish — buy with 3x leverage, stop 1.5%, take profit 3%")
    assert s["action"] == "buy"
    metrics = {c["metric"] for c in s["conditions"]}
    assert metrics == {"rsi", "price_vs_ema", "macd"}
    ema_condition = next(c for c in s["conditions"] if c["metric"] == "price_vs_ema")
    assert ema_condition["period"] == 50
    assert s["requested_leverage"] == 3.0
    assert s["stop_loss_pct"] == 1.5
    assert s["take_profit_pct"] == 3.0
    assert s["symbols"] == []          # no scope mentioned → all symbols


def test_parser_timeframe_qualifier():
    s = rules.parse_strategy_text("RSI 4h < 30 — buy")
    assert s["conditions"] == [
        {"metric": "rsi", "timeframe": "4h", "operator": "lt", "value": 30.0}]


def test_parser_symbol_scope_and_expiry():
    s = rules.parse_strategy_text(
        "BTC and ETH only: RSI < 25, short, no more than 2 positions, expires in 48 hours")
    assert set(s["symbols"]) == {"BTC/USDT", "ETH/USDT"}
    assert s["action"] == "sell"
    assert s["max_positions"] == 2
    assert s["expires_at"] is not None


def test_parser_flash_edge_contract():
    s = rules.parse_strategy_text(
        "BTC ETH, trend up only, entry: 15m close above EMA21; "
        "RSI(1h) < 35, structural stop: below swing low; "
        "invalidation: 1h close below EMA50; hold 6 hours; "
        "expected R 0.4, buy")
    assert s["parser"] == "flash-v3"
    assert set(s["symbols"]) == {"BTC/USDT", "ETH/USDT"}
    assert s["allowed_regimes"] == ["trend_up"]
    assert s["max_hold_hours"] == 6
    assert s["expected_r"] == 0.4
    assert s["entry_note"] == "15m close above EMA21"
    assert s["structural_stop_note"] == "below swing low"
    assert s["invalidation_note"] == "1h close below EMA50"
    assert s["edge_contract"]["complete"] is True


def test_parser_incomplete_edge_contract_keeps_missing_list():
    s = rules.parse_strategy_text("RSI < 35 buy")
    assert s["edge_contract"]["complete"] is False
    assert set(s["edge_contract"]["missing"]) == {
        "entry", "structural_stop", "invalidation", "symbols",
        "regime", "max_hold", "expected_r",
    }


def test_parser_days_expiry():
    s = rules.parse_strategy_text("RSI < 30 buy, expires in 2 days")
    assert s["expires_at"] is not None


# ── Shared evaluator ──
def test_snapshot_and_condition_eval():
    df = frame(np.linspace(100, 80, 60))   # falling market → low RSI
    snapshot = rules.build_snapshot({"1h": df})
    rsi = snapshot["1h"]["rsi"]
    assert rsi < 40

    ok, detail = rules.condition_matches(
        {"metric": "rsi", "timeframe": "1h", "operator": "lt", "value": 50}, 80.0, snapshot)
    assert ok and "RSI 1h" in detail

    ok, _ = rules.condition_matches(
        {"metric": "price_vs_ema50", "timeframe": "1h", "relation": "below"}, 80.0, snapshot)
    assert ok

    ok, _ = rules.condition_matches(
        {"metric": "macd", "timeframe": "1h", "relation": "bearish"}, 80.0, snapshot)
    assert ok


def test_strategy_matches_requires_all_conditions():
    df = frame(np.linspace(100, 80, 60))
    snapshot = rules.build_snapshot({"1h": df})
    strategy = {"conditions": [
        {"metric": "rsi", "timeframe": "1h", "operator": "lt", "value": 50},
        {"metric": "macd", "timeframe": "1h", "relation": "bullish"},  # false here
    ]}
    matched, details = rules.strategy_matches(strategy, 80.0, snapshot)
    assert matched is False
    assert len(details) == 2


def test_strategy_matches_respects_allowed_regime():
    rising4 = frame(100 * 1.01 ** np.arange(120))
    falling1 = frame(np.linspace(100, 80, 120))
    snapshot = rules.build_snapshot({"4h": rising4, "1h": falling1})
    strategy = {
        "allowed_regimes": ["trend_down"],
        "conditions": [{"metric": "rsi", "timeframe": "1h", "operator": "lt", "value": 50}],
    }
    matched, details = rules.strategy_matches(strategy, 80.0, snapshot)
    assert matched is False
    assert details == ["Regime 4h trend_up not in trend_down"]

    strategy["allowed_regimes"] = ["trend_up"]
    matched, details = rules.strategy_matches(strategy, 80.0, snapshot)
    assert matched is True
    assert any("RSI 1h" in d for d in details)


# ── New indicator series (Part 1: vocabulary expansion) ──
def _wiggled(start, up_mult, down_mult, n, down_every):
    price = start
    out = []
    for i in range(n):
        price *= down_mult if i % down_every == (down_every - 1) else up_mult
        out.append(price)
    return out


def test_bollinger_pct_and_signal():
    df = frame(100 + np.random.default_rng(1).normal(0, 0.01, 60))  # near-zero volatility
    assert rules.bb_signal_series(df["close"]).iloc[-1] == "squeeze"

    # flat, then a sharp drop right at the end -- breaches the (still-tight) lower band
    sharp_drop = frame(np.concatenate([np.full(50, 100.0), np.linspace(100, 85, 10)]))
    assert rules.bb_signal_series(sharp_drop["close"]).iloc[-1] == "at_lower_band"
    assert rules.bb_pct_series(sharp_drop["close"]).iloc[-1] < 0.1

    sharp_rise = frame(np.concatenate([np.full(50, 100.0), np.linspace(100, 115, 10)]))
    assert rules.bb_signal_series(sharp_rise["close"]).iloc[-1] == "at_upper_band"
    assert rules.bb_pct_series(sharp_rise["close"]).iloc[-1] > 0.9


def test_stochastic_k_and_signal():
    rising = frame(100 * 1.03 ** np.arange(30))
    assert rules.stoch_k_series(rising).iloc[-1] > 80
    assert rules.stoch_signal_series(rising).iloc[-1] == "overbought"

    falling = frame(100 * 0.97 ** np.arange(30))
    assert rules.stoch_k_series(falling).iloc[-1] < 20
    assert rules.stoch_signal_series(falling).iloc[-1] == "oversold"


def test_adx_trend_strength():
    trending = frame(100 * 1.01 ** np.arange(100))
    flat = frame(100 + np.sin(np.arange(100) / 2) * 0.5)
    assert rules.adx_series(trending).iloc[-1] > 40
    assert rules.adx_series(flat).iloc[-1] < 20


def test_volume_ratio():
    df = frame(np.linspace(100, 105, 30))
    df.loc[df.index[-1], "volume"] = 5000.0   # last-bar volume spike vs 1000 baseline
    assert rules.volume_ratio_series(df).iloc[-1] > 3.0


def test_macd_histogram_sign_matches_label():
    rising = frame(100 * 1.01 ** np.arange(60))
    assert rules.macd_hist_series(rising["close"]).iloc[-1] > 0
    # fresh bearish momentum after a prior uptrend -- histogram turns negative
    up_then_down = frame(np.concatenate([100 * 1.02 ** np.arange(40),
                                        100 * 1.02 ** np.arange(40)[-1] * 0.97 ** np.arange(20)]))
    assert rules.macd_hist_series(up_then_down["close"]).iloc[-1] < 0


def test_rsi_bearish_divergence():
    # strong rally (frequent small pullbacks) then a much weaker continuation
    # that still makes a marginally higher close 10 bars later -- classic
    # bearish divergence: price up, momentum (RSI) down
    strong = _wiggled(100.0, 1.02, 0.998, 30, 4)
    weak = _wiggled(strong[-1], 1.002, 0.999, 20, 2)
    df = frame(np.array(strong + weak))
    assert rules.rsi_divergence_series(df["close"]).iloc[-1] == "bearish_divergence"


def test_rsi_bullish_divergence():
    strong = _wiggled(100.0, 0.98, 1.002, 30, 4)
    weak = _wiggled(strong[-1], 0.998, 1.001, 20, 2)
    df = frame(np.array(strong + weak))
    assert rules.rsi_divergence_series(df["close"]).iloc[-1] == "bullish_divergence"


def test_build_snapshot_contains_all_new_keys():
    df = frame(np.linspace(100, 80, 60))
    snap = rules.build_snapshot({"1h": df})["1h"]
    for key in ("close", "ema9", "ema21", "ema200", "macd_hist", "bb_pct", "bb_signal",
               "stoch_k", "stoch_signal", "adx", "vol_ratio", "rsi_div"):
        assert key in snap


def test_condition_matches_new_numeric_metrics():
    df = frame(100 * 1.01 ** np.arange(100))  # strong uptrend: high ADX, high vol_ratio irrelevant here
    snapshot = rules.build_snapshot({"1h": df})
    ok, detail = rules.condition_matches(
        {"metric": "adx", "timeframe": "1h", "operator": "gt", "value": 20}, 0, snapshot)
    assert ok and "ADX 1h" in detail

    ok, _ = rules.condition_matches(
        {"metric": "macd_hist", "timeframe": "1h", "operator": "gt", "value": 0}, 0, snapshot)
    assert ok


def test_condition_matches_regression_rsi_detail_string_unchanged():
    """The generic numeric-threshold refactor must not change rsi's own
    behavior or detail-string shape."""
    df = frame(np.linspace(100, 80, 60))
    snapshot = rules.build_snapshot({"1h": df})
    ok, detail = rules.condition_matches(
        {"metric": "rsi", "timeframe": "1h", "operator": "lt", "value": 50}, 80.0, snapshot)
    assert ok
    rsi_val = snapshot["1h"]["rsi"]
    assert detail == f"RSI 1h {rsi_val:.1f} lt 50"


def test_condition_matches_new_categorical_metrics():
    sharp_drop = frame(np.concatenate([np.full(50, 100.0), np.linspace(100, 85, 10)]))
    snapshot = rules.build_snapshot({"1h": sharp_drop})
    ok, _ = rules.condition_matches(
        {"metric": "bb_signal", "timeframe": "1h", "relation": "at_lower_band"}, 0, snapshot)
    assert ok

    rising = frame(100 * 1.03 ** np.arange(30))
    snapshot2 = rules.build_snapshot({"1h": rising})
    ok, _ = rules.condition_matches(
        {"metric": "stochastic_signal", "timeframe": "1h", "relation": "overbought"}, 0, snapshot2)
    assert ok


def test_condition_matches_price_vs_ema_generalized_period():
    df = frame(np.linspace(70, 100, 60))  # strong rally: price above every EMA
    snapshot = rules.build_snapshot({"1h": df})
    ok, detail = rules.condition_matches(
        {"metric": "price_vs_ema", "timeframe": "1h", "period": 21, "relation": "above"}, 100.0, snapshot)
    assert ok and "EMA21" in detail
    # legacy metric name still evaluates (already-serialized strategies)
    ok, _ = rules.condition_matches(
        {"metric": "price_vs_ema50", "timeframe": "1h", "relation": "above"}, 100.0, snapshot)
    assert ok


# ── Parser: one test per new metric ──
def test_parser_adx():
    s = rules.parse_strategy_text("ADX(1h) > 25 buy")
    assert s["conditions"] == [{"metric": "adx", "timeframe": "1h", "operator": "gt", "value": 25.0}]


def test_parser_volume_ratio():
    s = rules.parse_strategy_text("Volume(1h) > 1.5 buy")
    assert s["conditions"] == [{"metric": "volume_ratio", "timeframe": "1h", "operator": "gt", "value": 1.5}]


def test_parser_stochastic_k():
    s = rules.parse_strategy_text("Stoch %K(1h) < 20 buy")
    assert s["conditions"] == [{"metric": "stochastic_k", "timeframe": "1h", "operator": "lt", "value": 20.0}]


def test_parser_bb_pct():
    s = rules.parse_strategy_text("%B(1h) < 0.1 buy")
    assert s["conditions"] == [{"metric": "bb_pct", "timeframe": "1h", "operator": "lt", "value": 0.1}]


def test_parser_macd_histogram():
    s = rules.parse_strategy_text("MACD histogram(1h) > 0.0 buy")
    assert s["conditions"] == [{"metric": "macd_hist", "timeframe": "1h", "operator": "gt", "value": 0.0}]
    # must NOT also parse as a categorical macd condition
    assert not any(c["metric"] == "macd" for c in s["conditions"])


def test_parser_bb_signal():
    s = rules.parse_strategy_text("Bollinger(1h) squeeze buy")
    assert s["conditions"] == [{"metric": "bb_signal", "timeframe": "1h", "relation": "squeeze"}]


def test_parser_stochastic_signal():
    s = rules.parse_strategy_text("Stoch(1h) oversold buy")
    assert s["conditions"] == [{"metric": "stochastic_signal", "timeframe": "1h", "relation": "oversold"}]


def test_parser_rsi_divergence():
    s = rules.parse_strategy_text("RSI divergence(1h) bullish buy")
    assert s["conditions"] == [{"metric": "rsi_divergence", "timeframe": "1h", "relation": "bullish_divergence"}]


def test_parser_price_vs_ema_generalized():
    s = rules.parse_strategy_text("price above EMA21(4h) buy")
    assert s["conditions"] == [
        {"metric": "price_vs_ema", "timeframe": "4h", "period": 21, "relation": "above"}]
