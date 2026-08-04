"""Strategy B engine — unit tests on synthetic candles.

Every threshold here mirrors strategy_B_exact.md; if a test fails after a
"small tweak" to utils/strategy_b.py, the port has drifted from the proven
original.
"""
import numpy as np
import pandas as pd
import pytest

from utils import strategy_b as sb


def df_from(rows):
    """rows: list of (open, high, low, close) or (o, h, l, c, v)."""
    out = []
    for r in rows:
        o, h, l, c = r[:4]
        v = r[4] if len(r) > 4 else 100.0
        out.append({"open": o, "high": h, "low": l, "close": c, "volume": v})
    return pd.DataFrame(out)


def flat_df(price=100.0, n=60, wiggle=0.1):
    """A flat tape with a tiny wiggle — no meaningful swings."""
    rows = []
    for i in range(n):
        w = wiggle if i % 2 else -wiggle
        rows.append((price, price + abs(w), price - abs(w), price + w))
    return df_from(rows)


# ── find_levels / merge ──
def test_find_levels_detects_swing_high_and_low():
    rows = [(100, 101, 99, 100)] * 10
    rows[5] = (100, 110, 99, 100)   # swing high
    rows += [(100, 101, 99, 100)] * 0
    df = df_from(rows)
    levels = sb.find_levels(df, lookback=3)
    assert 110 in levels["resistances"]

    rows2 = [(100, 101, 99, 100)] * 10
    rows2[5] = (100, 101, 90, 100)  # swing low
    levels2 = sb.find_levels(df_from(rows2), lookback=3)
    assert 90 in levels2["supports"]


def test_merge_levels_joins_levels_within_tolerance():
    merged = sb._merge_levels([100.0, 100.05, 120.0])
    assert len(merged) == 2
    assert merged[0] == pytest.approx(100.025)
    assert merged[1] == 120.0


# ── nearest_level ──
def test_nearest_level_respects_proximity_and_picks_closest():
    levels = {"supports": [99.5], "resistances": [100.4]}
    match = sb.nearest_level(100.0, levels)
    assert match["type"] == "resistance"          # 0.4% is closer than 0.5%
    assert match["level"] == 100.4

    far = {"supports": [90.0], "resistances": [110.0]}  # both are farther than 0.7%
    assert sb.nearest_level(100.0, far) is None


def test_nearest_level_ignores_levels_on_the_wrong_side():
    """A support above price is already broken, so a long below it is rejected;
    the inverse holds for resistance below price."""
    broken_support = {"supports": [100.3], "resistances": []}   # price 100 is below it
    assert sb.nearest_level(100.0, broken_support) is None

    broken_resistance = {"supports": [], "resistances": [99.7]}  # price 100 is above it
    assert sb.nearest_level(100.0, broken_resistance) is None

    # A level exactly at price is allowed: touch, not a break.
    at_price = {"supports": [100.0], "resistances": []}
    match = sb.nearest_level(100.0, at_price)
    assert match["type"] == "support"
    assert match["dist_pct"] == 0.0


# ── fresh touch ──
def test_fresh_touch_only_in_recent_candles():
    level = 95.0
    old_touch = [(100, 101, 95, 100)] + [(100, 101, 99, 100)] * 10
    assert sb.is_fresh_touch(df_from(old_touch), level, "support") is False
    recent_touch = [(100, 101, 99, 100)] * 10 + [(100, 101, 95.2, 100)]
    assert sb.is_fresh_touch(df_from(recent_touch), level, "support") is True  # 0.2/95 < 0.8%


# ── rejection candle ──
def test_rejection_candle_long_needs_lower_wick():
    # Candle low 90, body/top at 100: lower wick spans almost its full range.
    good = [(100, 101, 90, 100)]
    bad = [(100, 110, 99.5, 100)]  # upper wick, not lower
    assert sb.has_rejection_candle(df_from(good), 90.0, "support") is True
    assert sb.has_rejection_candle(df_from(bad), 99.5, "support") is False
    # Inverse behavior for SHORT.
    assert sb.has_rejection_candle(df_from(bad), 110.0, "resistance") is True
    assert sb.has_rejection_candle(df_from(good), 101.0, "resistance") is False


def test_rejection_candle_must_touch_the_chosen_level():
    """A wick without a touch of the selected level does not count; previously
    any large wick among the latest four candles could confirm an unrelated level."""
    wick_far_from_level = [(100, 101, 90, 100)]  # excellent wick at 90...
    # ...but the selected support is 95, so the candle never touched it.
    assert sb.has_rejection_candle(df_from(wick_far_from_level), 95.0, "support") is False


def test_rejection_candle_must_close_back_beyond_level():
    """A touch and wick with a close below support does not confirm a bounce."""
    # Support 90: low 89.3 (0.78% touch), 93% wick, but close 89.95 < 90.
    no_close_back = [(90.0, 90.0, 89.3, 89.95)]
    assert sb.has_rejection_candle(df_from(no_close_back), 90.0, "support") is False
    # Same candle, but close above the level: confirmed.
    close_back = [(90.4, 90.4, 89.3, 90.2)]
    assert sb.has_rejection_candle(df_from(close_back), 90.0, "support") is True


def test_rejection_candle_zero_range_is_skipped():
    flat = [(100, 100, 100, 100)]
    assert sb.has_rejection_candle(df_from(flat), 100.0, "support") is False


# ── range_pos ──
def test_range_pos_bounds_and_flat_range():
    rows = [(100, 110, 90, 100)] * 48
    df = df_from(rows)
    assert sb.range_pos(90.0, df) == 0.0
    assert sb.range_pos(110.0, df) == 100.0
    assert sb.range_pos(100.0, df) == 50.0
    assert sb.range_pos(100.0, df_from([(100, 100, 100, 100)] * 48)) == 50.0


# ── confirm_4h ──
def test_confirm_4h_within_one_percent():
    rows = [(100, 101, 99, 100)] * 30
    rows[10] = (100, 120, 99, 100)  # 4H swing high at 120
    df4 = df_from(rows)
    assert sb.confirm_4h(df4, 119.5, "resistance") is True    # 0.42% from 120
    assert sb.confirm_4h(df4, 130.0, "resistance") is False
    assert sb.confirm_4h(df4.head(5), 119.5, "resistance") is False  # fewer than 20 candles


def test_confirm_4h_requires_same_level_type():
    """A 4H resistance cannot confirm a 1H support (and vice versa), otherwise
    a long could open at a zone which is resistance on the 4H timeframe."""
    rows = [(100, 101, 99, 100)] * 30
    rows[10] = (100, 120, 99, 100)   # 4H swing HIGH (resistance) at 120
    rows[20] = (100, 101, 80, 100)   # 4H swing LOW (support) at 80
    df4 = df_from(rows)
    # Support near 4H resistance: not confirmed.
    assert sb.confirm_4h(df4, 119.5, "support") is False
    # Support near 4H support: confirmed.
    assert sb.confirm_4h(df4, 80.3, "support") is True
    # Resistance near 4H support: not confirmed.
    assert sb.confirm_4h(df4, 80.3, "resistance") is False


# ── trend_4h ──
def test_trend_4h_thresholds():
    def df_change(pct):
        closes = list(np.linspace(100, 100 * (1 + pct / 100), 7))
        rows = [(c, c + 0.1, c - 0.1, c) for c in closes]
        return df_from([(100, 100.1, 99.9, 100)] * 5 + rows)

    assert sb.trend_4h(df_change(2.0)) == "UP"
    assert sb.trend_4h(df_change(-2.0)) == "DOWN"
    assert sb.trend_4h(df_change(0.5)) == "FLAT"


def test_trend_4h_insufficient_data_is_flat():
    assert sb.trend_4h(df_from([(100, 101, 99, 100)] * 5)) == "FLAT"
    assert sb.trend_4h(None) == "FLAT"


def test_market_regime_4h_requires_ema_structure_and_momentum():
    bullish = np.linspace(80, 120, 80)
    bearish = np.linspace(120, 80, 80)
    bull_df = df_from([(c, c + 0.2, c - 0.2, c) for c in bullish])
    bear_df = df_from([(c, c + 0.2, c - 0.2, c) for c in bearish])

    assert sb.market_regime_4h(bull_df) == "BULLISH"
    assert sb.market_regime_4h(bear_df) == "BEARISH"
    assert sb.market_regime_4h(bull_df.head(20)) == "UNKNOWN"


# ── score / select_best ──
def test_score_long_better_near_range_bottom():
    near_bottom = sb.score(0.5, 10, "LONG")
    near_top = sb.score(0.5, 90, "LONG")
    assert near_bottom < near_top
    # Mirrored for SHORT.
    assert sb.score(0.5, 90, "SHORT") < sb.score(0.5, 10, "SHORT")


def test_select_best_picks_min_score():
    a = {"score": 1.0, "symbol": "A"}
    b = {"score": 0.4, "symbol": "B"}
    assert sb.select_best([a, b])["symbol"] == "B"
    assert sb.select_best([]) is None


def test_select_best_prefers_expected_value_when_available():
    visually_close = {"score": 0.1, "expected_value_r": 0.08, "symbol": "A"}
    better_ev = {"score": 0.4, "expected_value_r": 0.31, "symbol": "B"}
    assert sb.select_best([visually_close, better_ev])["symbol"] == "B"


def test_expected_value_rewards_directional_market_alignment():
    long_bull = sb.expected_value_r(0.7, "BULLISH", "LONG")
    long_bear = sb.expected_value_r(0.7, "BEARISH", "LONG")
    short_bear = sb.expected_value_r(0.7, "BEARISH", "SHORT")
    assert long_bull > long_bear
    assert short_bear > long_bear


# ── breakeven_offset_pct ──
def test_breakeven_offset_covers_round_trip_fees():
    """The old +0.05% was below round-trip fees (~0.11% taker plus taker),
    so a supposed breakeven exit was guaranteed to lose money."""
    # Default: taker entry plus taker exit plus a slippage buffer.
    assert sb.breakeven_offset_pct() == pytest.approx(
        sb.TAKER_FEE_PCT * 2 + sb.BE_SLIPPAGE_BUFFER_PCT)
    assert sb.breakeven_offset_pct() > 0.11          # covers round-trip taker fees
    # Actual entry fee is known as a percentage of notional.
    assert sb.breakeven_offset_pct(0.1) == pytest.approx(
        0.1 + sb.TAKER_FEE_PCT + sb.BE_SLIPPAGE_BUFFER_PCT)
    # Never below the old floor.
    assert sb.breakeven_offset_pct(0.001) >= sb.BE_PLUS_PCT


# ── calc_trade_levels ──
def test_stop_min_floor_applied():
    # Level next to price, ATR=0: stop is raised to 0.3%.
    res = sb.calc_trade_levels(100.0, "LONG", 99.95, atr=0.0)
    assert res is not None
    assert res["stop"] == pytest.approx(100.0 * (1 - 0.003))
    assert res["stop_pct"] == pytest.approx(0.3, abs=0.01)


def test_stop_above_max_cancels_signal():
    # Level 3% lower plus 1.5×1.0 ATR padding: stop is over 4% away, so reject.
    res = sb.calc_trade_levels(100.0, "LONG", 97.0, atr=1.0)
    assert res is None


def test_stop_beyond_level_with_atr_padding():
    res = sb.calc_trade_levels(100.0, "LONG", 99.0, atr=0.5)
    assert res["stop"] == pytest.approx(99.0 - 0.75)
    res_s = sb.calc_trade_levels(100.0, "SHORT", 101.0, atr=0.5)
    assert res_s["stop"] == pytest.approx(101.0 + 0.75)


def test_stop_on_wrong_side_cancels():
    # SHORT from a level price already broke below, leaving the stop below entry.
    assert sb.calc_trade_levels(100.0, "SHORT", 95.0, atr=0.0) is None


def test_tp_grid_r_multiples_of_actual_stop():
    """Profit targets are R-multiples [1, 2.72] of the actual
    stop distance, rather than a fixed percentage of price."""
    res = sb.calc_trade_levels(100.0, "LONG", 99.0, atr=0.3)
    # stop = 99 − 1.5×0.3 = 98.55 → distance 1.45
    dist = 100.0 - res["stop"]
    assert dist == pytest.approx(1.45)
    grid = res["tp_grid"]
    assert [g["price"] for g in grid] == [
        pytest.approx(100.0 + dist * 1.0),
        pytest.approx(100.0 + dist * 2.72)]
    assert [g["fraction"] for g in grid] == [0.40, 0.60]

    short = sb.calc_trade_levels(100.0, "SHORT", 101.0, atr=0.3)
    dist_s = short["stop"] - 100.0
    assert dist_s == pytest.approx(1.45)
    assert [g["price"] for g in short["tp_grid"]] == [
        pytest.approx(100.0 - dist_s * 1.0),
        pytest.approx(100.0 - dist_s * 2.72)]


def test_tp_grid_scales_with_stop_width():
    """The same R profile at every stop width: TP1 is always exactly 1R."""
    tight = sb.calc_trade_levels(100.0, "LONG", 99.95, atr=0.0)   # floor 0.3%
    assert tight["tp_grid"][0]["price"] == pytest.approx(100.0 + (100.0 - tight["stop"]))
    wide = sb.calc_trade_levels(100.0, "LONG", 97.5, atr=0.5)     # stop ~3.25%
    assert wide is not None
    assert wide["tp_grid"][0]["price"] == pytest.approx(100.0 + (100.0 - wide["stop"]))
    # R:R grid is independent from stop width.
    r2_tight = (tight["tp_grid"][1]["price"] - 100.0) / (100.0 - tight["stop"])
    r2_wide = (wide["tp_grid"][1]["price"] - 100.0) / (100.0 - wide["stop"])
    assert r2_tight == pytest.approx(2.72)
    assert r2_wide == pytest.approx(2.72)


@pytest.mark.parametrize("mfe_r, expected", [
    (0.59, None), (0.60, 0.20), (1.49, 0.20),
    (1.50, 0.85), (2.10, 1.60),
])
def test_profit_lock_ladder(mfe_r, expected):
    assert sb.profit_lock_r(mfe_r) == expected


def test_profit_lock_stop_handles_long_and_short():
    assert sb.profit_lock_stop(100.0, "LONG", 2.0, 1.5) == (101.7, 0.85)
    assert sb.profit_lock_stop(100.0, "SHORT", 2.0, 2.1) == (96.8, 1.60)


# ── evaluate_symbol: complete path and key rejections ──
def make_full_setup(direction="LONG"):
    """1H: support 95 (swing low), fresh touch, bounce candle, price 95.5
    at the range bottom. 4H: level around 95 confirmed, trend UP/DOWN."""
    base = [(100, 101, 99, 100)] * 20
    swing = [(100, 101, 95, 100)]           # swing low @95 (level)
    middle = [(100, 101, 99, 100)] * 20
    # Recent candles: level touch plus lower wick ≥40%.
    fresh = [(96, 96.5, 95.1, 96.3), (96.3, 96.6, 95.2, 96.4),
             (96.4, 96.5, 95.05, 96.2), (96.2, 96.4, 95.1, 96.3)]
    df1 = df_from(base + swing + middle + fresh)

    rows4 = [(100, 101, 99, 100)] * 20
    rows4[8] = (100, 101, 95.2, 100)        # 4H swing low ~95.2 (within 1% of 95)
    up = list(np.linspace(100, 103, 7))     # trend +3% → UP
    rows4 += [(c, c + 0.2, c - 0.2, c) for c in up]
    df4 = df_from(rows4)

    price = 95.5
    if direction == "SHORT":
        return df1, df4, price  # negative tests do not need the mirrored setup
    return df1, df4, price


def test_evaluate_symbol_full_pass_long():
    df1, df4, price = make_full_setup()
    cand, reason = sb.evaluate_symbol("TEST/USDT", df1, df4, price)
    assert reason is None, reason
    assert cand["action"] == "buy"
    assert cand["source"] == "strategy_b"
    assert cand["exit_model"] == "fixed_grid"
    assert cand["confirmed_4h"] is True
    assert cand["trend_4h"] == "UP"
    assert cand["level_quality"]["score"] >= sb.MIN_LEVEL_QUALITY
    assert cand["expected_value_r"] >= sb.MIN_EXPECTANCY_R
    assert cand["stop_price"] < price
    assert len(cand["tp_grid"]) == 2
    assert cand["playbook"] == "strategy_b"


def test_evaluate_symbol_flat_trend_blocks():
    df1, df4, price = make_full_setup()
    flat4 = df4.copy()
    flat4["close"] = 100.0
    flat4["open"] = 100.0
    cand, reason = sb.evaluate_symbol("TEST/USDT", df1, flat4, price)
    assert cand is None
    assert reason == "trend_4h_flat_blocks_long"


def test_evaluate_symbol_no_4h_confirmation_blocks():
    df1, _, price = make_full_setup()
    plain4 = df_from([(100, 100.4, 99.6, 100)] * 20
                     + [(c, c + 0.2, c - 0.2, c) for c in np.linspace(100, 103, 7)])
    cand, reason = sb.evaluate_symbol("TEST/USDT", df1, plain4, price)
    assert cand is None
    assert reason == "no_4h_confirmation"


def test_evaluate_symbol_range_pos_blocks_long_at_top(monkeypatch):
    # Same setup, but price is artificially at the top of the range.
    df1, df4, _ = make_full_setup()
    # Do not build resistance at 110: pass a top-of-range price without a
    # nearby level so an earlier rejection fires first. Test the range block
    # directly with support high in a narrow 48-candle range.
    rows = [(95.4, 95.6, 95.0, 95.5)] * 60   # recent range ~95..95.6
    rows[10] = (95.4, 95.6, 94.0, 95.5)      # add a low to create the range
    narrow = df_from([(100, 101, 99, 100)] * 5 + [(100, 101, 95, 100)]
                     + [(100, 101, 99, 100)] * 5 + rows)
    # Price 95.5 in a narrow 94..95.6 range: rpos ~ 93 > 70, so block.
    monkeypatch.setattr(
        sb,
        "nearest_level",
        lambda price, levels: {"level": 95.0, "dist_pct": 0.2, "type": "support"},
    )
    cand, reason = sb.evaluate_symbol("TEST/USDT", narrow, df4, 95.5)
    assert cand is None
    assert reason == "long_too_high_in_range"


def test_evaluate_symbol_insufficient_data():
    df1, df4, price = make_full_setup()
    cand, reason = sb.evaluate_symbol("TEST/USDT", df1.head(5), df4, price)
    assert reason == "insufficient_1h_data"
    cand, reason = sb.evaluate_symbol("TEST/USDT", df1, df4, 0)
    assert reason == "no_price"


def make_15m_long_trigger(last_volume=150.0):
    history = [(100.0, 100.2, 99.8, 100.0, 100.0)] * 28
    trigger = [
        (100.0, 100.5, 99.75, 100.4, last_volume),
        (100.4, 101.1, 100.3, 101.0, last_volume),
    ]
    return df_from(history + trigger)


def test_15m_trigger_accepts_fresh_liquid_impulse():
    result = sb.evaluate_15m_trigger(
        make_15m_long_trigger(),
        direction="LONG",
        level=99.8,
        current_price=101.02,
        benchmark_return_pct=0.5,
    )

    assert result["passed"] is True
    assert result["reason"] == "confirmed"
    assert result["volume_ratio"] >= 1.0
    assert result["impulse_atr"] > 0
    assert result["benchmark_participation"] > 1.0


def test_15m_trigger_rejects_directional_move_without_volume():
    result = sb.evaluate_15m_trigger(
        make_15m_long_trigger(last_volume=20.0),
        direction="LONG",
        level=99.8,
        current_price=101.02,
    )

    assert result["passed"] is False
    assert result["reason"] == "weak_directional_volume"


def test_15m_trigger_rejects_weak_rebound_after_dominant_sell_candle():
    """Regression: a large sell impulse followed by two low-volume green
    candles must not be promoted to a fresh long impulse."""
    history = [(100.0, 100.2, 99.8, 100.0, 100.0)] * 28
    selloff_and_bounce = [
        (100.0, 100.1, 98.0, 98.1, 245_684.0),
        (98.1, 99.0, 98.0, 98.8, 45_630.0),
        (98.8, 99.5, 98.5, 99.3, 26_216.0),
    ]
    result = sb.evaluate_15m_trigger(
        df_from(history + selloff_and_bounce),
        direction="LONG",
        level=98.0,
        current_price=99.3,
    )

    assert result["passed"] is False
    assert result["reason"] == "dominant_prior_opposite_15m_candle"
    assert result["prior_volume_ratio"] > 3.0
    assert result["prior_body_ratio"] > 1.25


def test_repeated_hourly_resistance_blocks_long_under_nearby_wall():
    """Regression: repeated failed hourly tests of an overhead level veto a
    support bounce; a historical one-off break does not erase the wall."""
    rows = [(4.80, 4.85, 4.75, 4.80, 100.0)] * 32
    rows += [
        (4.94, 4.978, 4.89, 4.91, 100.0),
        (4.92, 4.979, 4.88, 4.90, 100.0),
        (4.91, 5.091, 4.87, 4.90, 100.0),  # isolated break-and-reject
        (4.93, 4.977, 4.89, 4.90, 100.0),
        (4.92, 4.978, 4.88, 4.90, 100.0),
    ]
    context = sb.opposing_level_rejections(
        df_from(rows), price=4.95, direction="LONG"
    )

    assert context["blocked"] is True
    assert context["level"] == pytest.approx(4.978, abs=0.01)
    assert context["rejection_count"] == 4
    assert context["lookback_hours"] == 36


def test_evaluate_symbol_vetoes_long_without_room_to_defended_wall(monkeypatch):
    """With enforcement enabled, a repeatedly-defended overhead wall closer
    than TP1 (after fees) vetoes the entry through the obstacle map.  The
    veto ships advisory-only by default (see OBSTACLE_VETO_ENABLED) — the
    wall-pressure telemetry alone never blocks (APT #40 broke a
    heavily-tested range top)."""
    monkeypatch.setattr(sb, "OBSTACLE_VETO_ENABLED", True)
    df1, df4, price = make_full_setup()
    # Keep the valid support at 95.0 closest to price, while adding four
    # rejected attempts at 96.1 (0.63% overhead) in the 36-hour context.
    for index in range(30, 34):
        df1.loc[index] = {
            "open": 96.0,
            "high": 96.1,
            "low": 95.7,
            "close": 95.8,
            "volume": 100.0,
        }

    candidate, reason = sb.evaluate_symbol("TEST/USDT", df1, df4, price)

    assert candidate is None
    assert reason == "insufficient_free_space_to_obstacle"


def test_15m_trigger_rejects_pair_that_does_not_follow_active_btc():
    result = sb.evaluate_15m_trigger(
        make_15m_long_trigger(),
        direction="LONG",
        level=99.8,
        current_price=101.02,
        benchmark_return_pct=5.0,
    )

    assert result["passed"] is False
    assert result["reason"] == "underperforming_active_btc"


def test_15m_trigger_rejects_live_reversal_after_closed_confirmation():
    result = sb.evaluate_15m_trigger(
        make_15m_long_trigger(),
        direction="LONG",
        level=99.8,
        current_price=100.6,
    )

    assert result["passed"] is False
    assert result["reason"] == "live_price_reversed_trigger"


def test_15m_trigger_rejects_chasing_after_closed_confirmation():
    result = sb.evaluate_15m_trigger(
        make_15m_long_trigger(),
        direction="LONG",
        level=99.8,
        current_price=101.3,
    )

    assert result["passed"] is False
    assert result["reason"] == "live_price_chased_trigger"


def test_15m_trigger_rejects_multi_candle_opposite_leg():
    """The displacement veto sees a LEG of red candles, not only the single
    candle immediately before the confirmation window."""
    history = [(100.0, 100.2, 99.8, 100.0, 100.0)] * 28
    selloff_leg = [
        (101.5, 101.6, 100.4, 100.5, 90_000.0),
        (100.5, 100.6, 99.4, 99.5, 80_000.0),
        (99.5, 99.6, 98.0, 98.1, 75_000.0),
    ]
    bounce = [
        (98.1, 99.0, 98.0, 98.8, 45_630.0),
        (98.8, 99.5, 98.5, 99.3, 26_216.0),
    ]
    result = sb.evaluate_15m_trigger(
        df_from(history + selloff_leg + bounce),
        direction="LONG",
        level=98.0,
        current_price=99.3,
    )

    assert result["passed"] is False
    assert result["reason"] == "dominant_prior_opposite_15m_candle"
    assert result["leg_candles"] == 3


def test_15m_trigger_rejects_unconfirmed_reclaim():
    """A leg that traded THROUGH the level needs a real recovery, not merely
    two closes back above it."""
    history = [(100.0, 100.2, 99.8, 100.0, 100.0)] * 28
    # Break below the level on real volume, but modest leg size so the
    # dominant-opposite veto stays quiet (body ~0.6 ATR).
    breakdown = [(100.0, 100.1, 97.2, 99.85, 60_000.0)]
    weak_reclaim = [
        (99.85, 100.4, 99.7, 100.3, 9_000.0),
        (100.3, 100.9, 100.2, 100.8, 8_000.0),
    ]
    result = sb.evaluate_15m_trigger(
        df_from(history + breakdown + weak_reclaim),
        direction="LONG",
        level=99.8,
        current_price=100.82,
    )

    assert result["passed"] is False
    assert result["reason"] == "unconfirmed_level_reclaim"


def test_15m_trigger_accepts_reclaim_with_real_recovery():
    """The same pierced level passes once the recovery answers the leg in
    both range and volume and every confirmation close held the level."""
    history = [(100.0, 100.2, 99.8, 100.0, 100.0)] * 28
    breakdown = [(100.0, 100.1, 99.2, 99.85, 20_000.0)]
    strong_reclaim = [
        (99.85, 100.4, 99.7, 100.3, 18_000.0),
        (100.3, 101.1, 100.2, 101.0, 19_000.0),
    ]
    result = sb.evaluate_15m_trigger(
        df_from(history + breakdown + strong_reclaim),
        direction="LONG",
        level=99.8,
        current_price=101.02,
    )

    assert result["passed"] is True


def test_obstacle_free_space_blocks_tp1_behind_defended_wall():
    """INJ #43 shape: entry 4.863, stop-risk 0.1134, wall 4.978 with four
    hourly rejections — TP1 sits AT the wall, free space < 1R after fees."""
    rows = [(4.80, 4.85, 4.75, 4.80, 100.0)] * 30
    rows += [
        (4.94, 4.978, 4.89, 4.91, 100.0),
        (4.92, 4.979, 4.88, 4.90, 100.0),
        (4.93, 4.977, 4.89, 4.90, 100.0),
        (4.92, 4.978, 4.88, 4.86, 100.0),
    ]
    result = sb.obstacle_free_space(
        df_from(rows), price=4.863, direction="LONG", risk_per_unit=0.1134,
    )

    assert result["rejection_count"] >= 2
    assert result["free_r"] < 1.0
    assert result["blocked"] is True


def test_obstacle_free_space_ignores_broken_wall():
    """A wall the price has CLOSED beyond in the last hourly candles is a
    confirmed breakout, not an obstacle."""
    rows = [(4.80, 4.85, 4.75, 4.80, 100.0)] * 30
    rows += [
        (4.94, 4.978, 4.89, 4.91, 100.0),
        (4.92, 4.979, 4.88, 4.90, 100.0),
        (4.93, 4.977, 4.89, 4.90, 100.0),
        (4.95, 5.05, 4.93, 5.02, 100.0),   # closes above the wall
        (5.02, 5.06, 4.95, 4.99, 100.0),   # retest from above
    ]
    result = sb.obstacle_free_space(
        df_from(rows), price=4.96, direction="LONG", risk_per_unit=0.11,
    )

    assert result["blocked"] is False


def test_obstacle_free_space_allows_distant_wall():
    rows = [(4.80, 4.85, 4.75, 4.80, 100.0)] * 30
    rows += [
        (4.94, 5.30, 4.89, 4.91, 100.0),
        (4.92, 5.30, 4.88, 4.90, 100.0),
        (4.93, 5.30, 4.89, 4.90, 100.0),
    ]
    result = sb.obstacle_free_space(
        df_from(rows), price=4.86, direction="LONG", risk_per_unit=0.11,
    )

    # wall 5.30 is ~4R away — beyond min_free_r, entry allowed
    assert result["blocked"] is False
