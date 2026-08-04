"""Correctness of the backtest engine itself.

Every conclusion about Strategy B is only worth what this engine is worth, so
the pessimistic conventions it claims to follow are pinned here: a stop on the
entry bar is a real loss, a bar that touches both levels resolves as the loss,
the runner's breakeven stop is live from the moment TP1 fills, a position still
open when the data ends is flagged instead of quietly dropped, and the desk can
hold exactly one Strategy B position no matter how many signals fire.

The real `utils.strategy_b` supplies the grid maths — a stubbed rule module
could agree with a wrong engine.
"""
import pandas as pd
import pytest

from scripts.backtest_portfolio import (
    MAX_OPEN_POSITIONS, MAX_SAME_DIRECTION, Portfolio, risk_gate, simulate,
)
from utils import strategy_b as sb
from utils.b_exit_sim import CostModel, RISK_USD, simulate_exit

FREE = CostModel(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)   # isolate mechanics from costs
START = pd.Timestamp("2026-01-01 00:00", tz="UTC")

# entry 100, level 98, atr 0 -> stop 98, R = 2.0, TP1 = 102, TP2 = 105.44
ENTRY = 100.0
LEVEL = 98.0
TP1 = 102.0


def bars(rows):
    """rows: [(open, high, low, close)] on a 15m clock."""
    idx = pd.date_range(START, periods=len(rows), freq="15min")
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)
    return (df["high"].to_numpy(), df["low"].to_numpy(),
            df["close"].to_numpy(), df["open"].to_numpy(), df.index)


def run(rows, direction="LONG", costs=FREE, level=LEVEL, expiry_hours=None):
    highs, lows, closes, opens, times = bars(rows)
    return simulate_exit(sb, direction, float(opens[0]), level, 0.0,
                         highs, lows, closes, opens, times, 0,
                         expiry_hours=expiry_hours, costs=costs)


def flat(n, price=100.2):
    return [(price, price + 0.1, price - 0.1, price)] * n


# ───────────────────── exit simulator ─────────────────────
def test_grid_assumptions_hold():
    """If the rule file's grid moves, every hand-computed R below is void."""
    levels = sb.calc_trade_levels(ENTRY, "LONG", LEVEL, 0.0)
    assert levels["stop"] == 98.0
    assert levels["tp_grid"][0]["price"] == pytest.approx(102.0)
    assert levels["tp_grid"][0]["fraction"] == pytest.approx(0.40)


def test_stop_on_the_entry_bar_is_a_real_loss():
    """The old per-symbol engine skipped the entry bar and silently deleted
    these trades."""
    res = run([(100.0, 100.5, 97.0, 98.5)] + flat(3))
    assert res["reason"] == "stop_loss"
    assert res["r"] == pytest.approx(-1.0)
    assert res["close_idx"] == 0


def test_bar_touching_both_stop_and_target_resolves_as_the_loss():
    """Intrabar sequence is unknowable, so the worse branch is assumed."""
    res = run([(100.0, 103.0, 97.0, 101.0)] + flat(3))
    assert res["reason"] == "stop_loss"
    assert res["r"] == pytest.approx(-1.0)


def test_tp1_partial_then_breakeven_stop_on_the_runner():
    res = run([
        (100.0, 100.2, 99.8, 100.0),      # nothing
        (100.0, 102.5, 101.0, 102.0),     # TP1 fills, stop -> profit lock
        (102.0, 100.5, 99.0, 99.5),       # runner taken out at the locked stop
    ])
    assert res["reason"] == "protective_stop"
    assert res["tp1_done"] is True
    # 40% booked at +1R, 60% at the +0.20R ladder lock
    assert res["r"] == pytest.approx(0.4 * 1.0 + 0.6 * 0.20, abs=1e-6)
    assert res["stop_final"] == pytest.approx(100.4)


def test_breakeven_stop_wins_over_tp2_inside_the_same_bar():
    """Once TP1 has filled, an adverse extreme closes the runner even if the
    same bar also printed TP2."""
    res = run([
        (100.0, 102.5, 101.0, 102.0),     # TP1
        (102.0, 106.0, 99.0, 105.0),      # touches the BE stop AND TP2
    ])
    assert res["reason"] == "protective_stop"


def test_full_run_to_tp2():
    res = run([
        (100.0, 100.2, 99.8, 100.0),
        (100.0, 106.0, 101.0, 105.5),     # TP1 and TP2, never back to the stop
    ])
    assert res["reason"] == "take_profit"
    assert res["r"] == pytest.approx(0.4 * 1.0 + 0.6 * 2.72, abs=1e-6)


def test_expiry_closes_at_market_before_tp1():
    res = run([(100.0, 100.3, 99.7, 100.1)] + flat(200), expiry_hours=48.0)
    assert res["reason"] == "expiry_time_stop"
    assert res["held_h"] >= 48.0
    assert res["tp1_done"] is False


def test_expiry_does_not_fire_after_tp1():
    """Live only time-stops positions that never reached TP1."""
    res = run([(100.0, 102.5, 101.0, 102.0)] + flat(400, price=102.0),
              expiry_hours=48.0)
    assert res["reason"] != "expiry_time_stop"


def test_position_open_when_data_ends_is_flagged_not_dropped():
    res = run([(100.0, 100.3, 99.7, 100.1)] + flat(5), expiry_hours=0.0)
    assert res["open_at_end"] is True
    assert res["reason"] == "open_at_end"


def test_short_mirrors_the_long_conventions():
    res = simulate_exit(
        sb, "SHORT", 100.0, 102.0, 0.0,
        *bars([(100.0, 103.0, 99.5, 102.5)] + flat(3)), 0, costs=FREE,
    )
    assert res["reason"] == "stop_loss"
    assert res["r"] == pytest.approx(-1.0)


def test_longs_pay_funding_and_shorts_receive_it():
    rows = [(100.0, 100.3, 99.7, 100.1)] + flat(60)      # ~15h held
    funded = CostModel(0.0, 0.0, 0.0, 0.0, 0.0, 0.0001)
    long_free = run(rows, costs=FREE)
    long_funded = run(rows, costs=funded)
    assert long_funded["funding"] > 0                     # a cost to the long
    assert long_funded["r"] < long_free["r"]

    short_rows = [(100.0, 100.3, 99.7, 100.1)] + flat(60, price=99.8)
    highs, lows, closes, opens, times = bars(short_rows)
    short_funded = simulate_exit(sb, "SHORT", 100.0, 102.0, 0.0, highs, lows,
                                 closes, opens, times, 0, costs=funded)
    assert short_funded["funding"] < 0                    # a credit to the short


def test_costs_scale_the_result_monotonically():
    rows = [(100.0, 100.5, 97.0, 98.5)] + flat(3)
    r_free = run(rows, costs=FREE)["r"]
    r_live = run(rows, costs=CostModel.scaled(1.0))["r"]
    r_stress = run(rows, costs=CostModel.scaled(1.5))["r"]
    assert r_free > r_live > r_stress
    assert r_free == pytest.approx(-1.0)


def test_cancelled_setup_returns_none_instead_of_a_guess():
    """A level the price already crossed produces a nonsense stop; live
    cancels the signal and so must the engine."""
    assert run(flat(4), level=101.0) is None


# ───────────────────── live risk gate ─────────────────────
def gate_signal(symbol="BTC/USDT", price=100.0, stop=98.0, action="buy"):
    m = 1 if action == "buy" else -1
    risk = abs(price - stop)
    return {
        "symbol": symbol, "price": price, "stop_price": stop, "action": action,
        "atr_1h": price * 0.01,
        "tp_grid": [
            {"price": price + m * risk * 1.0, "fraction": 0.40},
            {"price": price + m * risk * 2.72, "fraction": 0.60},
        ],
    }


def test_gate_approves_a_well_formed_signal():
    assert risk_gate(gate_signal(), []) is None


def test_gate_rejects_a_stop_too_tight_to_pay_for_itself():
    """Round-trip taker + entry slippage may not exceed 15% of R — this is the
    single most common rejection in the 180-day run."""
    assert risk_gate(gate_signal(stop=99.5), []) == \
        "costs exceed 15% of risk (stop too tight)"
    assert risk_gate(gate_signal(stop=98.5), []) is None


def test_gate_enforces_one_position_per_symbol():
    held = [{"symbol": "BTC/USDT", "action": "buy", "risk_frac": 0.001}]
    assert risk_gate(gate_signal(), held) == "already holding position on symbol"


def test_gate_enforces_max_open_and_max_same_direction():
    many = [{"symbol": f"S{i}/USDT", "action": "buy", "risk_frac": 0.001}
            for i in range(MAX_OPEN_POSITIONS)]
    assert risk_gate(gate_signal(), many) == "max open positions reached"
    same = [{"symbol": f"S{i}/USDT", "action": "buy", "risk_frac": 0.001}
            for i in range(MAX_SAME_DIRECTION)]
    assert risk_gate(gate_signal(), same) == "max same-direction positions"


def test_gate_rejects_an_inverted_grid():
    bad = gate_signal()
    bad["tp_grid"] = [{"price": 99.0, "fraction": 0.4},
                      {"price": 105.0, "fraction": 0.6}]
    assert risk_gate(bad, []) == "fixed_grid buy targets invalid"


# ───────────────────── portfolio simulation ─────────────────────
def make_signal(symbol, ts, bar, quality, trigger, price=100.0, level=98.0):
    # atr_1h stays 0 so the stop is the bare level: simulate_exit re-derives
    # the grid from atr_1h, and any other value would pad the stop away from
    # the hand-computed 98.0 these fixtures rely on.
    levels = sb.calc_trade_levels(price, "LONG", level, 0.0)
    return {
        "symbol": symbol, "bar": bar, "ts": ts, "price": price,
        "direction": "LONG", "action": "buy",
        "stop_price": levels["stop"], "stop_pct": levels["stop_pct"],
        "tp_grid": levels["tp_grid"], "level": level, "level_type": "support",
        "atr_1h": 0.0, "level_quality": quality,
        "trigger_score": trigger, "model_ev_r": 0.5, "btc_regime": "NEUTRAL",
        "range_pos": 0.2, "dist_pct": 0.5, "trend_4h": "UP", "features": {},
    }


def make_bars(rows):
    highs, lows, closes, opens, times = bars(rows)
    return {"index": {ts: i for i, ts in enumerate(times)}, "times": times,
            "open": opens, "high": highs, "low": lows, "close": closes}


CFG = {"min_level": 0.0, "min_trigger": 0.0, "daily_stop_r": 0.0,
       "desk_guard_hours": 0.0, "empirical_min_trades": 8}


def test_only_one_strategy_position_and_ranking_picks_the_winner():
    """Two candidates fire on the same bar; the desk has one slot, so the
    higher-ranked one trades and the other is recorded as passed over."""
    winner_rows = [(100.0, 100.2, 99.8, 100.0)] + flat(8)
    loser_rows = [(100.0, 100.2, 99.8, 100.0)] + flat(8)
    all_bars = {"AAA/USDT": make_bars(winner_rows), "BBB/USDT": make_bars(loser_rows)}
    times = all_bars["AAA/USDT"]["times"]

    weak = make_signal("AAA/USDT", times[0], 0, quality=0.55, trigger=0.50)
    strong = make_signal("BBB/USDT", times[0], 0, quality=0.80, trigger=0.95)
    signals = {"AAA/USDT": {"accepted": [weak], "rejected": []},
               "BBB/USDT": {"accepted": [strong], "rejected": []}}

    pf = simulate(signals, all_bars, times, sb, CFG, costs=FREE)
    assert len(pf.trades) == 1
    assert pf.trades[0]["symbol"] == "BBB/USDT"          # higher rank_score
    assert strong["rank_score"] > weak["rank_score"]
    assert weak["outcome"] == "ranked_not_selected"


def test_signal_on_bar_close_fills_at_the_next_bar_open():
    rows = [(100.0, 100.2, 99.8, 100.0), (100.0, 100.2, 99.8, 100.0)] + flat(8)
    all_bars = {"AAA/USDT": make_bars(rows)}
    times = all_bars["AAA/USDT"]["times"]
    sig = make_signal("AAA/USDT", times[0], 0, quality=0.7, trigger=0.8)
    pf = simulate({"AAA/USDT": {"accepted": [sig], "rejected": []}},
                  all_bars, times, sb, CFG, costs=FREE)
    assert len(pf.trades) == 1
    # signalled on the bar closing at times[0], opened on the next bar
    assert pf.trades[0]["signal_ts"] == times[0].isoformat()
    assert pf.trades[0]["opened"] == times[1].isoformat()


def test_stop_like_close_starts_the_symbol_and_strategy_cooldowns():
    """A losing trade must silence that symbol for 24h and the whole desk for
    an hour — without this the engine re-enters the same broken setup."""
    rows = [(100.0, 100.2, 99.8, 100.0),
            (100.0, 100.5, 97.0, 98.0)] + flat(20)      # stopped on entry bar
    all_bars = {"AAA/USDT": make_bars(rows)}
    times = all_bars["AAA/USDT"]["times"]
    first = make_signal("AAA/USDT", times[0], 0, quality=0.7, trigger=0.8)
    later = make_signal("AAA/USDT", times[4], 4, quality=0.7, trigger=0.8)
    pf = simulate({"AAA/USDT": {"accepted": [first, later], "rejected": []}},
                  all_bars, times, sb, CFG, costs=FREE)

    assert len(pf.trades) == 1
    assert pf.trades[0]["reason"] == "stop_loss"
    assert later["outcome"] == "blocked"
    assert later["block_reason"] in (
        "strategy_stop_loss_cooldown", "symbol_stop_loss_cooldown")


def test_expectancy_floor_blocks_a_symbol_with_a_bad_record():
    pf = Portfolio(sb, CFG, FREE)
    sig = make_signal("AAA/USDT", START, 0, quality=0.7, trigger=0.8)
    assert pf.blocked_reason(sig, START) is None
    # the blend is weighted len/(len+20), so a handful of losses is not yet
    # enough to override a +0.5R model EV — a long losing record is
    pf.symbol_history["AAA/USDT"] = [-1.0] * 8
    assert pf.blocked_reason(sig, START) is None
    pf.symbol_history["AAA/USDT"] = [-1.0] * 20
    assert pf.blocked_reason(sig, START) == "strategy_b_expectancy_below_min"


def test_quality_and_trigger_floors_are_applied_before_ranking():
    pf = Portfolio(sb, {**CFG, "min_level": 0.9}, FREE)
    sig = make_signal("AAA/USDT", START, 0, quality=0.7, trigger=0.8)
    assert pf.blocked_reason(sig, START) == "level_quality_below_floor"
    pf = Portfolio(sb, {**CFG, "min_trigger": 0.9}, FREE)
    assert pf.blocked_reason(sig, START) == "trigger_score_below_floor"
