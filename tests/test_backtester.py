from unittest.mock import patch

import numpy as np
import pandas as pd

from utils import backtester
from utils import strategy_rules as rules


class FakeDataManager:
    def __init__(self, df):
        self.df = df

    def fetch_ohlcv_history(self, symbol, timeframe, days):
        return self.df


def _trade(net, r_multiple, closed):
    return {"symbol": "TEST/USDT", "action": "buy", "entry": 100, "exit": 101,
           "reason": "take_profit" if net > 0 else "stop_loss",
           "net": net, "r_multiple": r_multiple, "opened": closed, "closed": closed}


def make_df15(n_bars=3000, seed=5):
    """Synthetic 15m series with sharp hourly swings so RSI strategies trade."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_bars)
    base = 100 + 10 * np.sin(t / 20) + rng.standard_normal(n_bars).cumsum() * 0.3
    close = pd.Series(base)
    open_ = close.shift(1).fillna(close.iloc[0])
    high = pd.concat([open_, close], axis=1).max(axis=1) * 1.003
    low = pd.concat([open_, close], axis=1).min(axis=1) * 0.997
    idx = pd.date_range("2026-01-01", periods=n_bars, freq="15min")
    return pd.DataFrame({
        "open": open_.values, "high": high.values, "low": low.values,
        "close": close.values, "volume": np.full(n_bars, 1000.0),
    }, index=idx)


def rsi_strategy():
    return {
        "action": "buy",
        "conditions": [{"metric": "rsi", "timeframe": "1h", "operator": "lt", "value": 35}],
        "stop_loss_pct": 1.5,
        "take_profit_pct": 3.0,
    }


def test_simulation_produces_honest_trades():
    trades = backtester.simulate_symbol("TEST/USDT", make_df15(), rsi_strategy())
    assert len(trades) > 0
    for t in trades:
        assert t["reason"] in {"stop_loss", "take_profit"}
        # SL loss must exceed 1R (fees + slippage on top of the stop distance)
        if t["reason"] == "stop_loss":
            assert t["net"] < 0
            assert t["r_multiple"] < -1.0
        # TP win must be BELOW the gross 2R (costs are not free)
        if t["reason"] == "take_profit":
            assert t["net"] > 0
            assert t["r_multiple"] < 2.0


def test_no_lookahead_warmup_respected():
    df = make_df15(600)  # barely above warmup
    trades = backtester.simulate_symbol("TEST/USDT", df, rsi_strategy())
    for t in trades:
        assert pd.Timestamp(t["opened"]) >= df.index[backtester.WARMUP_BARS_15M]


def test_aggregate_report_and_gate():
    win = {"symbol": "A", "net": 30.0, "r_multiple": 0.3, "closed": "2026-01-02"}
    loss = {"symbol": "A", "net": -20.0, "r_multiple": -0.2, "closed": "2026-01-03"}

    passing = [dict(win, closed=f"2026-01-{d:02d}") for d in range(1, 16)] + \
              [dict(loss, closed=f"2026-02-{d:02d}") for d in range(1, 11)]
    report = backtester.aggregate_report(passing, 90, ["A"])
    assert report["trades"] == 25
    assert report["profit_factor"] == round(15 * 30 / (10 * 20), 2)
    assert report["passed"] is True

    few = [win, loss]
    assert backtester.aggregate_report(few, 90, ["A"])["passed"] is False

    losing = [dict(loss, closed=f"2026-01-{d:02d}") for d in range(1, 26)]
    report = backtester.aggregate_report(losing, 90, ["A"])
    assert report["passed"] is False
    assert report["max_drawdown"] == 500.0


# ── Walk-forward split ──
def test_split_walk_forward_respects_dates():
    df = make_df15(n_bars=90 * 96, seed=7)  # 90 days of 15m bars
    split = backtester.split_walk_forward(df)
    assert split is not None
    train, test = split
    assert train.index[-1] < test.index[0]
    assert (test.index[0] - df.index[0]).days >= backtester.WF_TRAIN_DAYS
    assert len(train) >= backtester.WARMUP_BARS_15M + 10
    assert len(test) >= backtester.WARMUP_BARS_15M + 10


def test_split_walk_forward_none_when_too_short():
    df = make_df15(n_bars=600, seed=7)  # way too short for a 60/30 split
    assert backtester.split_walk_forward(df) is None


def test_split_walk_forward_none_on_empty_input():
    assert backtester.split_walk_forward(None) is None


# ── Walk-forward run: the `passed` recomputation is the risky part ──
@patch("utils.backtester.simulate_symbol")
def test_run_walk_forward_passes_when_both_windows_clear_wf_gate(mock_sim):
    df = make_df15(n_bars=90 * 96, seed=1)
    fb = backtester.FlashBacktester(FakeDataManager(df))

    train_trades = [_trade(30.0, 0.3, f"2026-01-{(d % 28) + 1:02d}") for d in range(20)]
    test_trades = [_trade(30.0, 0.3, f"2026-03-{(d % 28) + 1:02d}") for d in range(10)]
    mock_sim.side_effect = [train_trades, test_trades]

    result = fb.run_walk_forward(rsi_strategy(), ["TEST/USDT"])
    assert result["train"]["trades"] == 20 and result["test"]["trades"] == 10
    assert result["test"]["profit_factor"] == 999.0   # all wins, no losses
    assert result["passed"] is True


@patch("utils.backtester.simulate_symbol")
def test_run_walk_forward_fails_when_test_window_below_min_trades(mock_sim):
    df = make_df15(n_bars=90 * 96, seed=1)
    fb = backtester.FlashBacktester(FakeDataManager(df))

    train_trades = [_trade(30.0, 0.3, f"2026-01-{(d % 28) + 1:02d}") for d in range(20)]
    test_trades = [_trade(30.0, 0.3, f"2026-03-{(d % 28) + 1:02d}") for d in range(5)]  # < WF_GATE_TEST_MIN_TRADES
    mock_sim.side_effect = [train_trades, test_trades]

    result = fb.run_walk_forward(rsi_strategy(), ["TEST/USDT"])
    assert result["passed"] is False


@patch("utils.backtester.simulate_symbol")
def test_run_walk_forward_fails_when_train_window_is_broken(mock_sim):
    """A strategy that only works out-of-sample by luck must still fail —
    the train window can't be actively broken (PF < 1.0)."""
    df = make_df15(n_bars=90 * 96, seed=1)
    fb = backtester.FlashBacktester(FakeDataManager(df))

    train_trades = [_trade(-30.0, -0.3, f"2026-01-{(d % 28) + 1:02d}") for d in range(20)]  # all losses
    test_trades = [_trade(30.0, 0.3, f"2026-03-{(d % 28) + 1:02d}") for d in range(10)]      # all wins
    mock_sim.side_effect = [train_trades, test_trades]

    result = fb.run_walk_forward(rsi_strategy(), ["TEST/USDT"])
    assert result["train"]["profit_factor"] == 0.0
    assert result["passed"] is False


def test_run_walk_forward_none_when_no_symbol_has_history():
    fb = backtester.FlashBacktester(FakeDataManager(None))
    assert fb.run_walk_forward(rsi_strategy(), ["TEST/USDT"]) is None


def test_run_walk_forward_none_when_window_too_short_to_split():
    fb = backtester.FlashBacktester(FakeDataManager(make_df15(n_bars=600, seed=1)))
    assert fb.run_walk_forward(rsi_strategy(), ["TEST/USDT"]) is None


# ── Backtester/live snapshot key parity (the vocabulary-expansion trap) ──
def test_series_pack_keys_match_live_build_snapshot():
    """A metric added to strategy_rules.build_snapshot but not mirrored in
    backtester._series_pack/snapshot_at would match live but silently never
    match in backtests -- this must never drift out of sync."""
    df = make_df15(600)
    live_keys = set(rules.build_snapshot({"1h": df})["1h"].keys())
    backtest_keys = set(backtester._series_pack(df).keys())
    assert live_keys == backtest_keys


def test_simulate_symbol_with_new_metric_produces_trades():
    strategy = {
        "action": "buy",
        "conditions": [{"metric": "adx", "timeframe": "1h", "operator": "gt", "value": 5}],
        "stop_loss_pct": 1.5,
        "take_profit_pct": 3.0,
    }
    trades = backtester.simulate_symbol("TEST/USDT", make_df15(), strategy)
    assert len(trades) > 0
    for t in trades:
        assert t["reason"] in {"stop_loss", "take_profit"}


def test_simulate_symbol_respects_flash_max_hold():
    strategy = {
        "action": "buy",
        "conditions": [{"metric": "adx", "timeframe": "1h", "operator": "gt", "value": 5}],
        "stop_loss_pct": 50.0,
        "take_profit_pct": 50.0,
        "max_hold_hours": 1,
    }
    trades = backtester.simulate_symbol("TEST/USDT", make_df15(), strategy)
    assert len(trades) > 0
    assert any(t["reason"] == "flash_time_stop" for t in trades)
