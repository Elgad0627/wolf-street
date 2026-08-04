from utils.drift import live_vs_backtest_divergence, rolling_playbook_pf, ROLLING_WINDOW_TRADES


def test_rolling_playbook_pf_uses_trailing_window_only():
    old_wins = [{"playbook": "trend_pullback", "pnl": 50} for _ in range(20)]  # would dominate all-time PF
    recent_losses = [{"playbook": "trend_pullback", "pnl": -20} for _ in range(10)]
    result = rolling_playbook_pf(old_wins + recent_losses, window=10)
    assert result["trend_pullback"]["trades"] == 10
    assert result["trend_pullback"]["profit_factor"] == 0.0  # all losses in the trailing window
    assert result["trend_pullback"]["decaying"] is True


def test_rolling_playbook_pf_not_decaying_with_too_few_trades():
    trades = [{"playbook": "range_fade", "pnl": -5} for _ in range(3)]
    result = rolling_playbook_pf(trades, window=10)
    assert result["range_fade"]["trades"] == 3
    assert result["range_fade"]["decaying"] is False  # fewer than window trades — not judged yet


def test_rolling_playbook_pf_default_window():
    trades = [{"playbook": "p1", "pnl": 5} for _ in range(15)]
    result = rolling_playbook_pf(trades)
    assert result["p1"]["trades"] == ROLLING_WINDOW_TRADES


def _strategy(expectancy_r=0.5, raw="RSI < 30 buy"):
    return {"raw": raw, "backtest": {"expectancy_r": expectancy_r}}


def _flash_trade(pnl, risk_amount, strategy_name):
    return {"source": "flash_strategy", "strategy_name": strategy_name,
           "pnl": pnl, "risk_amount": risk_amount}


def test_divergence_none_without_backtest_baseline():
    assert live_vs_backtest_divergence([], {"raw": "x"}) is None
    assert live_vs_backtest_divergence([], {}) is None


def test_divergence_none_with_too_few_live_trades():
    strategy = _strategy()
    trades = [_flash_trade(-5, 10, strategy["raw"][:80]) for _ in range(3)]
    assert live_vs_backtest_divergence(trades, strategy, window=10) is None


def test_divergence_flags_underperformance():
    strategy = _strategy(expectancy_r=1.0)
    name = strategy["raw"][:80]
    trades = [_flash_trade(-10, 10, name) for _ in range(10)]   # each trade: -1R
    result = live_vs_backtest_divergence(trades, strategy, window=10)
    assert result is not None
    assert result["live_expectancy_r"] == -1.0
    assert result["diverging"] is True


def test_divergence_not_flagged_when_live_matches_backtest():
    strategy = _strategy(expectancy_r=1.0)
    name = strategy["raw"][:80]
    trades = [_flash_trade(10, 10, name) for _ in range(10)]    # each trade: +1R, matches promise
    result = live_vs_backtest_divergence(trades, strategy, window=10)
    assert result["diverging"] is False


def test_divergence_ignores_trades_from_other_strategies():
    strategy = _strategy()
    trades = [_flash_trade(-10, 10, "some other strategy") for _ in range(10)]
    assert live_vs_backtest_divergence(trades, strategy, window=10) is None
