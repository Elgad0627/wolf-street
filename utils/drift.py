"""
Regime-drift / strategy-decay detection — pure math, no LLM.

Two signals:
1. Rolling (not cumulative) profit factor per playbook — catches decay fast,
   since an all-time PF never "forgets" a strategy's earlier good run.
2. Live-vs-backtest divergence for an active Flash strategy — its own
   90-day backtest promised a certain expectancy-R; if live trades are
   badly underperforming that promise, the market likely changed since
   the strategy was proven, not that the backtest lied.
"""

ROLLING_WINDOW_TRADES = 10
ROLLING_DEMOTE_PF_BELOW = 1.0
DIVERGENCE_MIN_LIVE_TRADES = 10
DIVERGENCE_RATIO_BELOW = 0.5   # live expectancy under half the backtest promise = diverging


def rolling_playbook_pf(closed_trades: list[dict], window: int = ROLLING_WINDOW_TRADES) -> dict:
    """Profit factor per playbook on the trailing `window` closed trades only."""
    by_playbook: dict[str, list[dict]] = {}
    for t in (closed_trades or []):
        pb = t.get("playbook")
        if not pb:
            continue
        by_playbook.setdefault(pb, []).append(t)

    result = {}
    for pb, trades in by_playbook.items():
        recent = trades[-window:]
        gross_win = sum(t.get("pnl", 0) for t in recent if (t.get("pnl") or 0) > 0)
        gross_loss = sum(abs(t.get("pnl", 0)) for t in recent if (t.get("pnl") or 0) <= 0)
        pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (999.0 if gross_win > 0 else 0.0)
        result[pb] = {
            "trades": len(recent),
            "profit_factor": pf,
            "net": round(sum(t.get("pnl", 0) for t in recent), 2),
            "decaying": len(recent) >= window and pf < ROLLING_DEMOTE_PF_BELOW,
        }
    return result


def live_vs_backtest_divergence(closed_trades: list[dict], strategy: dict,
                                window: int = DIVERGENCE_MIN_LIVE_TRADES) -> dict | None:
    """None when there's no backtest baseline yet or too few live trades to
    judge — a strategy earns a verdict only once it has a real sample."""
    backtest = (strategy or {}).get("backtest")
    if not backtest or "expectancy_r" not in backtest:
        return None
    strategy_name = (strategy.get("raw") or "")[:80]
    if not strategy_name:
        return None

    matched = [t for t in (closed_trades or [])
              if t.get("source") == "flash_strategy" and t.get("strategy_name") == strategy_name]
    recent = matched[-window:]
    if len(recent) < window:
        return None

    r_multiples = [(t.get("pnl") or 0) / t["risk_amount"] for t in recent if t.get("risk_amount")]
    if not r_multiples:
        return None

    live_expectancy_r = round(sum(r_multiples) / len(r_multiples), 3)
    backtest_expectancy_r = backtest["expectancy_r"]
    diverging = live_expectancy_r < 0 or (
        backtest_expectancy_r > 0 and live_expectancy_r < backtest_expectancy_r * DIVERGENCE_RATIO_BELOW
    )
    return {
        "strategy_name": strategy_name,
        "live_trades": len(recent),
        "live_expectancy_r": live_expectancy_r,
        "backtest_expectancy_r": backtest_expectancy_r,
        "diverging": diverging,
    }
