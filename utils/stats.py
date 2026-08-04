"""
Honest performance statistics — the replacement for the old weight-evolution
theater. A playbook (or a symbol/playbook pair) earns or loses the right to
trade based on a real sample of its own closed trades.
"""
from utils.strategy_version import versioned_trades


def _aggregate_by_key(closed_trades: list[dict], key_fn, strategy_version: str | None = None) -> dict:
    stats = {}
    for trade in versioned_trades(closed_trades, strategy_version):
        key = key_fn(trade)
        if key is None:
            continue
        s = stats.setdefault(key, {
            "trades": 0, "wins": 0, "losses": 0,
            "gross_win": 0.0, "gross_loss": 0.0, "net": 0.0,
        })
        pnl = trade.get("pnl", 0) or 0
        s["trades"] += 1
        s["net"] = round(s["net"] + pnl, 2)
        if pnl > 0:
            s["wins"] += 1
            s["gross_win"] = round(s["gross_win"] + pnl, 2)
        else:
            s["losses"] += 1
            s["gross_loss"] = round(s["gross_loss"] + abs(pnl), 2)

    for s in stats.values():
        if s["gross_loss"] > 0:
            s["profit_factor"] = round(s["gross_win"] / s["gross_loss"], 2)
        else:
            s["profit_factor"] = 999.0 if s["gross_win"] > 0 else 0.0
        s["win_rate"] = round(s["wins"] / s["trades"] * 100, 1) if s["trades"] else 0.0
    return stats


def playbook_stats(closed_trades: list[dict], strategy_version: str | None = None) -> dict:
    """Aggregate closed trades by playbook (across all symbols): PF, net, win rate."""
    return _aggregate_by_key(closed_trades, lambda t: t.get("playbook") or None, strategy_version)


def coin_playbook_stats(closed_trades: list[dict], strategy_version: str | None = None) -> dict:
    """Same aggregation as playbook_stats(), keyed (symbol, playbook) — finer
    grained, powers Raven's per-symbol exclusion review."""
    def key(t):
        playbook, symbol = t.get("playbook"), t.get("symbol")
        return (symbol, playbook) if playbook and symbol else None
    return _aggregate_by_key(closed_trades, key, strategy_version)


def exclusion_candidates(stats: dict, min_trades: int = 15, pf_below: float = 0.8) -> list[dict]:
    """(symbol, playbook) pairs with a large-enough, clearly losing sample.
    Small samples prove nothing — mirrors the project's honest-backtesting
    rule against small-sample claims. `stats` is coin_playbook_stats() output."""
    candidates = []
    for (symbol, playbook), record in stats.items():
        if record["trades"] >= min_trades and record["profit_factor"] < pf_below:
            candidates.append({
                "symbol": symbol, "playbook": playbook,
                "trades": record["trades"], "profit_factor": record["profit_factor"],
                "net": record["net"],
            })
    candidates.sort(key=lambda c: c["profit_factor"])
    return candidates
