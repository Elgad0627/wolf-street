"""Turns an approved Raven strategy_hypothesis/strategy_switch proposal into
an active Flash strategy dict -- no re-backtest needed, since the
walk-forward test result it already passed is shaped identically to what a
manually-submitted strategy's own backtest gate produces (main.py's
_backtest_and_gate)."""
from datetime import datetime


def build_active_strategy_from_proposal(proposal: dict) -> dict:
    strat = dict(proposal["strategy"])
    strat["backtest"] = proposal["walk_forward"]["test"]
    strat["status"] = "active"
    strat["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    strat["message"] = proposal.get("summary", "A Raven strategy was activated.")
    strat["matched_symbols"] = []
    strat["last_match"] = None
    return strat
