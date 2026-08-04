"""
Loss-streak diagnostics — an honest, no-recommendation fact surface for what
just happened after consecutive losing trades. Never adjusts risk, never
recommends a new entry; it can raise a protective pause when the desk is
clearly out of rhythm.

closed_trades is append-order chronological (PositionManager.close_position
only ever appends) -- both functions here walk from the end without
re-sorting, same convention utils/mistake_mining.py and
playbook_engine.on_cooldown already rely on.
"""
import os
from collections import Counter
from datetime import datetime, timezone
from utils.strategy_version import versioned_trades

LOSS_STREAK_MIN = 2
REVIEW_FLAG_MIN_STREAK = 2
DESK_LOSS_PAUSE_MIN_STREAK = 4
# Older than this, a loss streak is history, not an active condition — it is
# still reported (facts stay facts) but flagged stale so the AI council and
# UI stop treating days-old losses as "current consecutive losses".
LOSS_STREAK_STALE_HOURS = float(os.getenv("LOSS_STREAK_STALE_HOURS", "48"))
STOP_LIKE_CLOSE_REASONS = {
    "stop_loss", "protective_stop", "trail_stop", "time_stop",
    "flash_time_stop", "liquidation",
}

_CONTRA_TREND = {("buy", "trend_down"), ("sell", "trend_up")}


def _trade_ts(trade: dict) -> datetime | None:
    """Best-effort local timestamp of a trade: close time, else open time
    (live closes detected via exchange sync historically missed closed_at)."""
    for key in ("closed_at", "opened_at"):
        value = trade.get(key)
        if not value:
            continue
        try:
            return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
        except (TypeError, ValueError):
            continue
    return None


def diagnose_recent_losses(closed_trades: list[dict], min_streak: int = LOSS_STREAK_MIN,
                           strategy_version: str | None = None) -> dict | None:
    """None if the most recent close was a win (or there's no history yet).
    Otherwise, the full run of consecutive losses ending at the most recent
    trade, with a per-trade breakdown and simple unanimous-or-nothing
    aggregates -- no clustering, no confidence scoring, just the facts."""
    streak = []
    for trade in reversed(versioned_trades(closed_trades, strategy_version)):
        if (trade.get("pnl", 0) or 0) <= 0:
            streak.append(trade)
        else:
            break
    streak.reverse()

    if len(streak) < min_streak:
        return None

    breakdown = []
    for trade in streak:
        action = trade.get("action")
        regime = trade.get("regime")
        breakdown.append({
            "id": trade.get("id"),
            "symbol": trade.get("symbol"),
            "playbook": trade.get("playbook"),
            "action": action,
            "regime": regime,
            "close_reason": trade.get("close_reason"),
            "pnl": trade.get("pnl"),
            "mood_at_entry": trade.get("mood_at_entry"),
            "contra_trend": (action, regime) in _CONTRA_TREND,
            "opened_at": trade.get("opened_at"),
            "closed_at": trade.get("closed_at"),
        })

    regimes = {b["regime"] for b in breakdown if b["regime"]}
    reasons = {b["close_reason"] for b in breakdown if b["close_reason"]}

    last_ts = _trade_ts(streak[-1])
    age_hours = round((datetime.now() - last_ts).total_seconds() / 3600, 1) \
        if last_ts else None

    return {
        "streak_len": len(breakdown),
        "total_pnl": round(sum(b["pnl"] or 0 for b in breakdown), 2),
        "trades": breakdown,
        "common_regime": regimes.pop() if len(regimes) == 1 else None,
        "common_close_reason": reasons.pop() if len(reasons) == 1 else None,
        "contra_trend_count": sum(1 for b in breakdown if b["contra_trend"]),
        "last_loss_at": streak[-1].get("closed_at") or streak[-1].get("opened_at"),
        "age_hours": age_hours,
        # Unknown age is treated as stale on purpose: better to under-weigh an
        # undatable old streak than to let it block trading indefinitely.
        "stale": bool(age_hours is None or age_hours > LOSS_STREAK_STALE_HOURS),
    }


def consecutive_losses_by_pair(closed_trades: list[dict],
                               strategy_version: str | None = None) -> dict[tuple[str, str], int]:
    """Per (symbol, playbook), the trailing consecutive-loss count -- resets
    to 0 (and drops out of the result) the moment that pair wins again."""
    counts: dict[tuple[str, str], int] = {}
    for trade in versioned_trades(closed_trades, strategy_version):
        symbol, playbook = trade.get("symbol"), trade.get("playbook")
        if not symbol or not playbook:
            continue
        key = (symbol, playbook)
        if (trade.get("pnl", 0) or 0) <= 0:
            counts[key] = counts.get(key, 0) + 1
        else:
            counts[key] = 0
    return {key: n for key, n in counts.items() if n > 0}


def _dominant(values: list[str | None]) -> str | None:
    clean = [v for v in values if v]
    if not clean:
        return None
    value, count = Counter(clean).most_common(1)[0]
    return value if count == len(clean) else None


def build_desk_loss_review(closed_trades: list[dict],
                           min_streak: int = DESK_LOSS_PAUSE_MIN_STREAK,
                           strategy_version: str | None = None) -> dict | None:
    """Desk-level circuit breaker: four stop-like losses in a row means the
    bot should stop opening new entries and write down what changed.

    This is deliberately stricter than diagnose_recent_losses(): one loss is
    normal, two losses deserve attention, four stop-like losses deserve a
    pause until a human resumes trading.
    """
    streak = diagnose_recent_losses(closed_trades, min_streak=min_streak,
                                    strategy_version=strategy_version)
    if not streak:
        return None

    trades = streak["trades"]
    stop_like_count = sum(1 for t in trades if t.get("close_reason") in STOP_LIKE_CLOSE_REASONS)
    if stop_like_count < min_streak:
        return None

    actions = [t.get("action") for t in trades]
    regimes = [t.get("regime") for t in trades]
    playbooks = [t.get("playbook") for t in trades]
    symbols = [t.get("symbol") for t in trades]
    reasons = [t.get("close_reason") for t in trades]

    notes = []
    common_action = _dominant(actions)
    common_regime = _dominant(regimes)
    common_playbook = _dominant(playbooks)
    common_symbol = _dominant(symbols)
    common_reason = _dominant(reasons)

    if common_action:
        notes.append(f"All recent trades were {common_action.upper()}.")
    if common_regime:
        notes.append(f"Shared market regime: {common_regime}.")
    if common_playbook:
        notes.append(f"Repeated playbook: {common_playbook}.")
    if common_symbol:
        notes.append(f"Repeated symbol: {common_symbol}.")
    if common_reason:
        notes.append(f"Shared close reason: {common_reason}.")
    if streak["contra_trend_count"]:
        notes.append(f"Trades against the regime: {streak['contra_trend_count']}.")
    if not notes:
        notes.append("The losses have no single simple cause; manually review regime, news, and direction.")

    return {
        "active": True,
        "mode": "pause_new_entries",
        "triggered_by": "desk_loss_streak",
        "triggered_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "min_streak": min_streak,
        "streak_len": streak["streak_len"],
        "total_pnl": streak["total_pnl"],
        "stop_like_count": stop_like_count,
        "evidence_trade_ids": [t.get("id") for t in trades],
        "review": {
            "summary": f"{streak['streak_len']} stop-like or losing trades in a row: the bot pauses new entries.",
            "notes": notes,
            "trades": trades,
            "common_action": common_action,
            "common_regime": common_regime,
            "common_playbook": common_playbook,
            "common_symbol": common_symbol,
            "common_close_reason": common_reason,
            "contra_trend_count": streak["contra_trend_count"],
        },
    }
