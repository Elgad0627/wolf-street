"""
Post-trade excursion analytics.

Tracks MFE/MAE in R while a position is open, then freezes a compact
diagnostic summary at close. The data answers questions PnL alone cannot:
did price move in our favor first, did we give back a good move, was the
stop inside normal noise, or did the trade never get going?
"""

STOP_LIKE_REASONS = {"stop_loss", "protective_stop", "trail_stop", "time_stop", "flash_time_stop"}


def _risk_per_unit(trade: dict) -> float:
    try:
        value = float(trade.get("risk_per_unit") or 0)
    except (TypeError, ValueError):
        value = 0.0
    if value > 0:
        return value
    entry = trade.get("entry_price")
    stop = trade.get("sl")
    try:
        return abs(float(entry) - float(stop))
    except (TypeError, ValueError):
        return 0.0


def _risk_amount(trade: dict) -> float:
    try:
        value = float(trade.get("risk_amount") or 0)
    except (TypeError, ValueError):
        value = 0.0
    if value > 0:
        return value
    rpu = _risk_per_unit(trade)
    try:
        size = float(trade.get("initial_size") or trade.get("size") or 0)
    except (TypeError, ValueError):
        size = 0.0
    return rpu * size


def _round(value: float | None, ndigits: int = 4):
    return round(value, ndigits) if value is not None else None


def initialize_excursion(trade: dict) -> dict:
    """Ensure an open trade has the fields needed for MFE/MAE tracking."""
    entry = float(trade.get("entry_price") or trade.get("signal_price") or 0)
    if entry <= 0:
        return trade
    trade.setdefault("max_favorable_price", round(entry, 6))
    trade.setdefault("max_adverse_price", round(entry, 6))
    trade.setdefault("mfe", 0.0)
    trade.setdefault("mae", 0.0)
    trade.setdefault("mfe_r", 0.0)
    trade.setdefault("mae_r", 0.0)
    return trade


def update_excursion(trade: dict, price: float) -> dict:
    """Update maximum favorable/adverse excursion from a new observed price.

    This is polling-based in live mode, so it is an honest lower-resolution
    estimate rather than a claim about every tick inside the trade.
    """
    try:
        price = float(price)
        entry = float(trade.get("entry_price") or 0)
    except (TypeError, ValueError):
        return trade
    if price <= 0 or entry <= 0:
        return trade

    initialize_excursion(trade)
    action = trade.get("action")
    if action == "sell":
        favorable = max(0.0, entry - price)
        adverse = max(0.0, price - entry)
        if favorable >= float(trade.get("mfe") or 0):
            trade["mfe"] = round(favorable, 6)
            trade["max_favorable_price"] = round(price, 6)
        if adverse >= float(trade.get("mae") or 0):
            trade["mae"] = round(adverse, 6)
            trade["max_adverse_price"] = round(price, 6)
    else:
        favorable = max(0.0, price - entry)
        adverse = max(0.0, entry - price)
        if favorable >= float(trade.get("mfe") or 0):
            trade["mfe"] = round(favorable, 6)
            trade["max_favorable_price"] = round(price, 6)
        if adverse >= float(trade.get("mae") or 0):
            trade["mae"] = round(adverse, 6)
            trade["max_adverse_price"] = round(price, 6)

    rpu = _risk_per_unit(trade)
    if rpu > 0:
        trade["mfe_r"] = round(float(trade.get("mfe") or 0) / rpu, 3)
        trade["mae_r"] = round(float(trade.get("mae") or 0) / rpu, 3)
    return trade


def finalize_post_trade(trade: dict) -> dict:
    """Attach final R metrics and plain diagnostic tags to a closed trade."""
    initialize_excursion(trade)
    exit_price = trade.get("exit_price") or trade.get("current_price")
    if exit_price:
        update_excursion(trade, exit_price)

    risk_amount = _risk_amount(trade)
    pnl = float(trade.get("pnl") or 0)
    realized_r = pnl / risk_amount if risk_amount > 0 else None
    mfe_r = float(trade.get("mfe_r") or 0)
    mae_r = float(trade.get("mae_r") or 0)
    close_reason = trade.get("close_reason")

    exit_efficiency = None
    if mfe_r > 0 and realized_r is not None:
        exit_efficiency = max(-9.99, min(9.99, realized_r / mfe_r))

    diagnoses = []
    if close_reason in STOP_LIKE_REASONS and mfe_r >= 0.5:
        diagnoses.append("moved_in_favor_then_stopped")
    if close_reason in {"stop_loss", "protective_stop"} and mfe_r < 0.35 and mae_r >= 0.85:
        diagnoses.append("entry_went_adverse_fast")
    if close_reason in {"time_stop", "flash_time_stop"} and mfe_r < 0.5:
        diagnoses.append("no_progress")
    if mfe_r >= 1.0 and (realized_r is None or realized_r < 0.35):
        diagnoses.append("gave_back_1r_plus")

    atr = trade.get("atr")
    rpu = _risk_per_unit(trade)
    try:
        atr = float(atr or 0)
    except (TypeError, ValueError):
        atr = 0.0
    if close_reason == "stop_loss" and atr > 0 and rpu > 0 and rpu < 0.85 * atr:
        diagnoses.append("stop_inside_noise")

    tp2 = trade.get("tp2") or trade.get("tp")
    entry = trade.get("entry_price")
    try:
        target_r = abs(float(tp2) - float(entry)) / rpu if tp2 and entry and rpu > 0 else None
    except (TypeError, ValueError):
        target_r = None
    if close_reason != "take_profit" and target_r and mfe_r >= 0.8 * target_r:
        diagnoses.append("tp_nearly_reached")

    trade["realized_r"] = _round(realized_r, 3)
    trade["exit_efficiency"] = _round(exit_efficiency, 3)
    trade["post_trade"] = {
        "realized_r": trade["realized_r"],
        "mfe_r": _round(mfe_r, 3),
        "mae_r": _round(mae_r, 3),
        "mfe": _round(float(trade.get("mfe") or 0), 6),
        "mae": _round(float(trade.get("mae") or 0), 6),
        "max_favorable_price": trade.get("max_favorable_price"),
        "max_adverse_price": trade.get("max_adverse_price"),
        "exit_efficiency": trade["exit_efficiency"],
        "diagnoses": diagnoses,
    }
    return trade


def summarize_post_trade(closed_trades: list[dict]) -> dict:
    """Aggregate closed trades that already carry MFE/MAE telemetry."""
    rows = [t for t in (closed_trades or []) if t.get("post_trade")]
    if not rows:
        return {"trades": 0, "diagnoses": {}, "avg_mfe_r": 0.0, "avg_mae_r": 0.0}

    diagnoses = {}
    for trade in rows:
        for label in trade.get("post_trade", {}).get("diagnoses", []):
            diagnoses[label] = diagnoses.get(label, 0) + 1

    avg_mfe = sum(float(t.get("mfe_r") or 0) for t in rows) / len(rows)
    avg_mae = sum(float(t.get("mae_r") or 0) for t in rows) / len(rows)
    avg_realized = sum(float(t.get("realized_r") or 0) for t in rows) / len(rows)
    return {
        "trades": len(rows),
        "avg_mfe_r": round(avg_mfe, 3),
        "avg_mae_r": round(avg_mae, 3),
        "avg_realized_r": round(avg_realized, 3),
        "diagnoses": dict(sorted(diagnoses.items(), key=lambda item: item[1], reverse=True)),
    }
