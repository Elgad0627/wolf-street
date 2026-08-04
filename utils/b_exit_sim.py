"""One exit simulator for Strategy B, shared by every study.

The shadow analysis is only meaningful if an ACCEPTED trade and a REJECTED
candidate are resolved by identical rules — otherwise "the filter removed bad
trades" can just mean "the filter's trades were scored by a kinder engine".
So the portfolio backtest, the shadow replay and the regression tests all call
this one function.

It reproduces ScannerAgent._manage_fixed_grid / _check_time_stop on 15m bars:

  order inside a bar   stop -> TP1 (partial + fee-aware breakeven) -> the new
                       breakeven stop -> TP2 -> expiry.  Whenever a bar could
                       have hit two levels, the worse one is assumed: intrabar
                       sequence is unknowable and a backtest that guesses in
                       its own favour is worthless.
  entry bar            managed like any other bar — a setup that opens and is
                       stopped inside the same 15m candle is a real loss, and
                       the old per-symbol engine silently skipped it.
  profit lock          raised from the CURRENT bar's MFE but only protective
                       from the NEXT bar (live trails intrabar, so this is
                       strictly pessimistic).
  funding              whole 8h periods held; longs pay, shorts receive.
"""
from __future__ import annotations

from dataclasses import dataclass

# utils/costs.py — kept as plain module constants so a stress test can scale
# them without touching the live cost model.
TAKER_FEE = 0.00055
SLIP_ENTRY = 0.0005
SLIP_STOP = 0.0010
SLIP_TP = 0.0002
SLIP_MARKET = 0.0005
FUNDING_8H = 0.0001
FUNDING_PERIOD_H = 8.0
RISK_USD = 100.0

STOP_LIKE = {"stop_loss", "protective_stop", "liquidation"}


@dataclass
class CostModel:
    taker: float = TAKER_FEE
    slip_entry: float = SLIP_ENTRY
    slip_stop: float = SLIP_STOP
    slip_tp: float = SLIP_TP
    slip_market: float = SLIP_MARKET
    funding_8h: float = FUNDING_8H

    @classmethod
    def scaled(cls, k: float) -> "CostModel":
        return cls(TAKER_FEE * k, SLIP_ENTRY * k, SLIP_STOP * k,
                   SLIP_TP * k, SLIP_MARKET * k, FUNDING_8H)


DEFAULT_COSTS = CostModel()


def simulate_exit(sb, direction: str, signal_price: float, level: float,
                  atr_1h: float, highs, lows, closes, opens, times,
                  entry_idx: int, expiry_hours: float | None = None,
                  costs: CostModel = DEFAULT_COSTS) -> dict | None:
    """Open at bar `entry_idx`'s open and resolve the trade to its close.

    `signal_price` is the unslipped price the grid is built from (live
    recomputes the grid from the fresh ticker, then fills at the slipped
    price — so realised R is measured from a fill that already paid entry
    slippage against a stop placed off the clean price).

    Returns None when the setup produces no valid levels (live cancels it).
    """
    levels = sb.calc_trade_levels(signal_price, direction, level, atr_1h)
    if levels is None:
        return None
    m = 1 if direction == "LONG" else -1
    entry = float(opens[entry_idx]) * (1 + m * costs.slip_entry)
    stop = float(levels["stop"])
    rpu = (entry - stop) * m
    if rpu <= 0:
        return None
    grid = [(float(g["price"]), float(g["fraction"])) for g in levels["tp_grid"]]
    tp1, tp1_frac = grid[0]
    tp2 = grid[1][0]
    size = RISK_USD / rpu

    expiry = sb.EXPIRY_HOURS if expiry_hours is None else expiry_hours
    entry_fee = costs.taker * entry * size
    realized = 0.0
    fees = entry_fee
    funding = 0.0
    funding_periods = 0
    size_left = size
    sl = stop
    tp1_done = False
    be_moved = False
    mfe_r = 0.0
    mae_r = 0.0
    opened_at = times[entry_idx]

    n = len(closes)
    for i in range(entry_idx, n):
        hi, lo, c = float(highs[i]), float(lows[i]), float(closes[i])
        held_h = (times[i] - opened_at).total_seconds() / 3600.0

        periods = int(held_h // FUNDING_PERIOD_H)
        if periods > funding_periods:
            funding += m * entry * size * costs.funding_8h * (periods - funding_periods)
            funding_periods = periods

        def stop_hit(level_: float) -> bool:
            return lo <= level_ if m == 1 else hi >= level_

        def tp_hit(level_: float) -> bool:
            return hi >= level_ if m == 1 else lo <= level_

        closed = None
        if stop_hit(sl):
            closed = ("protective_stop" if be_moved else "stop_loss",
                      sl * (1 - m * costs.slip_stop))
        else:
            if not tp1_done and tp_hit(tp1):
                fill = tp1 * (1 - m * costs.slip_tp)
                qty = size * tp1_frac
                fee = costs.taker * fill * qty
                realized += m * (fill - entry) * qty - fee
                fees += fee
                size_left -= qty
                tp1_done = True
                offset = sb.breakeven_offset_pct() / 100.0
                fee_stop = entry * (1 + m * offset)
                lock = sb.profit_lock_stop(entry, direction, rpu, max(mfe_r, 1.0))
                lock_stop = lock[0] if lock else fee_stop
                sl = max(fee_stop, lock_stop) if m == 1 else min(fee_stop, lock_stop)
                be_moved = True
            if tp1_done and closed is None:
                # the breakeven stop is live from the moment TP1 filled, and
                # an adverse extreme in the same bar takes the runner out
                # even if that bar also printed TP2
                if stop_hit(sl):
                    closed = ("protective_stop", sl * (1 - m * costs.slip_stop))
                elif tp_hit(tp2):
                    closed = ("take_profit", tp2 * (1 - m * costs.slip_tp))

        if closed is None and not tp1_done and expiry > 0 and held_h >= expiry:
            closed = ("expiry_time_stop", c * (1 - m * costs.slip_market))

        fav = (hi - entry) if m == 1 else (entry - lo)
        adv = (entry - lo) if m == 1 else (hi - entry)
        mfe_r = max(mfe_r, fav / rpu)
        mae_r = max(mae_r, adv / rpu)

        if closed is not None:
            reason, fill = closed
            return _result(reason, fill, i, entry, sl, stop, tp1, tp2, rpu, size,
                           size_left, realized, fees, funding, entry_fee, m,
                           mfe_r, mae_r, opened_at, times, costs, tp1_done,
                           open_at_end=False)

        lock = sb.profit_lock_stop(entry, direction, rpu, mfe_r)
        if lock:
            desired, _lock_r = lock
            if (desired - sl) * m >= sb.PROFIT_LOCK_MIN_STEP_R * rpu:
                sl = desired
                be_moved = True

    # ran out of data — force close at the last bar, flagged
    i = n - 1
    fill = float(closes[i]) * (1 - m * costs.slip_market)
    return _result("open_at_end", fill, i, entry, sl, stop, tp1, tp2, rpu, size,
                   size_left, realized, fees, funding, entry_fee, m, mfe_r,
                   mae_r, opened_at, times, costs, tp1_done, open_at_end=True)


def _result(reason, fill, i, entry, sl, stop, tp1, tp2, rpu, size, size_left,
            realized, fees, funding, entry_fee, m, mfe_r, mae_r, opened_at,
            times, costs, tp1_done, open_at_end):
    gross = m * (fill - entry) * size_left
    fee = costs.taker * fill * size_left
    net = realized + gross - fee - entry_fee - funding
    return {
        "reason": reason,
        "close_idx": i,
        "opened": opened_at,
        "closed": times[i],
        "held_h": round((times[i] - opened_at).total_seconds() / 3600.0, 2),
        "entry": entry,
        "exit": fill,
        "stop_initial": stop,
        "stop_final": sl,
        "tp1": tp1,
        "tp2": tp2,
        "rpu": rpu,
        "stop_pct": round(rpu / entry * 100, 4),
        "tp1_done": tp1_done,
        "mfe_r": round(mfe_r, 4),
        "mae_r": round(mae_r, 4),
        "fees": round(fees + fee, 4),
        "funding": round(funding, 4),
        "net": round(net, 4),
        "r": round(net / RISK_USD, 4),
        "open_at_end": open_at_end,
    }
