"""
Would-be outcomes of REJECTED Strategy B candidates — comparison without money.

Reads journal entries flagged `shadow_candidate` (a fully-formed setup with a
stop and TP grid that did not become a trade), replays each from later 15m
candles with the live fixed-grid semantics (TP1 1R/40%, TP2 2.72R/60%,
fee-aware BE, profit-lock ladder, 48h expiry) and prints the would-be R —
so rejected and allowed signals can be compared on equal footing.

The replay is candles-only and pessimistic (stop before target inside a
bar); real fills would differ by slippage. Use it for rule comparison,
never as PnL claims.

Usage:
    python scripts/shadow_outcomes.py [--db wolfstreet_live.db] [--days 14]
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils import strategy_b as sb  # noqa: E402
from utils.data_manager import DataManager  # noqa: E402
from utils.store import Store  # noqa: E402

EXPIRY_HOURS = 48.0


def replay_outcome(dm: DataManager, symbol: str, ts: pd.Timestamp,
                   direction: str, entry: float, stop: float) -> dict | None:
    df = dm.fetch_ohlcv_history(symbol, "15m", 30)
    if df is None:
        return None
    future = df[df.index > ts]
    if future.empty:
        return None
    m = 1 if direction in ("LONG", "buy") else -1
    rpu = (entry - stop) * m
    if rpu <= 0:
        return None
    tp1 = entry + m * rpu * 1.0
    tp2 = entry + m * rpu * 2.72
    sl = stop
    tp1_done = False
    realized_r = 0.0
    mfe_r = 0.0

    for t, bar in future.iterrows():
        hi, lo = float(bar["high"]), float(bar["low"])
        if (lo <= sl) if m == 1 else (hi >= sl):
            realized_r += ((sl - entry) * m / rpu) * (0.6 if tp1_done else 1.0)
            return {"outcome": "stop" if not tp1_done else "runner_stop",
                    "r": round(realized_r, 3), "mfe_r": round(mfe_r, 3)}
        if not tp1_done and ((hi >= tp1) if m == 1 else (lo <= tp1)):
            realized_r += 0.4 * 1.0
            tp1_done = True
            offset = sb.breakeven_offset_pct() / 100.0
            sl = entry * (1 + m * offset)
        if tp1_done and ((hi >= tp2) if m == 1 else (lo <= tp2)):
            realized_r += 0.6 * 2.72
            return {"outcome": "tp2", "r": round(realized_r, 3),
                    "mfe_r": round(mfe_r, 3)}
        fav = ((hi - entry) if m == 1 else (entry - lo)) / rpu
        mfe_r = max(mfe_r, fav)
        lock = sb.profit_lock_stop(entry, "LONG" if m == 1 else "SHORT", rpu, mfe_r)
        if lock:
            desired = lock[0]
            if (desired - sl) * m >= sb.PROFIT_LOCK_MIN_STEP_R * rpu:
                sl = desired
        if not tp1_done and (t - ts).total_seconds() / 3600 >= EXPIRY_HOURS:
            realized_r += (float(bar["close"]) - entry) * m / rpu
            return {"outcome": "expired", "r": round(realized_r, 3),
                    "mfe_r": round(mfe_r, 3)}
    return {"outcome": "open", "r": None, "mfe_r": round(mfe_r, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "wolfstreet_live.db"))
    ap.add_argument("--days", type=int, default=14)
    args = ap.parse_args()

    store = Store(args.db)
    dm = DataManager(exchange_id="bybit")
    cutoff = pd.Timestamp.now() - pd.Timedelta(days=args.days)

    rows = []
    for entry in store.load_journal(limit=2000):
        details = entry.get("details") or {}
        if isinstance(details, str):
            try:
                details = json.loads(details)
            except (TypeError, ValueError):
                continue
        if not details.get("shadow_candidate"):
            continue
        ts = pd.Timestamp(entry["ts"])
        if ts < cutoff:
            continue
        price = float(entry.get("price") or 0)
        stop = float(details.get("stop_price") or 0)
        if price <= 0 or stop <= 0:
            continue
        direction = details.get("direction") or ("LONG" if entry.get("action") == "buy" else "SHORT")
        outcome = replay_outcome(dm, entry["symbol"], ts, direction, price, stop)
        rows.append({
            "ts": entry["ts"],
            "symbol": entry["symbol"],
            "direction": direction,
            "rejected_by": entry.get("reason"),
            **(outcome or {"outcome": "no_data", "r": None, "mfe_r": None}),
        })

    if not rows:
        print("No shadow candidates found in the window.")
        return
    print(json.dumps(rows, indent=1, ensure_ascii=False))
    scored = [r for r in rows if r["r"] is not None]
    if scored:
        total = sum(r["r"] for r in scored)
        print(f"\n{len(scored)} resolved shadow candidates, "
              f"would-be total: {total:+.2f}R "
              f"(positive = the filter cost money, negative = it saved money)")


if __name__ == "__main__":
    main()
