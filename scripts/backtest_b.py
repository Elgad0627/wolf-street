"""
Strategy B backtest over Bybit 15m history — same code path as live.

Honesty contract (mirrors utils/backtester.py and the 13.07 B0/B1 study):
- signals come from utils.strategy_b.evaluate_symbol — the SAME function the
  live scanner calls; an alternative rule file can be injected only to A/B
  the rules themselves (baseline vs candidate), never a re-implementation;
- all views use CLOSED candles: 1h/4h are resampled from 15m and a bar only
  sees higher-timeframe candles that had fully closed by its own close;
- a signal on the close of bar N enters at the OPEN of bar N+1 with entry
  slippage and taker fees; stops are checked before targets inside a bar;
  the profit-lock ladder uses the PREVIOUS bar's MFE (a lock can only
  trail one bar late — pessimistic, live trails intrabar);
- costs: taker 0.055%/side, slippage 0.05% entry / 0.10% stop / 0.02% TP,
  funding 0.01%/8h; risk is fixed $100 per trade (no compounding) so the
  numbers measure the rules, not sizing;
- a full stop-loss pauses the symbol for 24h (live SYMBOL_STOP_LOSS_COOLDOWN);
- order flow / AI gates are NOT simulated (no book history exists) — this
  compares the candle-side rules only, identically for both variants.

Usage:
    python scripts/backtest_b.py --days 90 --folds 3 --label candidate
    STRATEGY_B_PATH=path/to/old.py python scripts/backtest_b.py --label baseline
"""
import argparse
import importlib.util
import json
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TAKER_FEE = 0.00055
SLIP_ENTRY = 0.0005
SLIP_STOP = 0.0010
SLIP_TP = 0.0002
FUNDING_8H = 0.0001
RISK_USD = 100.0
EXPIRY_HOURS = 48.0
STOP_COOLDOWN_HOURS = 24.0
WARMUP_DAYS = 45          # full 250-bar 4h window before the first tested bar
BARS_WINDOW = 250

UNIVERSE = [s.strip() for s in os.getenv("BT_UNIVERSE", "").split(",") if s.strip()] or [
    "LINK/USDT", "OP/USDT", "ATOM/USDT", "AVAX/USDT", "FIL/USDT",
    "UNI/USDT", "LTC/USDT", "XRP/USDT", "NEAR/USDT", "AAVE/USDT",
    "ADA/USDT", "APT/USDT", "XLM/USDT", "INJ/USDT", "ARB/USDT",
    "ONDO/USDT", "KAS/USDT", "SOL/USDT", "DOT/USDT", "APE/USDT",
    "SUI/USDT", "BNB/USDT", "ETC/USDT", "ALGO/USDT", "ICP/USDT",
]

CACHE_DIR = Path(os.getenv(
    "BT_CACHE_DIR",
    str(ROOT / ".bt_cache"),
))


def load_strategy_module():
    path = os.getenv("STRATEGY_B_PATH")
    if not path:
        from utils import strategy_b
        return strategy_b
    spec = importlib.util.spec_from_file_location("strategy_b_bt", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fetch_symbol(symbol: str, days: int) -> pd.DataFrame | None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"{symbol.replace('/', '_')}_{days}d_15m.pkl"
    if cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    from utils.data_manager import DataManager
    dm = DataManager(exchange_id=os.getenv("BT_EXCHANGE", "bybit"))
    df = dm.fetch_ohlcv_history(symbol, "15m", days)
    if df is not None:
        with open(cache, "wb") as fh:
            pickle.dump(df, fh)
    return df


def resample_htf(df15: pd.DataFrame, minutes: int) -> pd.DataFrame:
    return df15.resample(f"{minutes}min").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum",
    }).dropna()


def closed_idx_map(df15: pd.DataFrame, htf: pd.DataFrame, minutes: int) -> np.ndarray:
    """Index of the last HTF candle fully closed at each 15m bar's close."""
    close_15 = (df15.index + pd.Timedelta(minutes=15)).values
    close_htf = (htf.index + pd.Timedelta(minutes=minutes)).values
    return np.searchsorted(close_htf, close_15, side="right") - 1


def simulate_symbol(args) -> list[dict]:
    symbol, days, module_path, start_ts, end_ts = args
    if module_path:
        os.environ["STRATEGY_B_PATH"] = module_path
    sb = load_strategy_module()

    df15 = fetch_symbol(symbol, days)
    btc15 = fetch_symbol("BTC/USDT", days)
    if df15 is None or len(df15) < 500:
        return []

    h1 = resample_htf(df15, 60)
    h4 = resample_htf(df15, 240)
    idx1 = closed_idx_map(df15, h1, 60)
    idx4 = closed_idx_map(df15, h4, 240)
    idx_btc = (
        closed_idx_map(df15, btc15, 15) if btc15 is not None else None
    )

    opens = df15["open"].to_numpy()
    highs = df15["high"].to_numpy()
    lows = df15["low"].to_numpy()
    closes = df15["close"].to_numpy()
    times = df15.index

    trades = []
    pos = None
    cooldown_until = None

    for i in range(1, len(df15)):
        t = times[i]
        if start_ts is not None and t < start_ts:
            continue
        if end_ts is not None and t >= end_ts:
            break

        # ── manage an open position on this bar ──
        if pos is not None:
            hi, lo = highs[i], lows[i]
            m = 1 if pos["dir"] == "LONG" else -1
            closed = None

            def stop_hit(level):
                return lo <= level if m == 1 else hi >= level

            def tp_hit(level):
                return hi >= level if m == 1 else lo <= level

            # 1) stop first (pessimistic), with the PREVIOUS bar's lock level
            if stop_hit(pos["sl"]):
                fill = pos["sl"] * (1 - m * SLIP_STOP)
                closed = ("stop_loss" if not pos["locked"] else "protective_stop", fill)
            else:
                # 2) TP grid
                if not pos["tp1_done"] and tp_hit(pos["tp1"]):
                    fill = pos["tp1"] * (1 - m * SLIP_TP)
                    frac = 0.40
                    gross = m * (fill - pos["entry"]) * pos["size"] * frac
                    fee = TAKER_FEE * fill * pos["size"] * frac
                    pos["realized"] += gross - fee
                    pos["size_left"] -= pos["size"] * frac
                    pos["tp1_done"] = True
                    # fee-aware BE + ladder lock for the runner
                    offset = sb.breakeven_offset_pct() / 100.0
                    fee_stop = pos["entry"] * (1 + m * offset)
                    lock = sb.profit_lock_stop(
                        pos["entry"], pos["dir"], pos["rpu"],
                        max(pos["mfe_r"], 1.0),
                    )
                    lock_stop = lock[0] if lock else fee_stop
                    pos["sl"] = max(fee_stop, lock_stop) if m == 1 else min(fee_stop, lock_stop)
                    pos["locked"] = True
                if pos["tp1_done"] and tp_hit(pos["tp2"]):
                    fill = pos["tp2"] * (1 - m * SLIP_TP)
                    closed = ("take_profit", fill)

            # 3) expiry before TP1
            if closed is None and not pos["tp1_done"]:
                held_h = (t - pos["opened"]).total_seconds() / 3600
                if held_h >= EXPIRY_HOURS:
                    closed = ("expired", closes[i])

            if closed is not None:
                reason, fill = closed
                gross = m * (fill - pos["entry"]) * pos["size_left"]
                fee = TAKER_FEE * fill * pos["size_left"]
                held_h = (t - pos["opened"]).total_seconds() / 3600
                funding = pos["entry"] * pos["size"] * FUNDING_8H * int(held_h // 8)
                net = pos["realized"] + gross - fee - pos["entry_fee"] - m * funding
                trades.append({
                    "symbol": symbol,
                    "dir": pos["dir"],
                    "entry": round(pos["entry"], 6),
                    "exit": round(fill, 6),
                    "reason": reason,
                    "net": round(net, 4),
                    "r": round(net / RISK_USD, 4),
                    "opened": str(pos["opened"]),
                    "closed": str(t),
                })
                if reason == "stop_loss":
                    cooldown_until = t + pd.Timedelta(hours=STOP_COOLDOWN_HOURS)
                pos = None
            else:
                # 4) update MFE from this bar; the raised lock protects from
                # the NEXT bar (one bar late — pessimistic vs live intrabar)
                fav = (hi - pos["entry"]) if m == 1 else (pos["entry"] - lo)
                pos["mfe_r"] = max(pos["mfe_r"], fav / pos["rpu"])
                lock = sb.profit_lock_stop(
                    pos["entry"], pos["dir"], pos["rpu"], pos["mfe_r"],
                )
                if lock:
                    desired, _ = lock
                    improve = (desired - pos["sl"]) * m
                    if improve >= sb.PROFIT_LOCK_MIN_STEP_R * pos["rpu"]:
                        pos["sl"] = desired
                        pos["locked"] = True
            continue

        # ── no position: look for a signal on the close of bar i-1 ──
        if cooldown_until is not None and t < cooldown_until:
            continue
        j = i - 1
        j1, j4 = idx1[j], idx4[j]
        if j1 < 30 or j4 < 30:
            continue
        d15 = df15.iloc[max(0, j + 1 - BARS_WINDOW): j + 1]
        d1 = h1.iloc[max(0, j1 + 1 - BARS_WINDOW): j1 + 1]
        d4 = h4.iloc[max(0, j4 + 1 - BARS_WINDOW): j4 + 1]
        price = closes[j]

        benchmark = None
        if idx_btc is not None and idx_btc[j] >= 2:
            k = idx_btc[j]
            b = btc15.iloc[k - 1: k + 1]
            start_o = float(b["open"].iloc[0])
            if start_o > 0:
                benchmark = round(
                    (float(b["close"].iloc[-1]) - start_o) / start_o * 100, 4
                )

        decision, _reason = sb.evaluate_symbol(
            symbol=symbol, df_1h=d1, df_4h=d4, price=price,
            df_15m=d15, benchmark_return_pct=benchmark,
        )
        if decision is None:
            continue

        m = 1 if decision["direction"] == "LONG" else -1
        entry = opens[i] * (1 + m * SLIP_ENTRY)
        sl = float(decision["stop_price"])
        rpu = (entry - sl) * m
        if rpu <= 0:
            continue
        size = RISK_USD / rpu
        pos = {
            "dir": decision["direction"],
            "entry": entry,
            "sl": sl,
            "tp1": entry + m * rpu * 1.0,
            "tp2": entry + m * rpu * 2.72,
            "rpu": rpu,
            "size": size,
            "size_left": size,
            "entry_fee": TAKER_FEE * entry * size,
            "realized": 0.0,
            "mfe_r": 0.0,
            "tp1_done": False,
            "locked": False,
            "opened": t,
        }
    return trades


def report(trades: list[dict], label: str) -> dict:
    nets = [t["net"] for t in trades]
    wins = [n for n in nets if n > 0]
    losses = [n for n in nets if n <= 0]
    gross_win, gross_loss = sum(wins), abs(sum(losses))
    pf = round(gross_win / gross_loss, 3) if gross_loss else (999.0 if gross_win else 0.0)
    return {
        "label": label,
        "trades": len(trades),
        "wins": len(wins),
        "win_rate": round(len(wins) / len(trades) * 100, 1) if trades else 0.0,
        "profit_factor": pf,
        "net_pnl": round(sum(nets), 2),
        "expectancy_r": round(float(np.mean([t["r"] for t in trades])), 4) if trades else 0.0,
        "reasons": {
            r: sum(1 for t in trades if t["reason"] == r)
            for r in sorted({t["reason"] for t in trades})
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=90)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--label", default="candidate")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    fetch_days = args.days + WARMUP_DAYS
    module_path = os.getenv("STRATEGY_B_PATH")

    # prefetch serially (populates the shared cache without racing)
    for sym in UNIVERSE + ["BTC/USDT"]:
        df = fetch_symbol(sym, fetch_days)
        print(f"  data {sym}: {0 if df is None else len(df)} bars", flush=True)

    any_df = fetch_symbol("BTC/USDT", fetch_days)
    end = any_df.index[-1]
    start = end - pd.Timedelta(days=args.days)

    t0 = time.time()
    tasks = [(sym, fetch_days, module_path, start, None) for sym in UNIVERSE]
    if args.jobs > 1:
        with Pool(args.jobs) as pool:
            per_symbol = pool.map(simulate_symbol, tasks)
    else:
        per_symbol = [simulate_symbol(t) for t in tasks]
    trades = [t for rows in per_symbol for t in rows]
    trades.sort(key=lambda t: t["opened"])
    print(f"simulated in {time.time() - t0:.0f}s", flush=True)

    result = {
        "label": args.label,
        "days": args.days,
        "start": str(start),
        "end": str(end),
        "universe": UNIVERSE,
        "total": report(trades, args.label),
        "folds": [],
        "trades_per_day": round(len(trades) / max(args.days, 1), 2),
    }
    fold_len = pd.Timedelta(days=args.days / args.folds)
    for k in range(args.folds):
        lo = start + k * fold_len
        hi = start + (k + 1) * fold_len
        fold_trades = [
            t for t in trades if lo <= pd.Timestamp(t["opened"]) < hi
        ]
        result["folds"].append({
            "fold": k + 1, "from": str(lo), "to": str(hi),
            **report(fold_trades, f"fold{k + 1}"),
        })

    out = args.out or str(ROOT / f"bt_{args.label}.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({**result, "all_trades": trades}, fh, indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in result.items() if k != "universe"},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
