"""Is the loss coming from the entries or from the exits?

Re-resolves the SAME candidate set under different TP grids and profit-lock
ladders.  The entry rules never change between rows, so any difference is
purely the exit model.  Both the TP grid and the ladder are read from the
environment on every call (utils.strategy_b._tp_grid_config /
_profit_lock_config), so no rule file is edited to run this.

    python scripts/exit_matrix.py --days 180
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.backtest_portfolio import (  # noqa: E402
    BENCHMARK_SYMBOL, UNIVERSE, WARMUP_DAYS, fetch_symbol, load_strategy_module,
    precompute_symbol, rules_fingerprint,
)
from utils.b_exit_sim import DEFAULT_COSTS, simulate_exit  # noqa: E402

# (name, B_TP_R_MULTS, B_TP_FRACTIONS, B_PROFIT_LOCK_STEPS)
# "9.9:9.8" is a ladder that can never trigger — the honest way to switch the
# lock off without special-casing the code path.
VARIANTS = [
    ("live 1.0/2.72 40:60 + ladder", "1.0,2.72", "0.40,0.60", "0.60:0.20,1.50:0.85,2.10:1.60"),
    ("live grid, NO ladder",         "1.0,2.72", "0.40,0.60", "9.90:9.80"),
    ("live grid, late ladder",       "1.0,2.72", "0.40,0.60", "1.50:0.85,2.10:1.60"),
    ("1.0/2.0 40:60 + ladder",       "1.0,2.00", "0.40,0.60", "0.60:0.20,1.50:0.85"),
    ("1.0/2.0 40:60, NO ladder",     "1.0,2.00", "0.40,0.60", "9.90:9.80"),
    ("1.5/3.0 40:60, NO ladder",     "1.5,3.00", "0.40,0.60", "9.90:9.80"),
    ("single target 2.0R",           "2.0,2.01", "0.99,0.01", "9.90:9.80"),
    ("single target 1.5R",           "1.5,1.51", "0.99,0.01", "9.90:9.80"),
    ("single target 1.0R",           "1.0,1.01", "0.99,0.01", "9.90:9.80"),
    ("0.75/1.5 50:50, NO ladder",    "0.75,1.50", "0.50,0.50", "9.90:9.80"),
]


def _cohort(rs: np.ndarray, name: str, folds: list[float]) -> dict:
    wins, losses = rs[rs > 0], rs[rs <= 0]
    gl = abs(losses.sum())
    return {
        "variant": name,
        "n": int(len(rs)),
        "mean_r": round(float(rs.mean()), 4),
        "wr": round(float((rs > 0).mean() * 100), 1),
        "pf": round(float(wins.sum() / gl), 3) if gl else 999.0,
        "sum_r": round(float(rs.sum()), 1),
        "folds": folds,
    }


def run_variant(args) -> dict:
    name, mults, fracs, lock, days, min_stop = args
    os.environ["B_TP_R_MULTS"] = mults
    os.environ["B_TP_FRACTIONS"] = fracs
    os.environ["B_PROFIT_LOCK_STEPS"] = lock
    sb = load_strategy_module()
    fingerprint = rules_fingerprint(sb)
    fetch_days = days + WARMUP_DAYS
    btc = fetch_symbol(BENCHMARK_SYMBOL, fetch_days)
    start = btc.index[-1] - pd.Timedelta(days=days)

    rows: list[tuple[pd.Timestamp, float]] = []
    for symbol in UNIVERSE:
        _s, payload = precompute_symbol(
            (symbol, fetch_days, os.getenv("STRATEGY_B_PATH"), fingerprint, start)
        )
        df = fetch_symbol(symbol, fetch_days)
        if df is None:
            continue
        highs, lows = df["high"].to_numpy(), df["low"].to_numpy()
        closes, opens = df["close"].to_numpy(), df["open"].to_numpy()
        times = df.index
        n = len(df)
        for kind in ("accepted", "rejected"):
            for sig in payload[kind]:
                i = sig["bar"] + 1
                if i >= n:
                    continue
                res = simulate_exit(
                    sb, sig["direction"], float(opens[i]), sig["level"],
                    sig["atr_1h"], highs, lows, closes, opens, times, i,
                    costs=DEFAULT_COSTS,
                )
                if res is None or res["open_at_end"]:
                    continue
                if min_stop and res["stop_pct"] < min_stop:
                    continue
                rows.append((sig["ts"], res["r"]))

    rows.sort()
    ts = pd.DatetimeIndex([t for t, _ in rows])
    rs = np.array([r for _, r in rows], dtype=float)
    edges = pd.date_range(ts.min(), ts.max(), periods=6)
    folds = []
    for k in range(5):
        m = (ts >= edges[k]) & (ts < edges[k + 1])
        folds.append(round(float(rs[m].mean()), 3) if m.sum() else None)
    return _cohort(rs, name, folds)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=180)
    ap.add_argument("--jobs", type=int, default=5)
    ap.add_argument("--min-stop-pct", type=float, default=0.0)
    args = ap.parse_args()

    tasks = [(n, m, f, l, args.days, args.min_stop_pct) for n, m, f, l in VARIANTS]
    with Pool(min(args.jobs, len(tasks))) as pool:
        results = pool.map(run_variant, tasks)
    results.sort(key=lambda r: -r["mean_r"])
    print(f"exit matrix over all candidates, min_stop_pct={args.min_stop_pct}\n")
    print(f"{'variant':32s} {'n':>6s} {'meanR':>8s} {'wr':>6s} {'pf':>7s}  folds")
    for r in results:
        print(f"{r['variant']:32s} {r['n']:6d} {r['mean_r']:+8.4f} "
              f"{r['wr']:6.1f} {r['pf']:7.3f}  {r['folds']}")
    out = ROOT / ".bt_cache" / f"exit_matrix_stop{args.min_stop_pct}.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
