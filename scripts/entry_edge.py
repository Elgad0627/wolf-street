"""Does the ENTRY have an edge at all, before any exit model touches it?

The exit matrix answered one half of the question: ten different TP grids and
profit-lock ladders all land between -0.176R and -0.205R per candidate, a
spread of 0.03R across a 0.18R hole.  Exits are therefore not what is losing
the money.  This script tests the other half directly.

Two measurements, both on the SAME candidate set the portfolio backtest uses
(accepted + shadow-rejected, so the answer is about the signal, not about the
filters stacked on top of it):

  bracket   from the entry bar's open, does price reach +X*R before -1R, where
            R is the strategy's OWN stop distance?  No fees, no slippage, no
            funding, no TP grid, no ladder, no expiry.  A bar that touches
            both is scored as a loss (pessimistic, same convention as
            b_exit_sim).  This is the rawest possible statement of directional
            edge: if P(+1R before -1R) is not meaningfully above the ~50% a
            coin would give, there is nothing for an exit model to harvest.

  cost curve the live TP grid resolved through utils.b_exit_sim at cost
            multipliers 0.0 / 1.0 / 1.5.  k=0 is gross P&L — it separates "no
            edge" from "real edge smaller than the cost of trading it".

Usage:
    python scripts/entry_edge.py --days 180
    python scripts/entry_edge.py --days 180 --max-bars 192
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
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
from utils.b_exit_sim import CostModel, simulate_exit  # noqa: E402

# R multiples the bracket test reports.  1.0R is the one that matters: the
# live grid's first target sits there.
BRACKET_RS = (0.5, 1.0, 1.5, 2.0, 3.0)
COST_MULTIPLIERS = (0.0, 1.0, 1.5)


def bracket(direction: str, entry: float, stop: float, highs, lows,
            entry_idx: int, max_bars: int) -> dict | None:
    """First touch of +X*R versus -1R, stop checked first inside every bar."""
    m = 1 if direction == "LONG" else -1
    rpu = (entry - stop) * m
    if rpu <= 0:
        return None
    n = len(highs)
    end = min(n, entry_idx + max_bars)
    hits = {r: None for r in BRACKET_RS}
    mfe = 0.0
    stopped_at = None
    for i in range(entry_idx, end):
        hi, lo = float(highs[i]), float(lows[i])
        fav = (hi - entry) if m == 1 else (entry - lo)
        mfe = max(mfe, fav / rpu)
        if (lo <= stop) if m == 1 else (hi >= stop):
            stopped_at = i - entry_idx
            break
        for r in BRACKET_RS:
            if hits[r] is None and fav >= r * rpu:
                hits[r] = i - entry_idx
    return {
        "rpu": rpu,
        "stop_pct": rpu / entry * 100,
        "mfe_r": mfe,
        "stopped_bars": stopped_at,
        "hits": hits,
        "resolved": stopped_at is not None or hits[BRACKET_RS[-1]] is not None,
    }


def run_symbol(args) -> list[dict]:
    symbol, days, fingerprint, start, max_bars = args
    sb = load_strategy_module()
    _s, payload = precompute_symbol(
        (symbol, days, os.getenv("STRATEGY_B_PATH"), fingerprint, start)
    )
    df = fetch_symbol(symbol, days)
    if df is None:
        return []
    highs, lows = df["high"].to_numpy(), df["low"].to_numpy()
    closes, opens = df["close"].to_numpy(), df["open"].to_numpy()
    times = df.index
    n = len(df)

    rows: list[dict] = []
    for kind in ("accepted", "rejected"):
        for sig in payload[kind]:
            i = sig["bar"] + 1
            if i >= n:
                continue
            levels = sb.calc_trade_levels(
                float(sig["price"]), sig["direction"], sig["level"], sig["atr_1h"]
            )
            if levels is None:
                continue
            br = bracket(sig["direction"], float(opens[i]), float(levels["stop"]),
                         highs, lows, i, max_bars)
            if br is None:
                continue
            row = {
                "symbol": symbol,
                "ts": sig["ts"],
                "kind": kind,
                "direction": sig["direction"],
                "btc_regime": sig.get("btc_regime"),
                "level_type": sig.get("level_type"),
                "trigger_score": sig.get("trigger_score"),
                "level_quality": sig.get("level_quality"),
                "stop_pct": br["stop_pct"],
                "mfe_r": br["mfe_r"],
                "resolved": br["resolved"],
            }
            for r in BRACKET_RS:
                row[f"hit_{r}"] = br["hits"][r] is not None
            # the same candidate, resolved through the real exit model
            for k in COST_MULTIPLIERS:
                costs = (CostModel(0.0, 0.0, 0.0, 0.0, 0.0, 0.0) if k == 0
                         else CostModel.scaled(k))
                res = simulate_exit(
                    sb, sig["direction"], float(opens[i]), sig["level"],
                    sig["atr_1h"], highs, lows, closes, opens, times, i,
                    costs=costs,
                )
                row[f"r_k{k}"] = None if res is None or res["open_at_end"] else res["r"]
            rows.append(row)
    return rows


def _stats(frame: pd.DataFrame) -> dict:
    out = {"n": int(len(frame))}
    if not len(frame):
        return out
    for r in BRACKET_RS:
        out[f"p_hit_{r}"] = round(float(frame[f"hit_{r}"].mean()) * 100, 1)
    out["mfe_r_median"] = round(float(frame["mfe_r"].median()), 3)
    out["stop_pct_median"] = round(float(frame["stop_pct"].median()), 3)
    for k in COST_MULTIPLIERS:
        col = frame[f"r_k{k}"].dropna()
        if not len(col):
            continue
        wins, losses = col[col > 0], col[col <= 0]
        gl = abs(float(losses.sum()))
        out[f"meanR_k{k}"] = round(float(col.mean()), 4)
        out[f"pf_k{k}"] = round(float(wins.sum() / gl), 3) if gl else None
    return out


def _bucket(df: pd.DataFrame, column: str, buckets: int = 5,
            positive_only: bool = False) -> list[dict]:
    """Split on a feature and report each slice, so a claim like 'the score
    works' has to survive being read as a monotone ranking.

    `positive_only` drops zeros first: a candidate rejected before the trigger
    stage carries trigger_score 0.0, and those zeros are more than half the
    population — quantile edges land on top of each other and every row
    collapses into one meaningless bucket.
    """
    col = pd.to_numeric(df[column], errors="coerce")
    if positive_only:
        col = col.where(col > 0)
    usable = df[col.notna()]
    col = col[col.notna()]
    if len(usable) < buckets * 20:
        return []
    try:
        labels = pd.qcut(col, buckets, duplicates="drop")
    except ValueError:
        return []
    if labels.nunique() < 2:
        return []
    out = []
    for interval, group in usable.groupby(labels, observed=True):
        out.append({"bucket": str(interval), **_stats(group)})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=180)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--max-bars", type=int, default=192)   # 48h ceiling
    args = ap.parse_args()

    sb = load_strategy_module()
    fingerprint = rules_fingerprint(sb)
    fetch_days = args.days + WARMUP_DAYS
    btc = fetch_symbol(BENCHMARK_SYMBOL, fetch_days)
    start = btc.index[-1] - pd.Timedelta(days=args.days)

    tasks = [(s, fetch_days, fingerprint, start, args.max_bars) for s in UNIVERSE]
    with Pool(min(args.jobs, len(tasks))) as pool:
        chunks = pool.map(run_symbol, tasks)
    rows = [r for chunk in chunks for r in chunk]
    if not rows:
        print("no candidates — is the signal cache built?")
        return 1
    df = pd.DataFrame(rows).sort_values("ts").reset_index(drop=True)

    report: dict = {
        "days": args.days,
        "max_bars": args.max_bars,
        "rules_fingerprint": fingerprint,
        "candidates": int(len(df)),
        "unresolved_within_max_bars": int((~df["resolved"]).sum()),
        "all": _stats(df),
        "by_kind": {k: _stats(g) for k, g in df.groupby("kind")},
        "by_direction": {k: _stats(g) for k, g in df.groupby("direction")},
        "by_regime": {str(k): _stats(g) for k, g in df.groupby("btc_regime")},
    }
    # Does the cost drag alone explain the loss?  Cost per trade is roughly
    # constant in PRICE terms, so it shrinks in R terms as the stop widens.
    # If wide-stop candidates were profitable, the fix would be structural
    # (trade a bigger R); if they are not, the signal is simply wrong.
    report["by_stop_decile"] = _bucket(df, "stop_pct")
    # Do the strategy's OWN quality scores rank outcomes at all?
    report["by_trigger_decile"] = _bucket(df, "trigger_score", positive_only=True)
    report["by_quality_decile"] = _bucket(df, "level_quality", positive_only=True)
    accepted = df[df["kind"] == "accepted"]
    report["accepted_by_quality"] = _bucket(accepted, "level_quality", buckets=4,
                                            positive_only=True)

    edges = pd.date_range(df["ts"].min(), df["ts"].max(), periods=6)
    folds = []
    for k in range(5):
        mask = (df["ts"] >= edges[k]) & (df["ts"] < edges[k + 1])
        folds.append({"fold": k + 1, "from": str(edges[k]), **_stats(df[mask])})
    report["folds"] = folds
    per_symbol = {s: _stats(g) for s, g in df.groupby("symbol")}
    report["by_symbol"] = per_symbol

    a = report["all"]
    print(f"candidates: {a['n']}   (unresolved within {args.max_bars} bars: "
          f"{report['unresolved_within_max_bars']})\n")
    print("bracket test — P(+X*R before -1R), pessimistic, zero costs")
    for r in BRACKET_RS:
        print(f"  +{r:>4.1f}R first : {a[f'p_hit_{r}']:5.1f}%")
    print(f"\n  median MFE      : {a['mfe_r_median']}R")
    print(f"  median stop     : {a['stop_pct_median']}% of price")
    print("\nlive grid through b_exit_sim, by cost multiplier")
    for k in COST_MULTIPLIERS:
        print(f"  k={k:<4} meanR {a[f'meanR_k{k}']:+.4f}   PF {a[f'pf_k{k}']}")
    print(f"\n{'cohort':16s} {'n':>6s} {'P(+1R)':>8s} {'grossR':>9s} {'netR':>9s}")
    for name, group in (("LONG", "by_direction"), ("SHORT", "by_direction"),
                        ("accepted", "by_kind"), ("rejected", "by_kind")):
        s = report[group].get(name)
        if s and s["n"]:
            print(f"{name:16s} {s['n']:6d} {s['p_hit_1.0']:7.1f}% "
                  f"{s['meanR_k0.0']:+9.4f} {s['meanR_k1.0']:+9.4f}")
    print(f"\n{'fold':16s} {'n':>6s} {'P(+1R)':>8s} {'grossR':>9s} {'netR':>9s}")
    for f in folds:
        if f["n"]:
            print(f"fold{f['fold']:<12d} {f['n']:6d} {f['p_hit_1.0']:7.1f}% "
                  f"{f['meanR_k0.0']:+9.4f} {f['meanR_k1.0']:+9.4f}")

    for title, key in (("stop width", "by_stop_decile"),
                       ("trigger score", "by_trigger_decile"),
                       ("level quality", "by_quality_decile"),
                       ("quality|accepted", "accepted_by_quality")):
        if not report[key]:
            continue
        print(f"\n{title:16s} {'n':>6s} {'P(+1R)':>8s} {'grossR':>9s} {'netR':>9s}")
        for b in report[key]:
            print(f"{b['bucket']:16s} {b['n']:6d} {b['p_hit_1.0']:7.1f}% "
                  f"{b['meanR_k0.0']:+9.4f} {b['meanR_k1.0']:+9.4f}")

    out = ROOT / ".bt_cache" / "entry_edge.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, default=str)
    print(f"\nwritten: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
