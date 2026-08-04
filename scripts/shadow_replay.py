"""Resolve every Strategy B candidate — accepted AND rejected — identically.

The portfolio backtest answers "what would the desk have earned".  It cannot
answer "is this filter removing the right trades", because the desk only ever
takes ~170 of ~700 candidates and never sees the rest.  This script gives
every candidate the entry/stop/TP it WOULD have traded and runs it through
utils.b_exit_sim.simulate_exit — the same engine, the same costs, the same
pessimistic intrabar order — so accepted and rejected are comparable by
construction rather than by assertion.

Rejected candidates come from the evaluate_symbol context out-param, so an
INJ-type trigger rejection is a full shadow row (hypothetical entry, stop, TP
grid, realised R) instead of a bare reason string.

    python scripts/shadow_replay.py --days 180 --label candidate_v6
    python scripts/shadow_replay.py --days 180 --label candidate_v6 --analyse
"""
from __future__ import annotations

import argparse
import json
import sys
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


def build_rows(days: int, jobs: int) -> list[dict]:
    sb = load_strategy_module()
    fingerprint = rules_fingerprint(sb)
    fetch_days = days + WARMUP_DAYS
    btc = fetch_symbol(BENCHMARK_SYMBOL, fetch_days)
    end = btc.index[-1]
    start = end - pd.Timedelta(days=days)

    from multiprocessing import Pool
    import os
    tasks = [(sym, fetch_days, os.getenv("STRATEGY_B_PATH"), fingerprint, start)
             for sym in UNIVERSE]
    if jobs > 1:
        with Pool(jobs) as pool:
            results = pool.map(precompute_symbol, tasks)
    else:
        results = [precompute_symbol(t) for t in tasks]

    rows: list[dict] = []
    for symbol, payload in results:
        df = fetch_symbol(symbol, fetch_days)
        if df is None:
            continue
        highs, lows = df["high"].to_numpy(), df["low"].to_numpy()
        closes, opens = df["close"].to_numpy(), df["open"].to_numpy()
        times = df.index
        n = len(df)
        for kind in ("accepted", "rejected"):
            for sig in payload[kind]:
                entry_idx = sig["bar"] + 1        # fill on the NEXT bar's open
                if entry_idx >= n:
                    continue
                res = simulate_exit(
                    sb, sig["direction"], float(opens[entry_idx]), sig["level"],
                    sig["atr_1h"], highs, lows, closes, opens, times, entry_idx,
                    costs=DEFAULT_COSTS,
                )
                if res is None:
                    continue
                trigger = (sig.get("features") or {}).get("trigger_15m") or {}
                obstacle = (sig.get("features") or {}).get("obstacle_map") or {}
                opposing = (sig.get("features") or {}).get("opposing_level") or {}
                rows.append({
                    "symbol": symbol,
                    "kind": kind,
                    "reason": sig.get("reason") or "accepted",
                    "stage": sig.get("stage", "accepted"),
                    "signal_ts": sig["ts"].isoformat(),
                    "direction": sig["direction"],
                    "level": sig["level"],
                    "level_type": sig["level_type"],
                    "level_quality": sig.get("level_quality", 0.0),
                    "trigger_score": sig.get("trigger_score", 0.0),
                    "trigger_reason": (sig.get("trigger_reason")
                                       or trigger.get("reason")),
                    "btc_regime": sig.get("btc_regime"),
                    "range_pos": sig.get("range_pos"),
                    "dist_pct": sig.get("dist_pct"),
                    "trend_4h": sig.get("trend_4h"),
                    "atr_1h": sig["atr_1h"],
                    "volume_ratio": trigger.get("volume_ratio"),
                    "impulse_atr": trigger.get("impulse_atr"),
                    "close_location": trigger.get("close_location"),
                    "close_distance_atr": trigger.get("close_distance_atr"),
                    "prior_volume_ratio": trigger.get("prior_volume_ratio"),
                    "prior_body_ratio": trigger.get("prior_body_ratio"),
                    "prior_body_atr": trigger.get("prior_body_atr"),
                    "benchmark_participation": trigger.get("benchmark_participation"),
                    "obstacle_free_r": obstacle.get("free_space_r"),
                    "obstacle_rejections": obstacle.get("rejections"),
                    "opposing_rejections": opposing.get("rejections"),
                    "entry": res["entry"],
                    "stop": res["stop_initial"],
                    "tp1": res["tp1"],
                    "tp2": res["tp2"],
                    "stop_pct": res["stop_pct"],
                    "exit_reason": res["reason"],
                    "r": res["r"],
                    "mfe_r": res["mfe_r"],
                    "mae_r": res["mae_r"],
                    "held_h": res["held_h"],
                    "open_at_end": res["open_at_end"],
                })
    rows.sort(key=lambda r: r["signal_ts"])
    return rows


def _summary(rows: list[dict], label: str) -> dict:
    if not rows:
        return {"label": label, "n": 0}
    rs = np.array([r["r"] for r in rows])
    wins = rs[rs > 0]
    losses = rs[rs <= 0]
    gl = abs(losses.sum())
    return {
        "label": label,
        "n": len(rows),
        "expectancy_r": round(float(rs.mean()), 4),
        "total_r": round(float(rs.sum()), 2),
        "win_rate": round(float((rs > 0).mean() * 100), 1),
        "profit_factor": round(float(wins.sum() / gl), 3) if gl else 999.0,
        "median_mfe_r": round(float(np.median([r["mfe_r"] for r in rows])), 3),
    }


def analyse(rows: list[dict]) -> dict:
    """Accepted vs rejected, and the marginal value of each reject reason."""
    accepted = [r for r in rows if r["kind"] == "accepted"]
    rejected = [r for r in rows if r["kind"] == "rejected"]
    out = {
        "accepted": _summary(accepted, "accepted"),
        "rejected": _summary(rejected, "rejected"),
        "by_reason": {},
        "bootstrap": {},
    }
    reasons: dict[str, list[dict]] = {}
    for r in rejected:
        reasons.setdefault(r["reason"], []).append(r)
    for reason, group in sorted(reasons.items(), key=lambda kv: -len(kv[1])):
        if len(group) < 15:
            continue
        out["by_reason"][reason] = _summary(group, reason)
    out["bootstrap"]["accepted"] = bootstrap_positive(
        [r["r"] for r in accepted])
    out["bootstrap"]["rejected"] = bootstrap_positive(
        [r["r"] for r in rejected])
    return out


def bootstrap_positive(values: list[float], iters: int = 20_000,
                       seed: int = 7) -> dict:
    """P(mean R > 0) by resampling — the honest way to say how much of an
    apparent edge is just the sample."""
    if not values:
        return {"n": 0}
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    means = arr[rng.integers(0, len(arr), size=(iters, len(arr)))].mean(axis=1)
    return {
        "n": len(arr),
        "mean_r": round(float(arr.mean()), 4),
        "p_positive": round(float((means > 0).mean()), 4),
        "ci95_low": round(float(np.percentile(means, 2.5)), 4),
        "ci95_high": round(float(np.percentile(means, 97.5)), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=180)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--label", default="candidate_v6")
    ap.add_argument("--out", default=None)
    ap.add_argument("--analyse", action="store_true")
    args = ap.parse_args()

    rows = build_rows(args.days, args.jobs)
    out = args.out or str(ROOT / ".bt_cache" / f"shadow_{args.label}.json")
    payload = {"label": args.label, "days": args.days, "rows": rows,
               "analysis": analyse(rows)}
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, ensure_ascii=False, default=str)
    print(json.dumps(payload["analysis"], indent=1, ensure_ascii=False))
    print(f"\n{len(rows)} shadow rows -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
