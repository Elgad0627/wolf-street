"""Feature analysis over the shadow rows: does anything separate winners?

Deliberately blunt.  Every question is asked the same way for accepted and
rejected rows, quantiles are taken over the WHOLE sample (so a cut is never
tuned to one cohort), and the first fold-split is reported next to the full
sample so a number that only exists in one period is visible as such.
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


def load(path: str) -> pd.DataFrame:
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    df = pd.DataFrame(payload["rows"])
    df["signal_ts"] = pd.to_datetime(df["signal_ts"])
    return df


def cohort(df: pd.DataFrame, name: str) -> dict:
    r = df["r"].to_numpy(dtype=float)
    if len(r) == 0:
        return {"cohort": name, "n": 0}
    wins, losses = r[r > 0], r[r <= 0]
    gl = abs(losses.sum())
    return {
        "cohort": name,
        "n": len(r),
        "mean_r": round(float(r.mean()), 4),
        "wr": round(float((r > 0).mean() * 100), 1),
        "pf": round(float(wins.sum() / gl), 3) if gl else 999.0,
        "sum_r": round(float(r.sum()), 1),
    }


def quantile_table(df: pd.DataFrame, col: str, bins: int = 5) -> list[dict]:
    sub = df[df[col].notna()].copy()
    if len(sub) < bins * 20:
        return []
    try:
        sub["_q"] = pd.qcut(sub[col].astype(float), bins, duplicates="drop")
    except ValueError:
        return []
    rows = []
    for q, grp in sub.groupby("_q", observed=True):
        rows.append({"bucket": str(q), **cohort(grp, col)})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(ROOT / ".bt_cache" / "shadow_candidate_v6.json"))
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    df = load(args.file)
    df = df[~df["open_at_end"]]
    print(f"rows: {len(df)}  window {df.signal_ts.min()} .. {df.signal_ts.max()}\n")

    print("== cohorts ==")
    for name, sub in (("ALL", df),
                      ("accepted", df[df.kind == "accepted"]),
                      ("rejected", df[df.kind == "rejected"])):
        print("  ", cohort(sub, name))

    print("\n== exit reason mix (all rows) ==")
    for reason, grp in df.groupby("exit_reason"):
        print("  ", cohort(grp, reason))

    print("\n== MFE reach rates (all rows) ==")
    mfe = df["mfe_r"].to_numpy(dtype=float)
    mae = df["mae_r"].to_numpy(dtype=float)
    for lvl in (0.5, 0.6, 1.0, 1.5, 2.0, 2.72):
        print(f"   MFE >= {lvl:4.2f}R : {float((mfe >= lvl).mean()):.3f}")
    print(f"   MAE >= 1.0R (stop touched) : {float((mae >= 1.0).mean()):.3f}")
    print(f"   reached 1R with MAE < 1R   : "
          f"{float(((mfe >= 1.0) & (mae < 1.0)).mean()):.3f}")

    print("\n== per-feature quantiles (all rows, whole-sample cuts) ==")
    features = [
        "level_quality", "trigger_score", "volume_ratio", "impulse_atr",
        "close_location", "close_distance_atr", "prior_volume_ratio",
        "prior_body_atr", "stop_pct", "range_pos", "dist_pct",
        "obstacle_free_r", "obstacle_rejections", "opposing_rejections",
        "benchmark_participation", "atr_1h",
    ]
    for col in features:
        if col not in df.columns:
            continue
        table = quantile_table(df, col)
        if not table:
            continue
        spread = max(t["mean_r"] for t in table) - min(t["mean_r"] for t in table)
        print(f"\n  -- {col}  (spread {spread:+.3f}R) --")
        for row in table:
            print(f"     {row['bucket']:>22s} n={row['n']:5d} "
                  f"meanR={row['mean_r']:+.4f} wr={row['wr']:5.1f} pf={row['pf']:.3f}")

    print("\n== by direction / regime / symbol ==")
    for col in ("direction", "btc_regime", "trend_4h"):
        print(f"  -- {col} --")
        for val, grp in df.groupby(col):
            print("    ", val, cohort(grp, str(val)))
    print("  -- worst/best symbols (n>=150) --")
    sym = [(cohort(g, s)) for s, g in df.groupby("symbol") if len(g) >= 150]
    sym.sort(key=lambda c: c["mean_r"])
    for c in sym[:5] + sym[-5:]:
        print("    ", c)

    print("\n== stability across folds (all rows) ==")
    start, end = df.signal_ts.min(), df.signal_ts.max()
    edges = pd.date_range(start, end, periods=args.folds + 1)
    for k in range(args.folds):
        sub = df[(df.signal_ts >= edges[k]) & (df.signal_ts < edges[k + 1])]
        print(f"   fold{k+1} {str(edges[k])[:10]}..{str(edges[k+1])[:10]}",
              cohort(sub, f"fold{k+1}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
