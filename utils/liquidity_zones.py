"""
Liquidity-zone detection -- swing highs/lows and equal-high/low clusters
computed directly from OHLCV, the same "real data only" contract as the
rest of the indicator stack (agents/chart_watcher.py, agents/indicator_analyst.py).
No exchange/TradingView API call: everything here is derived from the same
candles utils/data_manager.py already fetched for the symbol.

An "equal highs/lows" cluster is the classic stop-hunt/liquidity-pool
signature -- several recent swing points sitting within a tight tolerance of
each other, above/below which retail stops tend to cluster. It's real,
observed market structure, not a prediction of what will happen to it.
"""
import pandas as pd

SWING_LOOKBACK = 3            # bars on each side that must be lower/higher for a fractal swing point
EQUAL_TOLERANCE_PCT = 0.0015  # 0.15% -- how close two swing prices must be to count as "equal"
MAX_SWINGS = 12               # only the most recent N swings matter for a live decision


def _swing_points(df: pd.DataFrame, lookback: int = SWING_LOOKBACK) -> tuple[list[dict], list[dict]]:
    """Fractal swing highs/lows: a bar's high/low only counts if it's the
    strict extreme among `lookback` bars on both sides -- deterministic,
    no lookahead beyond bars already closed relative to that offset."""
    highs = df["high"].values
    lows = df["low"].values
    n = len(df)
    swing_highs, swing_lows = [], []
    for i in range(lookback, n - lookback):
        window_high = highs[i - lookback:i + lookback + 1]
        if highs[i] == window_high.max() and (window_high == highs[i]).sum() == 1:
            swing_highs.append({"index": i, "price": float(highs[i])})
        window_low = lows[i - lookback:i + lookback + 1]
        if lows[i] == window_low.min() and (window_low == lows[i]).sum() == 1:
            swing_lows.append({"index": i, "price": float(lows[i])})
    return swing_highs[-MAX_SWINGS:], swing_lows[-MAX_SWINGS:]


def _equal_cluster(points: list[dict], tolerance_pct: float = EQUAL_TOLERANCE_PCT) -> dict | None:
    """The largest group of >=2 swing points within tolerance of each
    other. Ties favor the most recent anchor -- an old liquidity pool is
    more likely already swept than a fresh one."""
    if len(points) < 2:
        return None
    best = None
    for i in range(len(points) - 1, -1, -1):
        anchor = points[i]["price"]
        cluster = [p for p in points if abs(p["price"] - anchor) / anchor <= tolerance_pct]
        if len(cluster) >= 2:
            avg = sum(p["price"] for p in cluster) / len(cluster)
            candidate = {"price": round(avg, 6), "touches": len(cluster)}
            if best is None or candidate["touches"] > best["touches"]:
                best = candidate
    return best


def liquidity_zones(df: pd.DataFrame) -> dict:
    """{swing_highs, swing_lows: [{index, price}, ...] (most recent
    MAX_SWINGS each), equal_high_zone / equal_low_zone: {price, touches} |
    None}. Empty/insufficient data returns an honest all-empty result, not
    a fabricated zone."""
    if df is None or len(df) < SWING_LOOKBACK * 2 + 5:
        return {"swing_highs": [], "swing_lows": [], "equal_high_zone": None, "equal_low_zone": None}

    swing_highs, swing_lows = _swing_points(df)
    return {
        "swing_highs": swing_highs,
        "swing_lows": swing_lows,
        "equal_high_zone": _equal_cluster(swing_highs),
        "equal_low_zone": _equal_cluster(swing_lows),
    }
