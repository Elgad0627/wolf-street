"""
Strategy B — 1H support/resistance bounce, confirmed and aligned on 4H.

Ported 1:1 from the user's `brain` project (see strategy_B_exact.md in the
repo root): 2+ months of live profit at ~70% WR. Pure functions over pandas
DataFrames so live scanning and the backtester share ONE implementation —
there is no separate backtest copy of the rules.

Honest port note: the original reads Bybit markPrice and raw Bybit klines
(which may include the still-forming candle). Here signals are computed on
CLOSED candles from DataManager (binanceusdm) and the last ticker price;
execution happens on Bybit at market. This is a deliberate, documented
difference, not an accident.

The current TP grid is R-based: TP1 at 1R closes 40%, and TP2 at 2.72R
closes the remaining 60%. A profit-lock ladder tightens the stop as MFE
grows, preventing strong favorable moves from giving back most of their
open profit.
"""
import os

import pandas as pd

# ── Parameters (env-overridable, defaults = the proven originals) ──
LEVEL_PROXIMITY_PCT = float(os.getenv("B_LEVEL_PROXIMITY_PCT", "0.7"))
SWING_LOOKBACK      = int(os.getenv("B_SWING_LOOKBACK", "3"))
LEVEL_MERGE_TOL     = float(os.getenv("B_LEVEL_MERGE_TOL", "0.001"))
FRESH_TOUCH_CANDLES = int(os.getenv("B_FRESH_TOUCH_CANDLES", "4"))
FRESH_TOUCH_TOL     = float(os.getenv("B_FRESH_TOUCH_TOL", "0.008"))
REJECTION_WICK_RATIO = float(os.getenv("B_REJECTION_WICK_RATIO", "0.4"))
RANGE_POS_N         = int(os.getenv("B_RANGE_POS_N", "48"))
RANGE_LONG_MAX      = float(os.getenv("B_RANGE_LONG_MAX", "70"))
RANGE_SHORT_MIN     = float(os.getenv("B_RANGE_SHORT_MIN", "30"))
CONFIRM_4H_TOL_PCT  = float(os.getenv("B_CONFIRM_4H_TOL_PCT", "1.0"))
TREND_CANDLES       = int(os.getenv("B_TREND_CANDLES", "7"))
TREND_THRESHOLD_PCT = float(os.getenv("B_TREND_THRESHOLD_PCT", "1.0"))
ATR_PERIOD          = int(os.getenv("B_ATR_PERIOD", "14"))
ATR_STOP_MULT       = float(os.getenv("B_ATR_STOP_MULT", "1.5"))
MIN_STOP_PCT        = float(os.getenv("B_MIN_STOP_PCT", "0.3"))
MAX_STOP_PCT        = float(os.getenv("B_MAX_STOP_PCT", "4.0"))
BE_PLUS_PCT         = float(os.getenv("B_BE_PLUS_PCT", "0.05"))
EXPIRY_HOURS        = float(os.getenv("B_EXPIRY_HOURS", "48"))
TAKER_FEE_PCT       = float(os.getenv("B_TAKER_FEE_PCT", "0.055"))
BE_SLIPPAGE_BUFFER_PCT = float(os.getenv("B_BE_SLIPPAGE_BUFFER_PCT", "0.02"))
MIN_LEVEL_QUALITY   = float(os.getenv("B_MIN_LEVEL_QUALITY", "0.55"))
MARKET_EMA_FAST     = int(os.getenv("B_MARKET_EMA_FAST", "20"))
MARKET_EMA_SLOW     = int(os.getenv("B_MARKET_EMA_SLOW", "50"))
MIN_EXPECTANCY_R    = float(os.getenv("B_MIN_EXPECTANCY_R", "0.05"))
PROFIT_LOCK_MIN_STEP_R = float(os.getenv("B_PROFIT_LOCK_MIN_STEP_R", "0.10"))
TRIGGER_15M_LOOKBACK = int(os.getenv("B_15M_TRIGGER_LOOKBACK", "2"))
TRIGGER_15M_LEVEL_TOL = float(os.getenv("B_15M_LEVEL_TOL", "0.006"))
TRIGGER_15M_MIN_VOLUME_RATIO = float(os.getenv("B_15M_MIN_VOLUME_RATIO", "0.80"))
TRIGGER_15M_MIN_IMPULSE_ATR = float(os.getenv("B_15M_MIN_IMPULSE_ATR", "0.12"))
TRIGGER_15M_MIN_CLOSE_DISTANCE_ATR = float(
    os.getenv("B_15M_MIN_CLOSE_DISTANCE_ATR", "0.05")
)
TRIGGER_15M_MAX_LIVE_RETRACE_ATR = float(
    os.getenv("B_15M_MAX_LIVE_RETRACE_ATR", "0.20")
)
TRIGGER_15M_MAX_LIVE_EXTENSION_ATR = float(
    os.getenv("B_15M_MAX_LIVE_EXTENSION_ATR", "0.35")
)
TRIGGER_15M_MIN_CLOSE_LOCATION = float(
    os.getenv("B_15M_MIN_CLOSE_LOCATION", "0.58")
)
TRIGGER_15M_PRIOR_OPPOSITE_MIN_VOLUME_RATIO = float(
    os.getenv("B_15M_PRIOR_OPPOSITE_MIN_VOLUME_RATIO", "1.75")
)
TRIGGER_15M_PRIOR_OPPOSITE_MIN_BODY_RATIO = float(
    os.getenv("B_15M_PRIOR_OPPOSITE_MIN_BODY_RATIO", "1.25")
)
TRIGGER_15M_PRIOR_OPPOSITE_MIN_BODY_ATR = float(
    os.getenv("B_15M_PRIOR_OPPOSITE_MIN_BODY_ATR", "0.75")
)
TRIGGER_15M_CONTEXT_CANDLES = int(os.getenv("B_15M_CONTEXT_CANDLES", "6"))
TRIGGER_15M_RECLAIM_MIN_RECOVERY_RATIO = float(
    os.getenv("B_15M_RECLAIM_MIN_RECOVERY_RATIO", "0.40")
)
TRIGGER_15M_RECLAIM_MIN_VOLUME_RATIO = float(
    os.getenv("B_15M_RECLAIM_MIN_VOLUME_RATIO", "0.60")
)
OPPOSING_LEVEL_LOOKBACK_1H = int(
    os.getenv("B_OPPOSING_LEVEL_LOOKBACK_1H", "36")
)
OPPOSING_LEVEL_MAX_DISTANCE_PCT = float(
    os.getenv("B_OPPOSING_LEVEL_MAX_DISTANCE_PCT", "0.70")
)
OPPOSING_LEVEL_TOUCH_TOL = float(
    os.getenv("B_OPPOSING_LEVEL_TOUCH_TOL", "0.004")
)
OPPOSING_LEVEL_MIN_REJECTIONS = int(
    os.getenv("B_OPPOSING_LEVEL_MIN_REJECTIONS", "3")
)
OBSTACLE_MIN_REJECTIONS = int(os.getenv("B_OBSTACLE_MIN_REJECTIONS", "2"))
OBSTACLE_SCAN_R = float(os.getenv("B_OBSTACLE_SCAN_R", "3.0"))
OBSTACLE_MIN_FREE_SPACE_R = float(os.getenv("B_MIN_FREE_SPACE_R", "1.0"))
OBSTACLE_MIN_DISTANCE_R = float(os.getenv("B_OBSTACLE_MIN_DISTANCE_R", "0.25"))
# Advisory by default: the 90-day/3-fold study (31.07.2026) showed the hard
# veto at (2 rejections, 1.0R free) leaves 6 trades/90d — PF 1.13 but far
# below the desired frequency — while every looser setting only let net
# losers back in (PF 0.34-0.54). Both documented bad entries are already
# blocked upstream (INJ #43 by the displacement veto, AVAX #42 by the honest
# order-flow quality), so the map ships as journal/AI context + shadow data
# until live shadow outcomes justify enforcement.
OBSTACLE_VETO_ENABLED = os.getenv("B_OBSTACLE_VETO", "0") == "1"
OBSTACLE_BREAK_CONFIRM_CANDLES = int(
    os.getenv("B_OBSTACLE_BREAK_CONFIRM_CANDLES", "3")
)
BENCHMARK_ACTIVE_MOVE_PCT = float(os.getenv("B_BTC_ACTIVE_MOVE_PCT", "0.20"))
BENCHMARK_MIN_PARTICIPATION = float(
    os.getenv("B_BTC_MIN_PARTICIPATION", "0.35")
)

MIN_1H_CANDLES = 20   # original: len(candles) < 20 -> no analysis
MIN_4H_CANDLES = 20   # original confirm_4h: < 20 -> not confirmed
MIN_15M_CANDLES = 24


def _tp_grid_config() -> list[tuple[float, float]]:
    """[(r_mult, fraction)] — env-overridable; fractions must sum to 1.0.

    R-multiples of the ACTUAL stop distance, not fixed percentages (B2a,
    backtest 13.07): the old fixed 1/2.72/4.48% grid squeezed the whole
    payoff inside ~1.1R whenever the structural stop was wide (up to 4%),
    so winners could not pay for losers. The same numbers as R-multiples
    keep the proven grid shape while every trade pays in proportion to
    what it risks."""
    mults = [float(x) for x in os.getenv("B_TP_R_MULTS", "1.0,2.72").split(",")]
    fracs = [float(x) for x in os.getenv("B_TP_FRACTIONS", "0.40,0.60").split(",")]
    if len(mults) != len(fracs) or abs(sum(fracs) - 1.0) > 1e-6:
        raise ValueError(f"B TP grid misconfigured: r_mults={mults} fractions={fracs}")
    return list(zip(mults, fracs))


def _profit_lock_config() -> list[tuple[float, float]]:
    """Return ordered (MFE trigger R, locked-profit R) steps."""
    raw = os.getenv("B_PROFIT_LOCK_STEPS", "0.60:0.20,1.50:0.85,2.10:1.60")
    steps = []
    for item in raw.split(","):
        trigger, lock = (float(value) for value in item.split(":", 1))
        if trigger <= 0 or lock < 0 or lock >= trigger:
            raise ValueError(f"Invalid B profit-lock step: {item}")
        steps.append((trigger, lock))
    if not steps or steps != sorted(steps):
        raise ValueError(f"B profit-lock steps must be ordered: {steps}")
    return steps


def profit_lock_r(mfe_r: float | None) -> float | None:
    """Highest profit in R that should be protected for the observed MFE."""
    if mfe_r is None:
        return None
    lock_r = None
    for trigger_r, candidate_lock_r in _profit_lock_config():
        if float(mfe_r) < trigger_r:
            break
        lock_r = candidate_lock_r
    return lock_r


def profit_lock_stop(entry: float, direction: str, risk_per_unit: float,
                     mfe_r: float | None) -> tuple[float, float] | None:
    """Return (stop price, locked R), or None before the first trigger."""
    lock_r = profit_lock_r(mfe_r)
    if lock_r is None or risk_per_unit <= 0:
        return None
    m = 1 if direction.upper() in ("LONG", "BUY") else -1
    return round(entry + m * risk_per_unit * lock_r, 8), lock_r


# ── Levels ──
def _merge_levels(levels: list[float], tol: float = LEVEL_MERGE_TOL) -> list[float]:
    if not levels:
        return []
    levels = sorted(levels)
    merged = [levels[0]]
    for lvl in levels[1:]:
        if abs(lvl - merged[-1]) / merged[-1] < tol:
            merged[-1] = (merged[-1] + lvl) / 2
        else:
            merged.append(lvl)
    return merged


def find_levels(df: pd.DataFrame, lookback: int = SWING_LOOKBACK) -> dict:
    """Swing highs/lows: a bar whose high (low) is the extreme of the
    ±lookback window around it. Same windowing as the original loop."""
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    n = len(df)
    supports, resistances = [], []
    for i in range(lookback, n - lookback):
        window_h = highs[i - lookback:i + lookback + 1]
        window_l = lows[i - lookback:i + lookback + 1]
        if highs[i] >= window_h.max():
            resistances.append(float(highs[i]))
        if lows[i] <= window_l.min():
            supports.append(float(lows[i]))
    return {
        "supports": _merge_levels(supports),
        "resistances": _merge_levels(resistances),
    }


def nearest_level(price: float, levels: dict,
                  proximity_pct: float = LEVEL_PROXIMITY_PCT) -> dict | None:
    """A support only counts while price is still ABOVE it, a resistance
    while price is below — a level the price has already crossed is broken,
    not a bounce zone (audit fix 13.07: the plain abs() distance let a LONG
    fire from underneath a just-broken support)."""
    best, best_dist, best_type = None, proximity_pct + 1, None
    for lvl in levels.get("supports", []):
        if lvl > price:
            continue
        d = (price - lvl) / price * 100
        if d <= proximity_pct and d < best_dist:
            best, best_dist, best_type = lvl, d, "support"
    for lvl in levels.get("resistances", []):
        if lvl < price:
            continue
        d = (lvl - price) / price * 100
        if d <= proximity_pct and d < best_dist:
            best, best_dist, best_type = lvl, d, "resistance"
    if best is None:
        return None
    return {"level": best, "dist_pct": round(best_dist, 3), "type": best_type}


def is_fresh_touch(df: pd.DataFrame, level: float, level_type: str,
                   fresh: int = FRESH_TOUCH_CANDLES,
                   tol: float = FRESH_TOUCH_TOL) -> bool:
    recent = df.tail(fresh)
    if level_type == "support":
        return bool(((recent["low"] - level).abs() / level <= tol).any())
    return bool(((recent["high"] - level).abs() / level <= tol).any())


def has_rejection_candle(df: pd.DataFrame, level: float, level_type: str,
                         fresh: int = FRESH_TOUCH_CANDLES,
                         wick_ratio: float = REJECTION_WICK_RATIO,
                         tol: float = FRESH_TOUCH_TOL) -> bool:
    """The SAME closed candle must (a) touch the level, (b) show the
    rejection wick, and (c) close back on the safe side of the level.
    Before (audit fix 13.07) any big wick within the last `fresh` candles
    counted, even one that never came near the chosen level."""
    for _, c in df.tail(fresh).iterrows():
        total = c["high"] - c["low"]
        if total == 0:
            continue
        if level_type == "support":
            touched = abs(c["low"] - level) / level <= tol
            lower_wick = min(c["open"], c["close"]) - c["low"]
            if touched and lower_wick / total >= wick_ratio and c["close"] > level:
                return True
        else:
            touched = abs(c["high"] - level) / level <= tol
            upper_wick = c["high"] - max(c["open"], c["close"])
            if touched and upper_wick / total >= wick_ratio and c["close"] < level:
                return True
    return False


def range_pos(price: float, df: pd.DataFrame, n: int = RANGE_POS_N) -> float:
    recent = df.tail(n)
    hi = float(recent["high"].max())
    lo = float(recent["low"].min())
    if hi == lo:
        return 50.0
    return round((price - lo) / (hi - lo) * 100, 1)


# ── 4H layers ──
def confirm_4h(df_4h: pd.DataFrame, level: float, level_type: str,
               tol_pct: float = CONFIRM_4H_TOL_PCT) -> bool:
    """A 1H support is only confirmed by a 4H SUPPORT (and resistance by a
    4H resistance). Mixing both lists let a LONG fire from a zone that is
    actually a 4H resistance — audit fix 13.07."""
    if df_4h is None or len(df_4h) < MIN_4H_CANDLES:
        return False
    lvls = find_levels(df_4h.tail(100))
    same_type = lvls["supports"] if level_type == "support" else lvls["resistances"]
    return any(abs(level - l) / level * 100 <= tol_pct for l in same_type)


def trend_4h(df_4h: pd.DataFrame, candles: int = TREND_CANDLES,
             threshold_pct: float = TREND_THRESHOLD_PCT) -> str:
    if df_4h is None or len(df_4h) < candles + 1:
        return "FLAT"
    recent = df_4h.tail(candles)
    start = float(recent["close"].iloc[0])
    end = float(recent["close"].iloc[-1])
    change = (end - start) / start * 100
    if change > threshold_pct:
        return "UP"
    if change < -threshold_pct:
        return "DOWN"
    return "FLAT"


def market_regime_4h(df_4h: pd.DataFrame) -> str:
    """Classify the broad market from BTC 4H closed candles.

    The short Strategy B momentum window is intentionally not enough here:
    entries are blocked only when price, EMA structure and recent momentum all
    agree on a bearish regime. Mixed evidence stays NEUTRAL.
    """
    if df_4h is None or len(df_4h) < MARKET_EMA_SLOW + 1:
        return "UNKNOWN"
    close = df_4h["close"].astype(float)
    fast = close.ewm(span=MARKET_EMA_FAST, adjust=False).mean()
    slow = close.ewm(span=MARKET_EMA_SLOW, adjust=False).mean()
    momentum = trend_4h(df_4h)
    last = float(close.iloc[-1])
    if last > float(fast.iloc[-1]) > float(slow.iloc[-1]) and momentum == "UP":
        return "BULLISH"
    if last < float(fast.iloc[-1]) < float(slow.iloc[-1]) and momentum == "DOWN":
        return "BEARISH"
    return "NEUTRAL"


# ── ATR: simple mean of the last N true ranges (the original's formula,
# deliberately NOT Wilder smoothing — must match the proven behaviour) ──
def calc_atr(df: pd.DataFrame, period: int = ATR_PERIOD) -> float:
    if len(df) < period + 1:
        return 0.0
    h, l, pc = df["high"], df["low"], df["close"].shift()
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return float(tr.tail(period).mean())


def benchmark_return_15m(df_15m: pd.DataFrame | None,
                         lookback: int = TRIGGER_15M_LOOKBACK) -> float | None:
    """Signed BTC move across the closed candles used by the entry trigger."""
    if df_15m is None or len(df_15m) < max(lookback, 1):
        return None
    recent = df_15m.tail(max(lookback, 1))
    start = float(recent["open"].iloc[0])
    end = float(recent["close"].iloc[-1])
    if start <= 0:
        return None
    return round((end - start) / start * 100, 4)


def evaluate_15m_trigger(df_15m: pd.DataFrame | None, direction: str,
                          level: float, current_price: float,
                          benchmark_return_pct: float | None = None) -> dict:
    """Require fresh, liquid follow-through away from the 1h level."""
    if df_15m is None or len(df_15m) < MIN_15M_CANDLES:
        return {"passed": False, "reason": "insufficient_data", "score": 0.0}
    if direction not in {"LONG", "SHORT"} or level <= 0 or current_price <= 0:
        return {"passed": False, "reason": "invalid_input", "score": 0.0}

    lookback = max(1, min(TRIGGER_15M_LOOKBACK, 2))
    recent = df_15m.tail(lookback).astype(float)
    history = df_15m.iloc[:-lookback].tail(20).astype(float)
    baseline_volume = float(history["volume"].median()) if not history.empty else 0.0
    if baseline_volume <= 0:
        return {"passed": False, "reason": "no_volume_baseline", "score": 0.0}

    m = 1.0 if direction == "LONG" else -1.0
    touch_series = recent["low"] if direction == "LONG" else recent["high"]
    touched = bool(((touch_series - level).abs() / level <= TRIGGER_15M_LEVEL_TOL).any())
    if not touched:
        return {"passed": False, "reason": "no_fresh_level_touch", "score": 0.0}

    last_close = float(recent["close"].iloc[-1])
    safe_close = last_close > level if direction == "LONG" else last_close < level
    if not safe_close:
        return {"passed": False, "reason": "closed_through_level", "score": 0.0}

    atr_15m = calc_atr(df_15m)
    if atr_15m <= 0:
        return {"passed": False, "reason": "invalid_atr", "score": 0.0}

    start = float(recent["open"].iloc[0])
    signed_move = m * (last_close - start)
    impulse_atr = signed_move / atr_15m
    if impulse_atr < TRIGGER_15M_MIN_IMPULSE_ATR:
        return {
            "passed": False,
            "reason": "weak_directional_impulse",
            "score": 0.0,
            "impulse_atr": round(impulse_atr, 4),
        }

    directional = recent[(recent["close"] - recent["open"]) * m > 0]
    if directional.empty:
        return {"passed": False, "reason": "no_directional_candle", "score": 0.0}

    # A two-candle bounce after an outsized opposite impulse is not a new
    # move by itself.  The volume-baseline check alone can still score it
    # highly because both rebound candles may sit above ordinary background
    # volume.  Rebuild the opposite displacement leg — the consecutive
    # opposite-direction closed candles immediately before the confirmation
    # window, capped by TRIGGER_15M_CONTEXT_CANDLES total context — and
    # require the recovery to actually answer it.
    recovery_volume = float(directional["volume"].sum())
    context_budget = max(0, TRIGGER_15M_CONTEXT_CANDLES - lookback)
    leg = []
    for offset in range(1, context_budget + 1):
        idx = len(df_15m) - lookback - offset
        if idx < 0:
            break
        candle = df_15m.iloc[idx].astype(float)
        if float(candle["close"] - candle["open"]) * m < 0:
            leg.append(candle)
        else:
            break
    prior_volume_ratio = 0.0
    prior_body_ratio = 0.0
    prior_body_atr = 0.0
    if leg:
        # leg[] is reverse-chronological (walked backwards), so the leg's net
        # displacement runs from the oldest candle's open (leg[-1]) to the
        # newest candle's close (leg[0]).
        leg_move = abs(float(leg[-1]["open"]) - float(leg[0]["close"]))
        leg_volume = sum(max(0.0, float(c["volume"])) for c in leg)
        prior_volume_ratio = leg_volume / max(recovery_volume, 1e-9)
        prior_body_ratio = leg_move / max(signed_move, 1e-9)
        prior_body_atr = leg_move / atr_15m
        if (prior_body_atr >= TRIGGER_15M_PRIOR_OPPOSITE_MIN_BODY_ATR
                and prior_body_ratio >= TRIGGER_15M_PRIOR_OPPOSITE_MIN_BODY_RATIO
                and prior_volume_ratio >= TRIGGER_15M_PRIOR_OPPOSITE_MIN_VOLUME_RATIO):
            return {
                "passed": False,
                "reason": "dominant_prior_opposite_15m_candle",
                "score": 0.0,
                "leg_candles": len(leg),
                "prior_volume_ratio": round(prior_volume_ratio, 4),
                "prior_body_ratio": round(prior_body_ratio, 4),
                "prior_body_atr": round(prior_body_atr, 4),
            }

        # The leg traded through the level: this is a reclaim attempt, not a
        # bounce off a held level.  Two closes back above the level alone are
        # not proof of a reclaim — demand that the recovery answers a real
        # share of the displacement in both range and volume, and that every
        # confirmation close held the level.
        if direction == "LONG":
            leg_extreme = min(float(c["low"]) for c in leg)
            pierced = leg_extreme < level * (1.0 - TRIGGER_15M_LEVEL_TOL)
            closes_held = bool((recent["close"] > level).all())
        else:
            leg_extreme = max(float(c["high"]) for c in leg)
            pierced = leg_extreme > level * (1.0 + TRIGGER_15M_LEVEL_TOL)
            closes_held = bool((recent["close"] < level).all())
        if pierced:
            recovered_enough = (
                signed_move >= TRIGGER_15M_RECLAIM_MIN_RECOVERY_RATIO * leg_move
            )
            volume_enough = (
                recovery_volume >= TRIGGER_15M_RECLAIM_MIN_VOLUME_RATIO * leg_volume
            )
            if not (closes_held and recovered_enough and volume_enough):
                return {
                    "passed": False,
                    "reason": "unconfirmed_level_reclaim",
                    "score": 0.0,
                    "leg_candles": len(leg),
                    "closes_held": closes_held,
                    "prior_volume_ratio": round(prior_volume_ratio, 4),
                    "prior_body_ratio": round(prior_body_ratio, 4),
                    "prior_body_atr": round(prior_body_atr, 4),
                }

    volume_ratio = float(directional["volume"].max()) / baseline_volume
    if volume_ratio < TRIGGER_15M_MIN_VOLUME_RATIO:
        return {
            "passed": False,
            "reason": "weak_directional_volume",
            "score": 0.0,
            "volume_ratio": round(volume_ratio, 4),
        }

    window_high = float(recent["high"].max())
    window_low = float(recent["low"].min())
    window_range = window_high - window_low
    close_location_long = (
        (last_close - window_low) / window_range if window_range > 0 else 0.5
    )
    close_location = close_location_long if direction == "LONG" else 1.0 - close_location_long
    if close_location < TRIGGER_15M_MIN_CLOSE_LOCATION:
        return {
            "passed": False,
            "reason": "weak_close_location",
            "score": 0.0,
            "close_location": round(close_location, 4),
        }

    close_distance_atr = m * (last_close - level) / atr_15m
    if close_distance_atr < TRIGGER_15M_MIN_CLOSE_DISTANCE_ATR:
        return {
            "passed": False,
            "reason": "close_not_away_from_level",
            "score": 0.0,
            "close_distance_atr": round(close_distance_atr, 4),
        }

    live_retrace_atr = m * (current_price - last_close) / atr_15m
    if live_retrace_atr < -TRIGGER_15M_MAX_LIVE_RETRACE_ATR:
        return {
            "passed": False,
            "reason": "live_price_reversed_trigger",
            "score": 0.0,
            "live_retrace_atr": round(live_retrace_atr, 4),
        }
    if live_retrace_atr > TRIGGER_15M_MAX_LIVE_EXTENSION_ATR:
        return {
            "passed": False,
            "reason": "live_price_chased_trigger",
            "score": 0.0,
            "live_retrace_atr": round(live_retrace_atr, 4),
        }

    pair_return_pct = m * (last_close - start) / start * 100 if start > 0 else 0.0
    benchmark_participation = None
    if benchmark_return_pct is not None:
        directional_benchmark = m * float(benchmark_return_pct)
        if directional_benchmark >= BENCHMARK_ACTIVE_MOVE_PCT:
            benchmark_participation = pair_return_pct / directional_benchmark
            if benchmark_participation < BENCHMARK_MIN_PARTICIPATION:
                return {
                    "passed": False,
                    "reason": "underperforming_active_btc",
                    "score": 0.0,
                    "pair_return_pct": round(pair_return_pct, 4),
                    "benchmark_return_pct": round(float(benchmark_return_pct), 4),
                    "benchmark_participation": round(benchmark_participation, 4),
                }

    volume_component = min(volume_ratio / 1.5, 1.0)
    impulse_component = min(impulse_atr / 0.8, 1.0)
    distance_component = min(close_distance_atr / 0.5, 1.0)
    score = (
        0.35 * volume_component
        + 0.35 * impulse_component
        + 0.20 * close_location
        + 0.10 * distance_component
    )
    return {
        "passed": True,
        "reason": "confirmed",
        "score": round(max(0.0, min(1.0, score)), 4),
        "lookback_candles": lookback,
        "volume_ratio": round(volume_ratio, 4),
        "impulse_atr": round(impulse_atr, 4),
        "close_location": round(close_location, 4),
        "close_distance_atr": round(close_distance_atr, 4),
        "live_retrace_atr": round(live_retrace_atr, 4),
        "prior_volume_ratio": round(prior_volume_ratio, 4),
        "prior_body_ratio": round(prior_body_ratio, 4),
        "prior_body_atr": round(prior_body_atr, 4),
        "pair_return_pct": round(pair_return_pct, 4),
        "benchmark_return_pct": (
            round(float(benchmark_return_pct), 4)
            if benchmark_return_pct is not None else None
        ),
        "benchmark_participation": (
            round(benchmark_participation, 4)
            if benchmark_participation is not None else None
        ),
    }


def opposing_level_rejections(df_1h: pd.DataFrame | None, price: float,
                              direction: str) -> dict:
    """Find a nearby hourly wall with repeated failed tests.

    This is intentionally a *context veto*, not another level generator.  A
    LONG is blocked only when price is immediately below an overhead resistance
    that has rejected at least ``OPPOSING_LEVEL_MIN_REJECTIONS`` attempts in
    the recent hourly window.  The mirror condition applies to SHORTs.  An
    isolated break-and-reject cannot turn a level into a permanent wall.
    """
    empty = {
        "blocked": False,
        "level": None,
        "distance_pct": None,
        "rejection_count": 0,
        "required_rejections": max(1, OPPOSING_LEVEL_MIN_REJECTIONS),
        "lookback_hours": max(1, OPPOSING_LEVEL_LOOKBACK_1H),
    }
    if (df_1h is None or df_1h.empty or price <= 0
            or direction not in {"LONG", "SHORT"}):
        return empty

    lookback = max(1, OPPOSING_LEVEL_LOOKBACK_1H)
    required = max(1, OPPOSING_LEVEL_MIN_REJECTIONS)
    touch_tol = max(0.0, OPPOSING_LEVEL_TOUCH_TOL)
    max_distance = max(0.0, OPPOSING_LEVEL_MAX_DISTANCE_PCT) / 100.0
    window = df_1h.tail(lookback).astype(float)
    upper_bound = price * (1.0 + max_distance)
    lower_bound = price * (1.0 - max_distance)

    if direction == "LONG":
        candidate_levels = [
            float(high) for high in window["high"]
            if price <= float(high) <= upper_bound
        ]
    else:
        candidate_levels = [
            float(low) for low in window["low"]
            if lower_bound <= float(low) <= price
        ]
    if not candidate_levels:
        return empty

    best_level = None
    best_count = 0
    best_distance = None
    for candidate in candidate_levels:
        count = _count_level_rejections(window, candidate, direction, touch_tol)
        distance = abs(candidate - price) / price * 100
        if (count > best_count
                or (count == best_count and (best_distance is None or distance < best_distance))):
            best_level = candidate
            best_count = count
            best_distance = distance

    return {
        "blocked": best_count >= required,
        "level": round(best_level, 8) if best_level is not None else None,
        "distance_pct": round(best_distance, 4) if best_distance is not None else None,
        "rejection_count": best_count,
        "required_rejections": required,
        "lookback_hours": lookback,
    }


def _count_level_rejections(window: pd.DataFrame, candidate: float,
                            direction: str, touch_tol: float) -> int:
    """Hourly candles that tested `candidate` and were pushed back."""
    count = 0
    for _, candle in window.iterrows():
        open_ = float(candle["open"])
        high = float(candle["high"])
        low = float(candle["low"])
        close = float(candle["close"])
        candle_range = high - low
        if candle_range <= 0:
            continue
        if direction == "LONG":
            touched = abs(high - candidate) / candidate <= touch_tol
            rejection = (
                close < candidate
                and (close <= open_
                     or (high - max(open_, close)) / candle_range >= REJECTION_WICK_RATIO)
            )
        else:
            touched = abs(low - candidate) / candidate <= touch_tol
            rejection = (
                close > candidate
                and (close >= open_
                     or (min(open_, close) - low) / candle_range >= REJECTION_WICK_RATIO)
            )
        if touched and rejection:
            count += 1
    return count


def obstacle_free_space(df_1h: pd.DataFrame | None, price: float,
                        direction: str, risk_per_unit: float) -> dict:
    """Free distance (in R, after round-trip taker fees) to the nearest
    repeatedly-defended wall inside the take-profit corridor.

    A LONG whose TP1 sits at or beyond a resistance that rejected
    ``OBSTACLE_MIN_REJECTIONS`` recent hourly tests has no room to pay for
    its risk.  Two exemptions keep the check honest:

    - a wall closer than ``OBSTACLE_MIN_DISTANCE_R`` is the noise band the
      fresh 15m impulse is resolving RIGHT NOW (an APT-style range-top
      breakout), not an overhead obstacle;
    - a wall that price has CLOSED beyond within the last few hourly candles
      is a confirmed breakout, not an obstacle.
    """
    empty = {
        "blocked": False,
        "level": None,
        "free_r": None,
        "rejection_count": 0,
        "min_free_r": OBSTACLE_MIN_FREE_SPACE_R,
    }
    if (df_1h is None or df_1h.empty or price <= 0 or risk_per_unit <= 0
            or direction not in {"LONG", "SHORT"}):
        return empty

    m = 1.0 if direction == "LONG" else -1.0
    touch_tol = max(0.0, OPPOSING_LEVEL_TOUCH_TOL)
    window = df_1h.tail(max(1, OPPOSING_LEVEL_LOOKBACK_1H)).astype(float)
    scan_limit = price + m * risk_per_unit * max(OBSTACLE_SCAN_R, 0.0)
    scan_floor = price + m * risk_per_unit * max(OBSTACLE_MIN_DISTANCE_R, 0.0)

    if direction == "LONG":
        candidates = sorted({
            float(high) for high in window["high"]
            if scan_floor <= float(high) <= scan_limit
        })
    else:
        candidates = sorted({
            float(low) for low in window["low"]
            if scan_limit <= float(low) <= scan_floor
        }, reverse=True)
    if not candidates:
        return empty

    recent_closes = window["close"].tail(max(1, OBSTACLE_BREAK_CONFIRM_CANDLES))
    fee_r = 2.0 * (TAKER_FEE_PCT / 100.0) * price / risk_per_unit
    for candidate in _merge_levels(candidates) if direction == "LONG" \
            else sorted(_merge_levels(candidates), reverse=True):
        rejections = _count_level_rejections(window, candidate, direction, touch_tol)
        if rejections < max(1, OBSTACLE_MIN_REJECTIONS):
            continue
        if direction == "LONG":
            broken = bool((recent_closes > candidate * (1.0 + touch_tol)).any())
        else:
            broken = bool((recent_closes < candidate * (1.0 - touch_tol)).any())
        if broken:
            continue
        free_r = m * (candidate - price) / risk_per_unit - fee_r
        return {
            "blocked": free_r < OBSTACLE_MIN_FREE_SPACE_R,
            "level": round(candidate, 8),
            "free_r": round(free_r, 4),
            "rejection_count": rejections,
            "min_free_r": OBSTACLE_MIN_FREE_SPACE_R,
        }
    return empty


# ── Scoring: lower is better; LONG best near the range bottom, SHORT near
# the top ──
def score(dist_pct: float, rpos: float, direction: str) -> float:
    if direction == "LONG":
        quality = max((100 - rpos) / 100, 0.01)
    else:
        quality = max(rpos / 100, 0.01)
    return dist_pct / quality


def _rejection_strength(df: pd.DataFrame, level: float, level_type: str) -> float:
    best = 0.0
    for _, candle in df.tail(FRESH_TOUCH_CANDLES).iterrows():
        high, low = float(candle["high"]), float(candle["low"])
        close = float(candle["close"])
        rng = high - low
        if rng <= 0:
            continue
        if (level_type == "support"
                and abs(low - level) / level <= FRESH_TOUCH_TOL
                and close > level):
            best = max(best, (close - low) / rng)
        elif (level_type == "resistance"
              and abs(high - level) / level <= FRESH_TOUCH_TOL
              and close < level):
            best = max(best, (high - close) / rng)
    return max(0.0, min(1.0, best))


def _level_touch_quality(df: pd.DataFrame, level: float, level_type: str) -> tuple[float, int]:
    """Reward established zones without treating heavily retested zones as fresh."""
    older = df.iloc[:-FRESH_TOUCH_CANDLES] if len(df) > FRESH_TOUCH_CANDLES else df.iloc[:0]
    series = older["low"] if level_type == "support" else older["high"]
    touches = int(((series - level).abs() / level <= FRESH_TOUCH_TOL).sum())
    if touches <= 0:
        return 0.0, touches
    if touches <= 2:
        return 1.0, touches
    if touches <= 4:
        return 0.7, touches
    return 0.35, touches


def level_quality(df_1h: pd.DataFrame, df_4h: pd.DataFrame, price: float,
                  match: dict, rpos: float, direction: str) -> dict:
    """Return an auditable 0..1 zone-quality score and its components."""
    proximity = max(0.0, 1.0 - float(match["dist_pct"]) / max(LEVEL_PROXIMITY_PCT, 1e-9))
    range_edge = (100.0 - rpos) / 100.0 if direction == "LONG" else rpos / 100.0
    rejection = _rejection_strength(df_1h, float(match["level"]), match["type"])
    touches, touch_count = _level_touch_quality(df_1h, float(match["level"]), match["type"])

    lvls_4h = find_levels(df_4h.tail(100))
    same_type = lvls_4h["supports"] if match["type"] == "support" else lvls_4h["resistances"]
    nearest_4h_pct = min(
        (abs(float(match["level"]) - lvl) / float(match["level"]) * 100 for lvl in same_type),
        default=CONFIRM_4H_TOL_PCT,
    )
    confirmation = max(0.0, 1.0 - nearest_4h_pct / max(CONFIRM_4H_TOL_PCT, 1e-9))
    components = {
        "proximity": round(proximity, 4),
        "range_edge": round(max(0.0, min(1.0, range_edge)), 4),
        "rejection": round(rejection, 4),
        "touch_freshness": round(touches, 4),
        "confirmation_4h": round(confirmation, 4),
    }
    quality = (
        0.20 * components["proximity"]
        + 0.20 * components["range_edge"]
        + 0.25 * components["rejection"]
        + 0.15 * components["touch_freshness"]
        + 0.20 * components["confirmation_4h"]
    )
    return {"score": round(quality, 4), "components": components, "prior_touches": touch_count}


def expected_value_r(quality: float, market_regime: str = "NEUTRAL",
                     direction: str = "LONG") -> float:
    """Conservative setup EV in R, used for ranking rather than PnL claims.

    The target probabilities decay across the staged grid. This is a
    deterministic ranking model; live R outcomes can later calibrate it.
    """
    q = max(0.0, min(1.0, float(quality)))
    p_tp1 = 0.30 + 0.35 * q
    favorable = (
        (direction == "LONG" and market_regime == "BULLISH")
        or (direction == "SHORT" and market_regime == "BEARISH")
    )
    adverse = (
        (direction == "LONG" and market_regime == "BEARISH")
        or (direction == "SHORT" and market_regime == "BULLISH")
    )
    regime_factor = 1.03 if favorable else 0.85 if adverse else 1.0
    p_tp1 = max(0.0, min(0.85, p_tp1 * regime_factor))
    grid = _tp_grid_config()
    survival = (1.0, 0.60, 0.35)
    reward = sum(frac * r_mult * survival[min(i, len(survival) - 1)]
                 for i, (r_mult, frac) in enumerate(grid))
    return round(p_tp1 * reward - (1.0 - p_tp1), 4)


def select_best(candidates: list[dict]) -> dict | None:
    if not candidates:
        return None
    if any("expected_value_r" in candidate for candidate in candidates):
        return max(candidates, key=lambda c: c.get("expected_value_r", float("-inf")))
    return min(candidates, key=lambda c: c["score"])


def breakeven_offset_pct(entry_fee_pct: float | None = None) -> float:
    """Offset (in % of entry) for the post-TP1 'breakeven' stop of the
    runner. The flat +0.05% used before was BELOW a round-trip taker cost
    (~0.11% at Bybit VIP0), so a 'breakeven' exit was a guaranteed loss —
    audit fix 13.07. Real breakeven = entry fee + exit taker fee (the BE
    stop fills as a market order) + a slippage buffer, floored at the
    legacy BE_PLUS_PCT. Pass the ACTUAL entry fee as % of notional when
    known; falls back to the configured taker rate."""
    entry_pct = entry_fee_pct if (entry_fee_pct and entry_fee_pct > 0) else TAKER_FEE_PCT
    return max(BE_PLUS_PCT, entry_pct + TAKER_FEE_PCT + BE_SLIPPAGE_BUFFER_PCT)


# ── Trade levels ──
def calc_trade_levels(entry: float, direction: str, level: float,
                      atr: float = 0.0) -> dict | None:
    """Stop strictly BEYOND the level ± ATR padding; TP grid as fixed
    percentages from entry. Returns None when the stop would exceed
    MAX_STOP_PCT — the signal is cancelled, never resized."""
    m = 1 if direction == "LONG" else -1
    atr_padding = atr * ATR_STOP_MULT if atr > 0 else 0
    structural_stop = level - m * atr_padding

    stop_pct = abs(structural_stop - entry) / entry * 100
    if stop_pct < MIN_STOP_PCT:
        stop = round(entry - m * entry * MIN_STOP_PCT / 100, 8)
        stop_pct = MIN_STOP_PCT
    else:
        stop = round(structural_stop, 8)
    # The original checks MAX after the min-floor, against the live price —
    # entry here IS that price.
    if abs(stop - entry) / entry * 100 > MAX_STOP_PCT:
        return None
    # A short's stop must stay above entry, a long's below — a level the
    # price has already crossed produces a nonsense stop; cancel honestly.
    if (direction == "LONG" and stop >= entry) or (direction == "SHORT" and stop <= entry):
        return None

    risk_dist = abs(entry - stop)
    tp_grid = [
        {"price": round(entry + m * risk_dist * r_mult, 8), "fraction": frac}
        for r_mult, frac in _tp_grid_config()
    ]
    return {
        "stop": stop,
        "stop_pct": round(abs(stop - entry) / entry * 100, 3),
        "tp_grid": tp_grid,
    }


# ── Full evaluation for one symbol ──
def evaluate_symbol(symbol: str, df_1h: pd.DataFrame, df_4h: pd.DataFrame,
                    price: float, df_15m: pd.DataFrame | None = None,
                    benchmark_return_pct: float | None = None,
                    context: dict | None = None) -> tuple[dict | None, str | None]:
    """(candidate, None) when every B condition holds; (None, reason) with a
    machine-readable reject reason for the decision journal otherwise.

    ``context`` is an optional dict filled IN PLACE as the evaluation walks
    its stages, so a caller can see how far a setup got and what it would
    have traded even when it was rejected.  This is what lets the shadow
    system give an INJ-type trigger rejection a hypothetical entry/stop/TP
    and compare accepted against rejected on one methodology.  Filling it
    changes no decision — every return value is byte-identical without it.
    """
    ctx = context if context is not None else {}
    ctx["stage"] = "start"
    if price is None or price <= 0:
        return None, "no_price"
    if df_1h is None or len(df_1h) < MIN_1H_CANDLES:
        return None, "insufficient_1h_data"

    levels = find_levels(df_1h.tail(150))
    match = nearest_level(price, levels)
    if not match:
        return None, "no_level_nearby"
    ctx.update({
        "stage": "level",
        "level": float(match["level"]),
        "level_type": match["type"],
        "dist_pct": match["dist_pct"],
        "direction": "LONG" if match["type"] == "support" else "SHORT",
        "price": float(price),
    })

    if not is_fresh_touch(df_1h, match["level"], match["type"]):
        return None, "no_fresh_touch"

    rpos = range_pos(price, df_1h)
    direction = "LONG" if match["type"] == "support" else "SHORT"
    ctx["range_pos"] = rpos
    if direction == "LONG" and rpos > RANGE_LONG_MAX:
        return None, "long_too_high_in_range"
    if direction == "SHORT" and rpos < RANGE_SHORT_MIN:
        return None, "short_too_low_in_range"

    if not has_rejection_candle(df_1h, match["level"], match["type"]):
        return None, "no_rejection_candle"

    if not confirm_4h(df_4h, match["level"], match["type"]):
        return None, "no_4h_confirmation"

    trend = trend_4h(df_4h)
    ctx["trend_4h"] = trend
    if not ((direction == "LONG" and trend == "UP")
            or (direction == "SHORT" and trend == "DOWN")):
        return None, f"trend_4h_{trend.lower()}_blocks_{direction.lower()}"

    # Context for the journal/AI: nearby wall pressure is reported but does
    # NOT veto on its own — APT #40 broke out through a heavily-tested range
    # top and paid +1.9R.  The economic veto lives in obstacle_free_space,
    # which exempts the noise band the entry impulse is resolving.
    opposing_level = opposing_level_rejections(df_1h, price, direction)
    ctx["opposing_level"] = opposing_level
    ctx["stage"] = "structure_ok"

    # Hypothetical levels are computed BEFORE the trigger so a trigger
    # rejection still carries the entry/stop/TP it would have traded.
    atr = calc_atr(df_1h)
    ctx["atr_1h"] = round(atr, 8)
    hypothetical = calc_trade_levels(price, direction, match["level"], atr)
    if hypothetical is not None:
        ctx["hypothetical_levels"] = hypothetical

    trigger_15m = evaluate_15m_trigger(
        df_15m,
        direction,
        float(match["level"]),
        price,
        benchmark_return_pct=benchmark_return_pct,
    )
    ctx["trigger_15m"] = trigger_15m
    if df_15m is not None and not trigger_15m["passed"]:
        return None, f"15m_{trigger_15m['reason']}"
    ctx["stage"] = "trigger_ok"

    trade_levels = hypothetical
    if trade_levels is None:
        return None, "stop_out_of_bounds"

    risk_per_unit = abs(price - trade_levels["stop"])
    obstacle = obstacle_free_space(df_1h, price, direction, risk_per_unit)
    ctx["obstacle_map"] = obstacle
    if obstacle["blocked"] and OBSTACLE_VETO_ENABLED:
        return None, "insufficient_free_space_to_obstacle"

    quality = level_quality(df_1h, df_4h, price, match, rpos, direction)
    ctx["level_quality"] = quality
    if quality["score"] < MIN_LEVEL_QUALITY:
        return None, "level_quality_below_min"

    sig_score = score(match["dist_pct"], rpos, direction)
    setup_ev = expected_value_r(quality["score"], direction=direction)
    ctx["expected_value_r"] = setup_ev
    if setup_ev < MIN_EXPECTANCY_R:
        return None, "expectancy_below_min"
    ctx["stage"] = "accepted"
    return {
        "symbol": symbol,
        "action": "buy" if direction == "LONG" else "sell",
        "direction": direction,
        "source": "strategy_b",
        "playbook": "strategy_b",
        "exit_model": "fixed_grid",
        "stop_price": trade_levels["stop"],
        "stop_pct": trade_levels["stop_pct"],
        "tp_grid": trade_levels["tp_grid"],
        "level": match["level"],
        "level_type": match["type"],
        "dist_pct": match["dist_pct"],
        "range_pos": rpos,
        "trend_4h": trend,
        "confirmed_4h": True,
        "trigger_15m": trigger_15m,
        "opposing_level": opposing_level,
        "obstacle_map": obstacle,
        "atr_1h": round(atr, 8),
        "level_quality": quality,
        "expected_value_r": setup_ev,
        "score": round(sig_score, 4),
        # UI-only: lower score = better; squashed into (0..1] for the cards
        "confidence": round(1 / (1 + sig_score), 4),
    }, None
