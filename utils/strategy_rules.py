"""
Strategy rules—one code path for Flash strategies.

The same series functions, the same snapshot builder and the same
condition evaluator are used by the live scanner and by the backtester.
There is no separate "backtest implementation" that could quietly drift
from what actually trades.
"""
import re
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from utils.data_manager import SYMBOLS

TIMEFRAMES = ("15m", "1h", "4h")


# ──────────────────────────────────────────────
# Indicator series (vectorized; last value == live value)
# ──────────────────────────────────────────────
def rsi_series(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).rolling(n).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(n).mean()
    rs = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def ema_series(close: pd.Series, span: int) -> pd.Series:
    return close.ewm(span=span, adjust=False).mean()


def macd_label_series(close: pd.Series) -> pd.Series:
    """Per-bar MACD label: bullish/bearish with zero-cross overrides."""
    ema12 = ema_series(close, 12)
    ema26 = ema_series(close, 26)
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()

    labels = pd.Series(np.where(macd_line > signal_line, "bullish", "bearish"),
                       index=close.index)
    prev = macd_line.shift(1)
    labels[(prev < 0) & (macd_line > 0)] = "zero_cross_up"
    labels[(prev > 0) & (macd_line < 0)] = "zero_cross_down"
    return labels


def cross_label_series(close: pd.Series) -> pd.Series:
    """EMA50/EMA200 golden/death cross on the crossing bar, else 'none'."""
    e50 = ema_series(close, 50)
    e200 = ema_series(close, 200)
    prev_diff = (e50 - e200).shift(1)
    diff = e50 - e200
    labels = pd.Series("none", index=close.index)
    labels[(prev_diff < 0) & (diff > 0)] = "golden_cross"
    labels[(prev_diff > 0) & (diff < 0)] = "death_cross"
    return labels


def atr_series(df: pd.DataFrame, n: int = 14) -> pd.Series:
    tr = pd.concat([
        df['high'] - df['low'],
        (df['high'] - df['close'].shift()).abs(),
        (df['low'] - df['close'].shift()).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def bb_pct_series(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.Series:
    """Bollinger %B: 0 = at lower band, 1 = at upper band. Mirrors
    IndicatorAnalystAgent's bollinger.pct_b exactly."""
    mid = close.rolling(n).mean()
    std = close.rolling(n).std()
    upper, lower = mid + k * std, mid - k * std
    pct = (close - lower) / (upper - lower).replace(0, np.nan)
    return pct.fillna(0.5)


def bb_signal_series(close: pd.Series, n: int = 20, k: float = 2.0) -> pd.Series:
    """Mirrors IndicatorAnalystAgent's bollinger.signal precedence: band-touch
    (at_lower_band/at_upper_band) overrides squeeze when both are true."""
    mid = close.rolling(n).mean()
    std = close.rolling(n).std()
    upper, lower = mid + k * std, mid - k * std
    width = (upper - lower) / mid.replace(0, np.nan)
    labels = pd.Series("neutral", index=close.index)
    labels[width < 0.02] = "squeeze"
    labels[close <= lower] = "at_lower_band"
    labels[close >= upper] = "at_upper_band"
    return labels


def stoch_k_series(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Mirrors IndicatorAnalystAgent's stochastic.k exactly."""
    low, high, close = df['low'], df['high'], df['close']
    lowest_low = low.rolling(n).min()
    highest_high = high.rolling(n).max()
    return 100 * (close - lowest_low) / (highest_high - lowest_low + 1e-9)


def stoch_signal_series(df: pd.DataFrame, n: int = 14, d: int = 3) -> pd.Series:
    """Mirrors IndicatorAnalystAgent's stochastic.signal precedence:
    oversold/overbought checked first, then a %K/%D cross overrides them."""
    k = stoch_k_series(df, n)
    d_line = k.rolling(d).mean()
    prev_k, prev_d = k.shift(1), d_line.shift(1)
    labels = pd.Series("neutral", index=df.index)
    labels[(k < 20) & (d_line < 20)] = "oversold"
    labels[(k > 80) & (d_line > 80)] = "overbought"
    labels[(prev_k < prev_d) & (k > d_line) & (k < 50)] = "bullish_cross"
    labels[(prev_k > prev_d) & (k < d_line) & (k > 50)] = "bearish_cross"
    return labels


def adx_series(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Trend strength. Mirrors PlaybookEngine._adx exactly (Wilder/EWM
    smoothing, its own internal true-range) -- deliberately NOT built on top
    of this file's atr_series, which uses a different (simple rolling-mean)
    smoothing and would give a numerically different ADX."""
    high, low, close = df['high'], df['low'], df['close']
    up, down = high.diff(), -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    tr = pd.concat([
        high - low, (high - close.shift()).abs(), (low - close.shift()).abs(),
    ], axis=1).max(axis=1)
    wilder_atr = tr.ewm(alpha=1 / n, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / n, adjust=False).mean() / wilder_atr.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1 / n, adjust=False).mean() / wilder_atr.replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean().fillna(0)


def volume_ratio_series(df: pd.DataFrame, n: int = 20) -> pd.Series:
    """Mirrors ChartWatcherAgent's volume_ratio exactly."""
    vol = df['volume']
    avg = vol.rolling(n).mean()
    return (vol / avg.replace(0, np.nan)).fillna(1.0)


def macd_hist_series(close: pd.Series) -> pd.Series:
    """Mirrors IndicatorAnalystAgent's macd.histogram exactly."""
    ema12, ema26 = ema_series(close, 12), ema_series(close, 26)
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    return macd_line - signal_line


def rsi_divergence_series(close: pd.Series, lookback: int = 10) -> pd.Series:
    """Mirrors IndicatorAnalystAgent's rsi_divergence exactly -- reuses this
    file's own rsi_series (identical formula to IndicatorAnalyst's inline RSI)."""
    rsi = rsi_series(close)
    price_trend = close - close.shift(lookback)
    rsi_trend = rsi - rsi.shift(lookback)
    labels = pd.Series("none", index=close.index)
    labels[(price_trend > 0) & (rsi_trend < -3)] = "bearish_divergence"
    labels[(price_trend < 0) & (rsi_trend > 3)] = "bullish_divergence"
    return labels


def build_snapshot(dfs: dict) -> dict:
    """Latest rule-relevant values per timeframe from closed-candle frames."""
    snapshot = {}
    for tf, df in dfs.items():
        if df is None or len(df) < 30:
            snapshot[tf] = {}
            continue
        close = df['close']
        snapshot[tf] = {
            "close": float(close.iloc[-1]),
            "rsi": float(rsi_series(close).iloc[-1]),
            "ema9": float(ema_series(close, 9).iloc[-1]),
            "ema21": float(ema_series(close, 21).iloc[-1]),
            "ema50": float(ema_series(close, 50).iloc[-1]),
            "ema200": float(ema_series(close, 200).iloc[-1]),
            "macd_label": str(macd_label_series(close).iloc[-1]),
            "macd_hist": float(macd_hist_series(close).iloc[-1]),
            "cross": str(cross_label_series(close).iloc[-1]),
            "bb_pct": float(bb_pct_series(close).iloc[-1]),
            "bb_signal": str(bb_signal_series(close).iloc[-1]),
            "stoch_k": float(stoch_k_series(df).iloc[-1]),
            "stoch_signal": str(stoch_signal_series(df).iloc[-1]),
            "adx": float(adx_series(df).iloc[-1]),
            "vol_ratio": float(volume_ratio_series(df).iloc[-1]),
            "rsi_div": str(rsi_divergence_series(close).iloc[-1]),
        }
    return snapshot


# ──────────────────────────────────────────────
# Condition evaluation (shared: live scanner + backtester)
# ──────────────────────────────────────────────
_OPS = {
    "lt": lambda a, b: a < b,
    "lte": lambda a, b: a <= b,
    "gt": lambda a, b: a > b,
    "gte": lambda a, b: a >= b,
}


# metric -> (snapshot key, display label, value format) for every "value op
# threshold" condition -- one shared code path instead of one hand-written
# block per metric, so there is only one comparison implementation to audit.
_NUMERIC_METRICS = {
    "rsi":           ("rsi",        "RSI",       "{:.1f}"),
    "adx":           ("adx",        "ADX",       "{:.1f}"),
    "volume_ratio":  ("vol_ratio",  "Vol",       "{:.2f}"),
    "stochastic_k":  ("stoch_k",    "Stoch %K",  "{:.1f}"),
    "bb_pct":        ("bb_pct",     "BB %B",     "{:.2f}"),
    "macd_hist":     ("macd_hist",  "MACD hist", "{:.5f}"),
}


def condition_matches(condition: dict, price: float, snapshot: dict) -> tuple[bool, str]:
    tf = condition.get("timeframe", "1h")
    values = snapshot.get(tf, {})
    metric = condition.get("metric")

    if metric in _NUMERIC_METRICS:
        key, label, fmt = _NUMERIC_METRICS[metric]
        value = values.get(key)
        target = condition.get("value")
        op = condition.get("operator", "lt")
        if value is None or target is None:
            return False, f"{label} {tf}: no data"
        value_str = fmt.format(value)
        return _OPS.get(op, lambda a, b: False)(value, target), \
            f"{label} {tf} {value_str} {op} {target}"

    if metric in ("price_vs_ema", "price_vs_ema50"):
        period = condition.get("period", 50) if metric == "price_vs_ema" else 50
        ema = values.get(f"ema{period}")
        relation = condition.get("relation")
        if not price or not ema:
            return False, f"EMA{period} {tf}: no data"
        ok = price > ema if relation == "above" else price < ema
        return ok, f"Price {price:.4f} {relation} EMA{period} {ema:.4f}"

    if metric == "macd":
        label = values.get("macd_label", "neutral")
        relation = condition.get("relation")
        bullish = label in {"bullish", "zero_cross_up"}
        bearish = label in {"bearish", "zero_cross_down"}
        ok = bullish if relation == "bullish" else bearish
        return ok, f"MACD {tf}: {label}"

    if metric == "ema_cross":
        cross = values.get("cross", "none")
        return cross == condition.get("relation"), f"EMA cross {tf}: {cross}"

    if metric == "bb_signal":
        signal = values.get("bb_signal", "neutral")
        return signal == condition.get("relation"), f"Bollinger {tf}: {signal}"

    if metric == "stochastic_signal":
        signal = values.get("stoch_signal", "neutral")
        return signal == condition.get("relation"), f"Stoch {tf}: {signal}"

    if metric == "rsi_divergence":
        div = values.get("rsi_div", "none")
        return div == condition.get("relation"), f"RSI divergence {tf}: {div}"

    return False, f"Unsupported rule: {metric}"


def regime_from_snapshot(snapshot: dict) -> str:
    """Compact 4h regime label for Flash contracts and backtests."""
    values = snapshot.get("4h", {})
    close = values.get("close")
    ema21 = values.get("ema21")
    ema50 = values.get("ema50")
    adx = values.get("adx")
    if close is None or ema21 is None or ema50 is None or adx is None:
        return "chop"
    if adx > 22 and ema21 > ema50 and close > ema50:
        return "trend_up"
    if adx > 22 and ema21 < ema50 and close < ema50:
        return "trend_down"
    if adx < 20:
        return "range"
    return "chop"


def strategy_matches(strategy: dict, price: float, snapshot: dict) -> tuple[bool, list]:
    allowed_regimes = strategy.get("allowed_regimes") or []
    if allowed_regimes:
        regime = regime_from_snapshot(snapshot)
        if regime not in allowed_regimes:
            allowed = ", ".join(allowed_regimes)
            return False, [f"Regime 4h {regime} not in {allowed}"]

    checks = [condition_matches(c, price, snapshot)
              for c in (strategy.get("conditions") or [])]
    if not checks:
        return False, []
    return all(ok for ok, _ in checks), [detail for _, detail in checks]


# ──────────────────────────────────────────────
# Parser v2: natural language → executable rules
# ──────────────────────────────────────────────
_TF_ALIASES = {"15m": "15m", "1h": "1h", "4h": "4h"}


def _extract_percent(text: str, keywords: tuple[str, ...]) -> float | None:
    for keyword in keywords:
        match = re.search(rf"{keyword}\D{{0,18}}(\d+(?:[\.,]\d+)?)\s*%", text)
        if match:
            return float(match.group(1).replace(",", "."))
    return None


def _parse_timeframe(fragment: str | None) -> str:
    if not fragment:
        return "1h"
    return _TF_ALIASES.get(fragment.lower(), "1h")


def _parse_symbol_scope(text: str) -> list[str]:
    """Mentioned tickers limit the strategy to those symbols."""
    scope = []
    for symbol in SYMBOLS:
        base = symbol.split("/")[0]
        if re.search(rf"\b{base}\b", text, re.IGNORECASE):
            scope.append(symbol)
    return scope


def _parse_expiry(lower: str) -> str | None:
    match = re.search(r"(\d+)\s*hours?", lower)
    hours = int(match.group(1)) if match else 0
    match = re.search(r"(\d+)\s*days?", lower)
    if match:
        hours += int(match.group(1)) * 24
    if hours <= 0:
        return None
    return (datetime.now() + timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")


def _parse_max_positions(lower: str) -> int | None:
    match = re.search(r"(?:no more than|max(?:imum)?)\s*(\d+)\s*positions?", lower)
    return int(match.group(1)) if match else None


def _parse_labeled_note(text: str, label_pattern: str) -> str | None:
    match = re.search(rf"(?:{label_pattern})\s*[:=-]\s*([^.;\n]+)", text, re.IGNORECASE)
    return match.group(1).strip() if match else None


def _parse_allowed_regimes(lower: str, action: str) -> list[str]:
    regimes = []
    def add(value: str):
        if value not in regimes:
            regimes.append(value)

    if re.search(r"(trend[_ -]?up|uptrend|bullish\s+trend|long\s+trend)", lower):
        add("trend_up")
    if re.search(r"(trend[_ -]?down|downtrend|bearish\s+trend|short\s+trend)", lower):
        add("trend_down")
    if re.search(r"\brange\b", lower):
        add("range")
    if not regimes and re.search(r"trend\s+only", lower):
        add("trend_down" if action == "sell" else "trend_up")
    return regimes


def _parse_max_hold_hours(lower: str) -> int | None:
    hours = 0
    hour_match = re.search(
        r"(?:hold|max hold|holding)\D{0,18}(\d+)\s*(?:h|hour)",
        lower)
    if hour_match:
        hours += int(hour_match.group(1))
    day_match = re.search(
        r"(?:hold|max hold|holding)\D{0,18}(\d+)\s*(?:d|day)",
        lower)
    if day_match:
        hours += int(day_match.group(1)) * 24
    return hours or None


def _parse_expected_r(lower: str) -> float | None:
    patterns = (
        r"(?:expected\s*r|expectancy|minimum)\D{0,16}"
        r"(-?\d+(?:[\.,]\d+)?)\s*r?",
    )
    for pattern in patterns:
        match = re.search(pattern, lower)
        if match:
            return float(match.group(1).replace(",", "."))
    return None


def _build_edge_contract(entry_note: str | None,
                         structural_stop_note: str | None,
                         invalidation_note: str | None,
                         symbols: list[str],
                         allowed_regimes: list[str],
                         max_hold_hours: int | None,
                         expected_r: float | None) -> dict:
    missing = []
    if not entry_note:
        missing.append("entry")
    if not structural_stop_note:
        missing.append("structural_stop")
    if not invalidation_note:
        missing.append("invalidation")
    if not symbols:
        missing.append("symbols")
    if not allowed_regimes:
        missing.append("regime")
    if not max_hold_hours:
        missing.append("max_hold")
    if expected_r is None:
        missing.append("expected_r")
    return {
        "entry": entry_note,
        "structural_stop": structural_stop_note,
        "invalidation": invalidation_note,
        "allowed_regimes": allowed_regimes,
        "max_hold_hours": max_hold_hours,
        "expected_r": expected_r,
        "missing": missing,
        "complete": not missing,
    }


def parse_strategy_text(prompt: str) -> dict:
    """Parse a trader's natural-language strategy into executable rules."""
    text = prompt.strip()
    lower = text.lower()

    action = "sell" if re.search(r"\b(short|sell)\b", lower) else "buy"
    conditions = []

    op_map = {
        "<": "lt", "<=": "lte", ">": "gt", ">=": "gte",
        "below": "lt", "less than": "lt", "above": "gt", "greater than": "gt",
    }

    # RSI with optional timeframe: "RSI < 35", "RSI 4h < 30", "rsi(15m) > 70"
    for match in re.finditer(
            r"rsi\s*\(?\s*(15m|1h|4h)?\s*\)?\s*"
            r"(<=|>=|<|>|below|less than|above|greater than)\s*(\d+(?:[\.,]\d+)?)", lower):
        conditions.append({
            "metric": "rsi",
            "timeframe": _parse_timeframe(match.group(1)),
            "operator": op_map.get(match.group(2), "lt"),
            "value": float(match.group(3).replace(",", ".")),
        })

    # Price vs EMA (9/21/50/200, default 50) with optional timeframe
    ema_ctx_match = re.search(r"ema\s*(9|21|50|200)?\s*\(?\s*(15m|1h|4h)?\s*\)?", lower)
    ema_period = int(ema_ctx_match.group(1)) if ema_ctx_match and ema_ctx_match.group(1) else 50
    ema_tf = _parse_timeframe(ema_ctx_match.group(2) if ema_ctx_match else None)
    if re.search(r"price.{0,18}above.{0,10}ema\s*(9|21|50|200)?", lower) or \
       re.search(r"ema\s*(9|21|50|200)?.{0,18}below.{0,12}price", lower):
        conditions.append({"metric": "price_vs_ema", "timeframe": ema_tf, "period": ema_period, "relation": "above"})
    if re.search(r"price.{0,18}below.{0,10}ema\s*(9|21|50|200)?", lower) or \
       re.search(r"ema\s*(9|21|50|200)?.{0,18}above.{0,12}price", lower):
        conditions.append({"metric": "price_vs_ema", "timeframe": ema_tf, "period": ema_period, "relation": "below"})

    # MACD with optional timeframe -- the lookahead excludes "MACD histogram(...)"
    # (the macd_hist metric below), which also contains the substring "macd"
    # but is a different metric and must not also be parsed as categorical macd.
    macd_match = re.search(
        r"macd(?!\s*(?:histogram|hist))\s*\(?\s*(15m|1h|4h)?\s*\)?", lower)
    if macd_match:
        macd_tf = _parse_timeframe(macd_match.group(1))
        if re.search(r"(bull|green|positive)", lower):
            conditions.append({"metric": "macd", "timeframe": macd_tf, "relation": "bullish"})
        elif re.search(r"(bear|red|negative)", lower):
            conditions.append({"metric": "macd", "timeframe": macd_tf, "relation": "bearish"})

    if re.search(r"golden cross", lower):
        conditions.append({"metric": "ema_cross", "timeframe": "4h", "relation": "golden_cross"})
    if re.search(r"death cross", lower):
        conditions.append({"metric": "ema_cross", "timeframe": "4h", "relation": "death_cross"})

    # ADX with optional timeframe (numeric threshold)
    for match in re.finditer(
            r"adx\s*\(?\s*(15m|1h|4h)?\s*\)?\s*"
            r"(<=|>=|<|>|below|less than|above|greater than)\s*(\d+(?:[\.,]\d+)?)", lower):
        conditions.append({
            "metric": "adx",
            "timeframe": _parse_timeframe(match.group(1)),
            "operator": op_map.get(match.group(2), "lt"),
            "value": float(match.group(3).replace(",", ".")),
        })

    # Volume ratio with optional timeframe (numeric threshold)
    for match in re.finditer(
            r"(?:volume|vol)\w*\s*\(?\s*(15m|1h|4h)?\s*\)?\s*"
            r"(<=|>=|<|>|below|less than|above|greater than)\s*(\d+(?:[\.,]\d+)?)", lower):
        conditions.append({
            "metric": "volume_ratio",
            "timeframe": _parse_timeframe(match.group(1)),
            "operator": op_map.get(match.group(2), "lt"),
            "value": float(match.group(3).replace(",", ".")),
        })

    # Stochastic %K with optional timeframe (numeric threshold)
    for match in re.finditer(
            r"stoch\w*\s*(?:%?\s*k)?\s*\(?\s*(15m|1h|4h)?\s*\)?\s*"
            r"(<=|>=|<|>|below|less than|above|greater than)\s*(\d+(?:[\.,]\d+)?)", lower):
        conditions.append({
            "metric": "stochastic_k",
            "timeframe": _parse_timeframe(match.group(1)),
            "operator": op_map.get(match.group(2), "lt"),
            "value": float(match.group(3).replace(",", ".")),
        })

    # Bollinger %B with optional timeframe (numeric threshold)
    for match in re.finditer(
            r"(?:%\s*b|bb\s*%?\s*b)\s*\(?\s*(15m|1h|4h)?\s*\)?\s*"
            r"(<=|>=|<|>|below|less than|above|greater than)\s*(\d+(?:[\.,]\d+)?)", lower):
        conditions.append({
            "metric": "bb_pct",
            "timeframe": _parse_timeframe(match.group(1)),
            "operator": op_map.get(match.group(2), "lt"),
            "value": float(match.group(3).replace(",", ".")),
        })

    # MACD histogram with optional timeframe (numeric threshold)
    for match in re.finditer(
            r"(?:macd\s*)?(?:histogram|hist)\s*\(?\s*(15m|1h|4h)?\s*\)?\s*"
            r"(<=|>=|<|>|below|less than|above|greater than)\s*(-?\d+(?:[\.,]\d+)?)", lower):
        conditions.append({
            "metric": "macd_hist",
            "timeframe": _parse_timeframe(match.group(1)),
            "operator": op_map.get(match.group(2), "lt"),
            "value": float(match.group(3).replace(",", ".")),
        })

    # Bollinger signal with optional timeframe (categorical)
    bb_sig_match = re.search(
        r"bollinger\w*\s*\(?\s*(15m|1h|4h)?\s*\)?\s*"
        r"(squeeze|at\s+upper\s+band|at\s+lower\s+band)", lower)
    if bb_sig_match:
        bb_tf = _parse_timeframe(bb_sig_match.group(1))
        word = bb_sig_match.group(2)
        if "squeeze" in word:
            conditions.append({"metric": "bb_signal", "timeframe": bb_tf, "relation": "squeeze"})
        elif "lower" in word:
            conditions.append({"metric": "bb_signal", "timeframe": bb_tf, "relation": "at_lower_band"})
        elif "upper" in word:
            conditions.append({"metric": "bb_signal", "timeframe": bb_tf, "relation": "at_upper_band"})

    # Stochastic signal with optional timeframe (categorical)
    stoch_sig_match = re.search(
        r"stoch\w*\s*\(?\s*(15m|1h|4h)?\s*\)?\s*"
        r"(oversold|overbought|bullish\s+cross|bearish\s+cross)", lower)
    if stoch_sig_match:
        stoch_tf = _parse_timeframe(stoch_sig_match.group(1))
        word = stoch_sig_match.group(2)
        if "oversold" in word:
            conditions.append({"metric": "stochastic_signal", "timeframe": stoch_tf, "relation": "oversold"})
        elif "overbought" in word:
            conditions.append({"metric": "stochastic_signal", "timeframe": stoch_tf, "relation": "overbought"})
        elif "bullish" in word:
            conditions.append({"metric": "stochastic_signal", "timeframe": stoch_tf, "relation": "bullish_cross"})
        elif "bearish" in word:
            conditions.append({"metric": "stochastic_signal", "timeframe": stoch_tf, "relation": "bearish_cross"})

    # RSI divergence with optional timeframe (categorical)
    rsi_div_match = re.search(
        r"rsi\s*divergence\w*\s*\(?\s*(15m|1h|4h)?\s*\)?\s*"
        r"(bullish|bull|bearish|bear)", lower)
    if rsi_div_match:
        rsi_div_tf = _parse_timeframe(rsi_div_match.group(1))
        word = rsi_div_match.group(2)
        if word.startswith("bull"):
            conditions.append({"metric": "rsi_divergence", "timeframe": rsi_div_tf, "relation": "bullish_divergence"})
        else:
            conditions.append({"metric": "rsi_divergence", "timeframe": rsi_div_tf, "relation": "bearish_divergence"})

    leverage = None
    lev_match = re.search(r"(?:leverage\D{0,8})?(\d+(?:[\.,]\d+)?)\s*x", lower)
    if not lev_match:
        lev_match = re.search(r"leverage\D{0,10}(\d+(?:[\.,]\d+)?)", lower)
    if lev_match:
        leverage = max(1.0, min(10.0, float(lev_match.group(1).replace(",", "."))))

    stop_loss_pct = _extract_percent(lower, ("stop", "sl"))
    take_profit_pct = _extract_percent(lower, ("take", "tp", "profit"))

    symbols = _parse_symbol_scope(text)
    expires_at = _parse_expiry(lower)
    max_positions = _parse_max_positions(lower)
    allowed_regimes = _parse_allowed_regimes(lower, action)
    max_hold_hours = _parse_max_hold_hours(lower)
    expected_r = _parse_expected_r(lower)
    entry_note = _parse_labeled_note(text, r"entry")
    structural_stop_note = _parse_labeled_note(
        text, r"structural\s+stop")
    invalidation_note = _parse_labeled_note(
        text, r"invalidation|invalidat\w*")
    edge_contract = _build_edge_contract(
        entry_note, structural_stop_note, invalidation_note,
        symbols, allowed_regimes, max_hold_hours, expected_r)

    message = "Strategy recognized—Flash sent it to the historical backtest."
    if conditions and edge_contract["missing"]:
        message = ("Flash recognized the rules, but the strategy contract is incomplete: missing "
                   f"{', '.join(edge_contract['missing'])}. It will be backtested, "
                   "but can only produce signals without a complete contract.")
    if not conditions:
        message = ("Flash saved the strategy as a note. Add RSI, EMA50, MACD, "
                   "or a cross for automatic execution.")

    return {
        "status": "draft",
        "raw": text,
        "action": action,
        "conditions": conditions,
        "symbols": symbols,                # empty = all tracked symbols
        "expires_at": expires_at,
        "max_positions": max_positions,
        "requested_leverage": leverage,
        "stop_loss_pct": stop_loss_pct,
        "take_profit_pct": take_profit_pct,
        "allowed_regimes": allowed_regimes,
        "max_hold_hours": max_hold_hours,
        "expected_r": expected_r,
        "entry_note": entry_note,
        "structural_stop_note": structural_stop_note,
        "invalidation_note": invalidation_note,
        "edge_contract": edge_contract,
        "message": message,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "last_checked": None,
        "last_match": None,
        "matched_symbols": [],
        "backtest": None,
        "parser": "flash-v3",
    }
