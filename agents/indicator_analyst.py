import pandas as pd
import numpy as np
from agents.base_agent import BaseAgent
from loguru import logger


class IndicatorAnalystAgent(BaseAgent):
    """
    Computes RSI, MACD, Bollinger Bands, ATR, Stochastic.
    Returns composite signal score and raw indicator values for each timeframe.
    """
    def __init__(self):
        super().__init__("IndicatorAnalyst")

    def analyze(self, df: pd.DataFrame) -> dict:
        if df is None or len(df) < 26:
            return self._neutral("Insufficient data")

        close = df['close']
        high  = df['high']
        low   = df['low']

        # --- RSI(14) ---
        delta = close.diff()
        gain  = delta.where(delta > 0, 0.0).rolling(14).mean()
        loss  = (-delta.where(delta < 0, 0.0)).rolling(14).mean()
        rs    = gain / loss.replace(0, np.nan)
        rsi   = (100 - 100 / (1 + rs)).fillna(50)
        rsi_val = float(rsi.iloc[-1])

        rsi_score = 0.0
        rsi_signal = "neutral"
        if rsi_val < 30:
            rsi_score = 0.8
            rsi_signal = "oversold"
        elif rsi_val < 40:
            rsi_score = 0.3
            rsi_signal = "near_oversold"
        elif rsi_val > 70:
            rsi_score = -0.8
            rsi_signal = "overbought"
        elif rsi_val > 60:
            rsi_score = -0.3
            rsi_signal = "near_overbought"

        # RSI divergence check (price makes higher high but RSI lower high → bearish div)
        rsi_div = "none"
        if len(close) >= 10:
            price_trend = float(close.iloc[-1]) - float(close.iloc[-10])
            rsi_trend   = float(rsi.iloc[-1]) - float(rsi.iloc[-10])
            if price_trend > 0 and rsi_trend < -3:
                rsi_div = "bearish_divergence"
                rsi_score -= 0.3
            elif price_trend < 0 and rsi_trend > 3:
                rsi_div = "bullish_divergence"
                rsi_score += 0.3

        # --- MACD(12,26,9) ---
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        macd_line   = ema12 - ema26
        signal_line = macd_line.ewm(span=9, adjust=False).mean()
        histogram   = macd_line - signal_line

        macd_val    = float(macd_line.iloc[-1])
        signal_val  = float(signal_line.iloc[-1])
        hist_val    = float(histogram.iloc[-1])
        prev_hist   = float(histogram.iloc[-2])

        macd_score  = 0.0
        macd_signal = "neutral"
        if macd_val > signal_val:
            macd_score  += 0.4
            macd_signal  = "bullish"
        else:
            macd_score  -= 0.4
            macd_signal  = "bearish"

        # Histogram momentum (growing bars = strengthening momentum)
        if hist_val > 0 and hist_val > prev_hist:
            macd_score += 0.2
        elif hist_val < 0 and hist_val < prev_hist:
            macd_score -= 0.2

        # MACD zero-line cross
        prev_macd = float(macd_line.iloc[-2])
        if prev_macd < 0 and macd_val > 0:
            macd_score += 0.4
            macd_signal = "zero_cross_up"
        elif prev_macd > 0 and macd_val < 0:
            macd_score -= 0.4
            macd_signal = "zero_cross_down"

        # --- Bollinger Bands(20, 2) ---
        bb_mid   = close.rolling(20).mean()
        bb_std   = close.rolling(20).std()
        bb_upper = bb_mid + 2 * bb_std
        bb_lower = bb_mid - 2 * bb_std

        last_close = float(close.iloc[-1])
        bb_upper_val = float(bb_upper.iloc[-1])
        bb_lower_val = float(bb_lower.iloc[-1])
        bb_mid_val   = float(bb_mid.iloc[-1])
        bb_width     = (bb_upper_val - bb_lower_val) / bb_mid_val if bb_mid_val > 0 else 0

        # %B position: 0=at lower band, 1=at upper band
        bb_range = bb_upper_val - bb_lower_val
        bb_pct   = (last_close - bb_lower_val) / bb_range if bb_range > 0 else 0.5

        bb_score  = 0.0
        bb_signal = "neutral"
        if last_close <= bb_lower_val:
            bb_score  = 0.6     # price at/below lower band → potential bounce
            bb_signal = "at_lower_band"
        elif last_close >= bb_upper_val:
            bb_score  = -0.6
            bb_signal = "at_upper_band"
        elif bb_width < 0.02:   # squeeze — breakout imminent
            bb_signal = "squeeze"

        # --- ATR(14) — for stop-loss calculation (not a directional signal) ---
        tr = pd.concat([
            high - low,
            (high - close.shift()).abs(),
            (low - close.shift()).abs()
        ], axis=1).max(axis=1)
        atr = tr.rolling(14).mean()
        atr_val = float(atr.iloc[-1])

        # --- Stochastic(14, 3) ---
        lowest_low   = low.rolling(14).min()
        highest_high = high.rolling(14).max()
        stoch_k      = 100 * (close - lowest_low) / (highest_high - lowest_low + 1e-9)
        stoch_d      = stoch_k.rolling(3).mean()

        k_val = float(stoch_k.iloc[-1])
        d_val = float(stoch_d.iloc[-1])

        stoch_score  = 0.0
        stoch_signal = "neutral"
        if k_val < 20 and d_val < 20:
            stoch_score  = 0.5
            stoch_signal = "oversold"
        elif k_val > 80 and d_val > 80:
            stoch_score  = -0.5
            stoch_signal = "overbought"

        # Stoch crossover
        prev_k = float(stoch_k.iloc[-2])
        prev_d = float(stoch_d.iloc[-2])
        if prev_k < prev_d and k_val > d_val and k_val < 50:
            stoch_score += 0.3
            stoch_signal = "bullish_cross"
        elif prev_k > prev_d and k_val < d_val and k_val > 50:
            stoch_score -= 0.3
            stoch_signal = "bearish_cross"

        # --- Composite Score ---
        score = (rsi_score  * 0.30 +
                 macd_score * 0.35 +
                 bb_score   * 0.20 +
                 stoch_score* 0.15)
        score = max(-1.0, min(1.0, score))

        signal = "neutral"
        if score > 0.25:
            signal = "bullish"
        elif score < -0.25:
            signal = "bearish"

        return {
            "score": round(score, 4),
            "signal": signal,
            "rsi": round(rsi_val, 2),
            "rsi_signal": rsi_signal,
            "rsi_divergence": rsi_div,
            "macd": {
                "macd": round(macd_val, 6),
                "signal": round(signal_val, 6),
                "histogram": round(hist_val, 6),
                "signal_label": macd_signal,
            },
            "bollinger": {
                "upper": round(bb_upper_val, 4),
                "mid": round(bb_mid_val, 4),
                "lower": round(bb_lower_val, 4),
                "width": round(bb_width, 4),
                "pct_b": round(bb_pct, 4),
                "signal": bb_signal,
            },
            "stochastic": {
                "k": round(k_val, 2),
                "d": round(d_val, 2),
                "signal": stoch_signal,
            },
            "atr": round(atr_val, 6),
        }

    def _neutral(self, reason=""):
        return {
            "score": 0, "signal": "neutral", "reason": reason,
            "rsi": 50, "rsi_signal": "neutral", "rsi_divergence": "none",
            "macd": {"macd": 0, "signal": 0, "histogram": 0, "signal_label": "neutral"},
            "bollinger": {"upper": 0, "mid": 0, "lower": 0, "width": 0, "pct_b": 0.5, "signal": "neutral"},
            "stochastic": {"k": 50, "d": 50, "signal": "neutral"},
            "atr": 0,
        }
