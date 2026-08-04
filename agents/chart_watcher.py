import pandas as pd
import numpy as np
from agents.base_agent import BaseAgent
from loguru import logger


class ChartWatcherAgent(BaseAgent):
    """
    Analyses price action using EMA crossovers, volume confirmation,
    support/resistance levels and candlestick structure across timeframes.
    """
    def __init__(self):
        super().__init__("ChartWatcher")

    def analyze(self, df: pd.DataFrame) -> dict:
        if df is None or len(df) < 50:
            return self._neutral("Insufficient data")

        close = df['close']
        high  = df['high']
        low   = df['low']
        vol   = df['volume']

        # --- EMAs ---
        ema9   = close.ewm(span=9,   adjust=False).mean()
        ema21  = close.ewm(span=21,  adjust=False).mean()
        ema50  = close.ewm(span=50,  adjust=False).mean()
        ema200 = close.ewm(span=200, adjust=False).mean()

        last_close = float(close.iloc[-1])
        e9, e21, e50, e200 = (float(ema9.iloc[-1]), float(ema21.iloc[-1]),
                               float(ema50.iloc[-1]), float(ema200.iloc[-1]))

        # --- EMA structure score ---
        ema_score = 0
        if e9 > e21:   ema_score += 0.25
        if e21 > e50:  ema_score += 0.25
        if e50 > e200: ema_score += 0.25
        if last_close > e9: ema_score += 0.25
        ema_score = ema_score * 2 - 1  # scale to [-1, 1]

        # --- Golden / Death cross (EMA50 vs EMA200) ---
        prev_e50  = float(ema50.iloc[-2])
        prev_e200 = float(ema200.iloc[-2])
        cross_signal = 0
        cross_label  = "none"
        if prev_e50 < prev_e200 and e50 > e200:
            cross_signal = 1.0
            cross_label  = "golden_cross"
            logger.info(f"Golden Cross detected!")
        elif prev_e50 > prev_e200 and e50 < e200:
            cross_signal = -1.0
            cross_label  = "death_cross"
            logger.info(f"Death Cross detected!")

        # --- Volume confirmation ---
        avg_vol   = float(vol.iloc[-20:].mean())
        last_vol  = float(vol.iloc[-1])
        vol_ratio = last_vol / avg_vol if avg_vol > 0 else 1.0
        vol_score = 0.3 if vol_ratio > 1.5 else (-0.1 if vol_ratio < 0.7 else 0.0)

        # --- Support / Resistance ---
        recent_high = float(high.iloc[-20:].max())
        recent_low  = float(low.iloc[-20:].min())
        price_range = recent_high - recent_low
        if price_range > 0:
            sr_position = (last_close - recent_low) / price_range  # 0=at support, 1=at resistance
        else:
            sr_position = 0.5

        sr_score = 0.0
        if sr_position > 0.85:  # near resistance — bearish
            sr_score = -0.3
        elif sr_position < 0.15:  # near support — bullish
            sr_score = 0.3

        # --- Breakout detection ---
        breakout_score = 0.0
        breakout_label = "none"
        lookback_high = float(high.iloc[-21:-1].max())
        lookback_low  = float(low.iloc[-21:-1].min())
        if last_close > lookback_high * 1.005:
            breakout_score = 0.6
            breakout_label = "bullish_breakout"
        elif last_close < lookback_low * 0.995:
            breakout_score = -0.6
            breakout_label = "bearish_breakout"

        # --- Final score composition ---
        score = (ema_score * 0.4 +
                 vol_score * 0.2 +
                 sr_score * 0.15 +
                 breakout_score * 0.15 +
                 cross_signal * 0.1)
        score = max(-1.0, min(1.0, score))

        trend = "bullish" if score > 0.2 else ("bearish" if score < -0.2 else "neutral")

        return {
            "trend": trend,
            "score": round(score, 4),
            "ema": {
                "ema9": round(e9, 4), "ema21": round(e21, 4),
                "ema50": round(e50, 4), "ema200": round(e200, 4),
            },
            "cross": cross_label,
            "breakout": breakout_label,
            "volume_ratio": round(vol_ratio, 2),
            "sr_position": round(sr_position, 2),
            "support": round(recent_low, 4),
            "resistance": round(recent_high, 4),
            "price": round(last_close, 4),
        }

    def _neutral(self, reason=""):
        return {"trend": "neutral", "score": 0, "reason": reason,
                "ema": {}, "cross": "none", "breakout": "none",
                "volume_ratio": 1.0, "sr_position": 0.5,
                "support": 0, "resistance": 0, "price": 0}
