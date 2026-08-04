"""
Playbook Engine — the decision core: Regime (4h) → Setup (1h) → Trigger (15m).

Instead of averaging contradictory indicator votes (which cancels to noise),
each layer is a GATE:
- the 4h regime decides WHICH playbooks are allowed at all;
- a 1h setup is an explicit checklist with a quality score and a structural
  stop anchor;
- a 15m trigger times the entry on the last CLOSED candle.

A trade happens only when all three gates pass, the structural stop is sane
(≤ 2.5×ATR), the symbol is not on cooldown, and news does not veto it.
Every HOLD carries a machine-readable reason for the decision journal.
"""
from datetime import datetime

import numpy as np
import pandas as pd
from loguru import logger


class PlaybookEngine:
    # Regime (4h)
    ADX_TREND_MIN    = 22
    ADX_RANGE_MAX    = 20
    ATR_CHOP_PCTILE  = 15     # ATR%-rank below this → chop, no trading
    ATR_BREAKOUT_MIN = 40     # breakouts need expanding volatility
    RANGE_LOOKBACK   = 40
    RANGE_BREAK_BUFFER_ATR = 0.15
    RANGE_MIN_ATR    = 3.0    # range height must be ≥ 3×ATR to be tradeable
    # Setup (1h)
    SETUP_QUALITY_GATE = 0.6
    MAX_STOP_ATR       = 2.5  # structural stop farther than this = bad setup
    STOP_BUFFER_ATR    = 0.25
    # Trigger (15m)
    TRIGGER_LOOKBACK = 6
    # Re-entry
    COOLDOWN_MINUTES = 60
    # Self-honesty: current-version stats first reduce size, then disable only
    # after a larger, clearly broken sample.
    SIZE_REDUCE_MIN_TRADES = 30
    SIZE_REDUCE_PF_BELOW   = 1.0
    DISABLE_MIN_TRADES     = 50
    DISABLE_PF_BELOW       = 0.7
    REDUCED_RISK_MULTIPLIER = 0.5

    # ── Indicator helpers (self-contained, closed candles in, floats out) ──
    @staticmethod
    def _ema(series: pd.Series, span: int) -> pd.Series:
        return series.ewm(span=span, adjust=False).mean()

    @staticmethod
    def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
        tr = pd.concat([
            df['high'] - df['low'],
            (df['high'] - df['close'].shift()).abs(),
            (df['low'] - df['close'].shift()).abs(),
        ], axis=1).max(axis=1)
        return tr.ewm(alpha=1 / n, adjust=False).mean()

    @staticmethod
    def _rsi(close: pd.Series, n: int = 14) -> float:
        delta = close.diff()
        gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
        loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = 100 - 100 / (1 + rs)
        return float(rsi.fillna(50).iloc[-1])

    @classmethod
    def _adx(cls, df: pd.DataFrame, n: int = 14) -> float:
        high, low = df['high'], df['low']
        up = high.diff()
        down = -low.diff()
        plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
        minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
        atr = cls._atr(df, n)
        plus_di = 100 * plus_dm.ewm(alpha=1 / n, adjust=False).mean() / atr.replace(0, np.nan)
        minus_di = 100 * minus_dm.ewm(alpha=1 / n, adjust=False).mean() / atr.replace(0, np.nan)
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
        adx = dx.ewm(alpha=1 / n, adjust=False).mean()
        return float(adx.fillna(0).iloc[-1])

    # ── Layer 1: Regime (4h) ──
    def detect_regime(self, df4: pd.DataFrame) -> dict:
        if df4 is None or len(df4) < 60:
            return {"regime": "chop", "reason": "insufficient_data", "quality": 0.0}

        close = df4['close']
        last = float(close.iloc[-1])
        ema21 = float(self._ema(close, 21).iloc[-1])
        ema50_s = self._ema(close, 50)
        ema50 = float(ema50_s.iloc[-1])
        ema200 = float(self._ema(close, 200).iloc[-1])
        slope50 = ema50 - float(ema50_s.iloc[-6])
        adx = self._adx(df4)

        atr_s = self._atr(df4)
        atr_pct = (atr_s / close).dropna()
        window = atr_pct.tail(100)
        atr_rank = float((window <= atr_pct.iloc[-1]).mean() * 100) if len(window) else 50.0

        base = {
            "adx": round(adx, 1),
            "atr_rank": round(atr_rank, 1),
            "ema21": round(ema21, 6), "ema50": round(ema50, 6), "ema200": round(ema200, 6),
        }

        if atr_rank < self.ATR_CHOP_PCTILE:
            return {**base, "regime": "chop", "reason": "volatility_dead", "quality": 0.0}

        if adx > self.ADX_TREND_MIN and ema21 > ema50 and last > ema50 and slope50 > 0:
            quality = 0.5 + (0.25 if ema50 > ema200 else 0) + (0.25 if adx > 28 else 0)
            return {**base, "regime": "trend_up", "quality": round(quality, 2)}

        if adx > self.ADX_TREND_MIN and ema21 < ema50 and last < ema50 and slope50 < 0:
            quality = 0.5 + (0.25 if ema50 < ema200 else 0) + (0.25 if adx > 28 else 0)
            return {**base, "regime": "trend_down", "quality": round(quality, 2)}

        if adx < self.ADX_RANGE_MAX:
            range_window = df4.tail(self.RANGE_LOOKBACK)
            prior_range = range_window.iloc[:-1] if len(range_window) > 1 else range_window
            r_high = float(range_window['high'].max())
            r_low = float(range_window['low'].min())
            r_high_prev = float(prior_range['high'].max())
            r_low_prev = float(prior_range['low'].min())
            atr_last = float(atr_s.iloc[-1])
            if atr_last > 0 and (r_high - r_low) >= self.RANGE_MIN_ATR * atr_last:
                return {**base, "regime": "range", "quality": 0.6,
                        "range_high": round(r_high, 6), "range_low": round(r_low, 6),
                        "range_high_prev": round(r_high_prev, 6),
                        "range_low_prev": round(r_low_prev, 6)}
            return {**base, "regime": "chop", "reason": "range_too_flat", "quality": 0.0}

        return {**base, "regime": "chop", "reason": "no_clear_structure", "quality": 0.0}

    # ── Layer 2: Setups (1h) ──
    def _checklist_result(self, playbook: str, direction: str, checklist: list,
                          required: list, stop_anchor: float) -> dict | None:
        """Gate: all required items must pass and overall quality ≥ 0.6."""
        if not all(passed for name, passed in checklist if name in required):
            return None
        quality = sum(1 for _, passed in checklist if passed) / len(checklist)
        if quality < self.SETUP_QUALITY_GATE:
            return None
        return {
            "playbook": playbook,
            "direction": direction,
            "quality": round(quality, 2),
            "stop_anchor": round(stop_anchor, 6),
            "checklist": [{"item": name, "passed": bool(passed)} for name, passed in checklist],
        }

    def _setup_trend_pullback(self, df1: pd.DataFrame, direction: str) -> dict | None:
        close, high, low, vol = df1['close'], df1['high'], df1['low'], df1['volume']
        last = float(close.iloc[-1])
        ema21 = float(self._ema(close, 21).iloc[-1])
        ema50 = float(self._ema(close, 50).iloc[-1])
        rsi = self._rsi(close)
        vol_declining = float(vol.tail(3).mean()) < float(vol.tail(20).mean())

        if direction == "buy":
            zone_hi, zone_lo = ema21 * 1.005, ema50 * 0.995
            touched = float(low.tail(3).min()) <= zone_hi and last >= zone_lo
            holds_structure = last > zone_lo
            healthy_rsi = 35 <= rsi <= 55
            trend_intact = last > float(close.iloc[-20])
            stop_anchor = float(low.tail(10).min())
        else:
            zone_lo, zone_hi = ema21 * 0.995, ema50 * 1.005
            touched = float(high.tail(3).max()) >= zone_lo and last <= zone_hi
            holds_structure = last < zone_hi
            healthy_rsi = 45 <= rsi <= 65
            trend_intact = last < float(close.iloc[-20])
            stop_anchor = float(high.tail(10).max())

        checklist = [
            ("pullback_to_ema_zone", touched),
            ("holds_ema50_structure", holds_structure),
            ("healthy_rsi", healthy_rsi),
            ("volume_declining_on_pullback", vol_declining),
            ("trend_intact_20bars", trend_intact),
        ]
        return self._checklist_result(
            "trend_pullback", direction, checklist,
            required=["pullback_to_ema_zone", "holds_ema50_structure"],
            stop_anchor=stop_anchor,
        )

    def _setup_breakout(self, df1: pd.DataFrame, direction: str, atr_rank: float) -> dict | None:
        if atr_rank < self.ATR_BREAKOUT_MIN:
            return None
        close, high, low, vol = df1['close'], df1['high'], df1['low'], df1['volume']
        last = float(close.iloc[-1])
        ema21 = float(self._ema(close, 21).iloc[-1])
        atr_s = self._atr(df1)
        atr_last = float(atr_s.iloc[-1])
        atr_rising = atr_last > float(atr_s.iloc[-6])
        vol_confirm = float(vol.iloc[-1]) >= 1.5 * float(vol.tail(20).mean())

        if direction == "buy":
            level = float(high.iloc[-21:-1].max())
            broke = last > level
            not_extended = (last - ema21) <= 2.5 * atr_last
            stop_anchor = level - 0.5 * atr_last
        else:
            level = float(low.iloc[-21:-1].min())
            broke = last < level
            not_extended = (ema21 - last) <= 2.5 * atr_last
            stop_anchor = level + 0.5 * atr_last

        checklist = [
            ("closed_beyond_20bar_level", broke),
            ("volume_1_5x", vol_confirm),
            ("atr_expanding", atr_rising),
            ("not_overextended", not_extended),
        ]
        return self._checklist_result(
            "breakout_continuation", direction, checklist,
            required=["closed_beyond_20bar_level", "not_overextended"],
            stop_anchor=stop_anchor,
        )

    def _setup_range_breakout(self, df1: pd.DataFrame, regime: dict, direction: str) -> dict | None:
        close, high, low, vol = df1['close'], df1['high'], df1['low'], df1['volume']
        last = float(close.iloc[-1])
        r_high = regime.get("range_high_prev") or regime.get("range_high")
        r_low = regime.get("range_low_prev") or regime.get("range_low")
        if not r_high or not r_low or r_high <= r_low:
            return None

        atr_s = self._atr(df1)
        atr_last = float(atr_s.iloc[-1])
        if atr_last <= 0:
            return None
        ema21 = float(self._ema(close, 21).iloc[-1])
        atr_rising = atr_last > float(atr_s.iloc[-6])
        vol_confirm = float(vol.iloc[-1]) >= 1.2 * float(vol.tail(20).mean())
        breakout_confirmed = vol_confirm or atr_rising
        buffer = self.RANGE_BREAK_BUFFER_ATR * atr_last

        if direction == "buy":
            closed_beyond = last > r_high + buffer
            retest_holds = float(low.tail(3).min()) <= r_high + 0.5 * atr_last and last > r_high
            not_extended = (last - max(ema21, r_high)) <= 2.2 * atr_last
            stop_anchor = r_high - 0.5 * atr_last
        else:
            closed_beyond = last < r_low - buffer
            retest_holds = float(high.tail(3).max()) >= r_low - 0.5 * atr_last and last < r_low
            not_extended = (min(ema21, r_low) - last) <= 2.2 * atr_last
            stop_anchor = r_low + 0.5 * atr_last

        checklist = [
            ("closed_beyond_range", closed_beyond),
            ("retest_or_hold_of_range_edge", retest_holds),
            ("volume_or_atr_expansion", breakout_confirmed),
            ("not_overextended", not_extended),
        ]
        return self._checklist_result(
            "range_breakout", direction, checklist,
            required=["closed_beyond_range", "volume_or_atr_expansion", "not_overextended"],
            stop_anchor=stop_anchor,
        )

    def _setup_range_fade(self, df1: pd.DataFrame, regime: dict, direction: str) -> dict | None:
        close, high, low = df1['close'], df1['high'], df1['low']
        last = float(close.iloc[-1])
        r_high, r_low = regime.get("range_high"), regime.get("range_low")
        if not r_high or not r_low or r_high <= r_low:
            return None
        height = r_high - r_low
        rsi = self._rsi(close)

        o, c = float(df1['open'].iloc[-1]), last
        h, l = float(high.iloc[-1]), float(low.iloc[-1])
        bar_range = max(h - l, 1e-12)
        body = abs(c - o)

        if direction == "buy":
            at_edge = last <= r_low + 0.15 * height
            rsi_extreme = rsi < 35
            rejection = (c > o) and ((min(o, c) - l) >= max(body, 0.4 * bar_range))
            stop_anchor = r_low
        else:
            at_edge = last >= r_high - 0.15 * height
            rsi_extreme = rsi > 65
            rejection = (c < o) and ((h - max(o, c)) >= max(body, 0.4 * bar_range))
            stop_anchor = r_high

        checklist = [
            ("price_at_range_edge", at_edge),
            ("rsi_extreme", rsi_extreme),
            ("rejection_candle_1h", rejection),
        ]
        return self._checklist_result(
            "range_fade", direction, checklist,
            required=["price_at_range_edge"],
            stop_anchor=stop_anchor,
        )

    @staticmethod
    def _best_setup(*setups: dict | None) -> dict | None:
        candidates = [s for s in setups if s]
        if not candidates:
            return None
        priority = {
            "trend_pullback": 3,
            "range_fade": 3,
            "range_breakout": 2,
            "breakout_continuation": 1,
        }
        return max(
            candidates,
            key=lambda s: (s.get("quality", 0), priority.get(s.get("playbook"), 0)),
        )

    def find_setup(self, regime: dict, df1: pd.DataFrame) -> dict | None:
        if df1 is None or len(df1) < 60:
            return None
        kind = regime.get("regime")
        if kind == "trend_up":
            return self._best_setup(
                self._setup_trend_pullback(df1, "buy"),
                self._setup_breakout(df1, "buy", regime.get("atr_rank", 50)),
            )
        if kind == "trend_down":
            return self._best_setup(
                self._setup_trend_pullback(df1, "sell"),
                self._setup_breakout(df1, "sell", regime.get("atr_rank", 50)),
            )
        if kind == "range":
            return self._best_setup(
                self._setup_range_fade(df1, regime, "buy"),
                self._setup_range_fade(df1, regime, "sell"),
                self._setup_range_breakout(df1, regime, "buy"),
                self._setup_range_breakout(df1, regime, "sell"),
            )
        return None

    # ── Layer 3: Trigger (15m, last closed candle) ──
    def check_trigger(self, df15: pd.DataFrame, direction: str) -> dict | None:
        if df15 is None or len(df15) < self.TRIGGER_LOOKBACK + 2:
            return None
        o = float(df15['open'].iloc[-1]);  c = float(df15['close'].iloc[-1])
        h = float(df15['high'].iloc[-1]);  l = float(df15['low'].iloc[-1])
        prev_o = float(df15['open'].iloc[-2]); prev_c = float(df15['close'].iloc[-2])
        bar_range = max(h - l, 1e-12)
        body = abs(c - o)

        if direction == "buy":
            structure_break = c > float(df15['high'].iloc[-(self.TRIGGER_LOOKBACK + 1):-1].max())
            engulfing = c > o and prev_c < prev_o and c >= prev_o and o <= prev_c
            # A rejection wick must actually SWEEP below recent lows and get bought back
            swept = l < float(df15['low'].iloc[-4:-1].min())
            rejection = swept and (min(o, c) - l) >= 2 * body and c >= l + 0.6 * bar_range
        else:
            structure_break = c < float(df15['low'].iloc[-(self.TRIGGER_LOOKBACK + 1):-1].min())
            engulfing = c < o and prev_c > prev_o and c <= prev_o and o >= prev_c
            swept = h > float(df15['high'].iloc[-4:-1].max())
            rejection = swept and (h - max(o, c)) >= 2 * body and c <= h - 0.6 * bar_range

        for label, hit in (("structure_break", structure_break),
                           ("engulfing", engulfing),
                           ("rejection_wick", rejection)):
            if hit:
                return {"type": label, "close": round(c, 6)}
        return None

    # ── Cooldown ──
    def on_cooldown(self, symbol: str, closed_trades: list) -> bool:
        now = datetime.now()
        for trade in reversed(closed_trades or []):
            if trade.get("symbol") != symbol:
                continue
            try:
                closed_at = datetime.strptime(trade["closed_at"], "%Y-%m-%d %H:%M:%S")
            except (KeyError, ValueError):
                continue
            return (now - closed_at).total_seconds() < self.COOLDOWN_MINUTES * 60
        return False

    # ── Direction/news gates -- shared with Flash user strategies (see
    # ScannerAgent._evaluate_active_strategy), so the built-in engine's
    # structural guarantees ("never buy in a downtrend", "never ignore
    # strongly adverse news") extend to user-configured strategies too. ──
    @staticmethod
    def regime_allows_direction(regime: dict, direction: str) -> bool:
        kind = regime.get("regime")
        if kind == "chop":
            return False
        if kind == "trend_up":
            return direction == "buy"
        if kind == "trend_down":
            return direction == "sell"
        return True  # range: either direction is a legitimate mean-reversion play

    @staticmethod
    def news_vetoes(news_report: dict, direction: str) -> bool:
        if not news_report.get("available"):
            return False
        score = news_report.get("score", 0)
        return (direction == "buy" and score < -0.3) or (direction == "sell" and score > 0.3)

    # ── Full evaluation ──
    def evaluate(self, symbol: str, dfs: dict, news_report: dict,
                 closed_trades: list, playbook_stats: dict | None = None,
                 symbol_exclusions: set | None = None,
                 pending_review: set | None = None) -> dict:
        """dfs: {'15m': df, '1h': df, '4h': df} — closed candles only."""
        regime = self.detect_regime(dfs.get('4h'))
        base = {
            "symbol": symbol,
            "regime": regime,
            "setup": None,
            "trigger": None,
            "news_veto": False,
            "source": "playbook_engine",
        }

        def hold(reason: str) -> dict:
            return {**base, "action": "hold", "confidence": 0.0,
                    "composite_score": 0.0, "hold_reason": reason,
                    "scores": self._ui_scores(regime, None, None, news_report),
                    "mtf_confluence": False}

        if regime["regime"] == "chop":
            return hold(regime.get("reason", "chop"))

        setup = self.find_setup(regime, dfs.get('1h'))
        if not setup:
            return hold("no_setup")
        base["setup"] = setup
        direction = setup["direction"]

        # A playbook with ≥20 closed trades and PF < 1.0 is demoted to
        # signals-only: it still reports setups but may not trade
        risk_multiplier = 1.0
        playbook_health = None
        if playbook_stats:
            record = playbook_stats.get(setup["playbook"])
            if record:
                playbook_health = {
                    "trades": record["trades"],
                    "profit_factor": record["profit_factor"],
                }
                if record["trades"] >= self.DISABLE_MIN_TRADES \
                        and record["profit_factor"] < self.DISABLE_PF_BELOW:
                    logger.warning(f"[Engine] {setup['playbook']} disabled "
                                   f"(PF {record['profit_factor']} over {record['trades']} trades)")
                    return hold("playbook_disabled")
                if record["trades"] >= self.SIZE_REDUCE_MIN_TRADES \
                        and record["profit_factor"] < self.SIZE_REDUCE_PF_BELOW:
                    risk_multiplier = self.REDUCED_RISK_MULTIPLIER
                    logger.warning(f"[Engine] {setup['playbook']} size reduced "
                                   f"(PF {record['profit_factor']} over {record['trades']} trades)")

        # Structural stop sanity: buffer below/above the anchor, reject wide stops
        atr1 = float(self._atr(dfs['1h']).iloc[-1])
        last = float(dfs['1h']['close'].iloc[-1])
        if direction == "buy":
            stop_price = setup["stop_anchor"] - self.STOP_BUFFER_ATR * atr1
            stop_distance = last - stop_price
        else:
            stop_price = setup["stop_anchor"] + self.STOP_BUFFER_ATR * atr1
            stop_distance = stop_price - last
        if stop_distance <= 0:
            return hold("stop_on_wrong_side")
        if atr1 > 0 and stop_distance > self.MAX_STOP_ATR * atr1:
            return hold("stop_too_wide")

        trigger = self.check_trigger(dfs.get('15m'), direction)
        if not trigger:
            return hold("no_trigger")
        base["trigger"] = trigger

        if self.on_cooldown(symbol, closed_trades):
            return hold("cooldown")

        # News veto on raw sentiment, only with a live source
        if self.news_vetoes(news_report, direction):
            logger.warning(f"[Engine] News VETO on {direction.upper()} {symbol} "
                           f"(news_score={news_report.get('score', 0):.2f})")
            base["news_veto"] = True
            return hold("news_veto")

        # Everything else about this setup is a genuine, tradeable signal --
        # only an exclusion/pending review stands between here and a real
        # entry. Checked last (not earlier) so a blocked signal still carries
        # a real would_be_stop for shadow-tracking (see RavenAgent.track_shadow_entry).

        # Raven-reviewed, human-approved exclusion: this symbol/playbook pair
        # has a proven poor track record — finer-grained than the blanket
        # playbook demotion above (see utils/stats.py::exclusion_candidates)
        if symbol_exclusions and (symbol, setup["playbook"]) in symbol_exclusions:
            logger.warning(f"[Engine] {symbol}/{setup['playbook']} excluded by Raven review")
            return {**hold("symbol_playbook_excluded"),
                    "would_be_stop": round(stop_price, 6), "would_be_atr": round(atr1, 6)}

        # A review_flag proposal is still pending the user's decision --
        # stand down on this exact pair until they approve (becomes a real
        # exclusion) or reject (this check simply stops matching next cycle)
        if pending_review and (symbol, setup["playbook"]) in pending_review:
            logger.info(f"[Engine] {symbol}/{setup['playbook']} paused -- review_flag pending")
            return hold("pending_review_flag")

        confidence = setup["quality"]
        sign = 1 if direction == "buy" else -1
        logger.info(
            f"[Engine] {symbol}: {regime['regime']} → {setup['playbook']} "
            f"(q={setup['quality']}) → {trigger['type']} → {direction.upper()} | "
            f"stop {stop_price:.6f} ({stop_distance / atr1 if atr1 else 0:.1f}×ATR)"
        )
        return {
            **base,
            "action": direction,
            "confidence": round(confidence, 4),
            "composite_score": round(confidence * sign, 4),
            "hold_reason": None,
            "stop_price": round(stop_price, 6),
            "playbook": setup["playbook"],
            "playbook_health": playbook_health,
            "risk_multiplier": risk_multiplier,
            "scores": self._ui_scores(regime, setup, trigger, news_report),
            "mtf_confluence": True,
        }

    @staticmethod
    def _ui_scores(regime: dict, setup: dict | None, trigger: dict | None,
                   news_report: dict) -> dict:
        """Map the pipeline onto the UI's 4h/1h/15m score pills."""
        regime_sign = {"trend_up": 1, "trend_down": -1}.get(regime.get("regime"), 0)
        setup_sign = 0.0
        if setup:
            setup_sign = setup["quality"] * (1 if setup["direction"] == "buy" else -1)
        trigger_sign = 0.0
        if trigger and setup:
            trigger_sign = 0.8 * (1 if setup["direction"] == "buy" else -1)
        return {
            "4h": round(regime_sign * max(regime.get("quality", 0), 0.3) if regime_sign else
                        (0.3 if regime.get("regime") == "range" else 0.0), 2),
            "1h": round(setup_sign, 2),
            "15m": round(trigger_sign, 2),
            "news": round(news_report.get("score", 0) if news_report.get("available") else 0, 2),
        }
