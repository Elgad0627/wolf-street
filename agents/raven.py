"""
RAVEN—the desk's research agent.

Never trades, never silently changes live parameters. Runs math-only
analysis once per day (UTC) and puts its findings in front of the user as
proposals requiring explicit approval:
- coin x playbook profiling -> symbol/playbook exclusion candidates
- loss-pattern mining
- rolling PF / live-vs-backtest divergence (decay detection)
- daily regime snapshot per symbol

Works with zero LLM dependency. P6/P7 add walk-forward hypothesis search and
LLM-assisted idea generation on top, without changing this contract: every
proposal still requires human approval, and nothing here ever trades.
"""
import json
import os
import threading
import time
from datetime import datetime, timedelta, timezone

from loguru import logger

from utils.data_manager import SYMBOLS
from utils.stats import coin_playbook_stats, exclusion_candidates
from utils.mistake_mining import mine_loss_patterns
from utils.post_trade import summarize_post_trade
from utils.strategy_version import current_strategy_version, versioned_trades
from utils.drift import rolling_playbook_pf, live_vs_backtest_divergence
from utils.hypothesis_search import HypothesisSearch, conditions_fingerprint
from utils import strategy_rules
from utils.loss_streak import (
    consecutive_losses_by_pair,
    build_desk_loss_review,
    REVIEW_FLAG_MIN_STREAK,
)
from utils import costs
from agents.risk_manager import RiskManagerAgent


class RavenAgent:
    EXCLUSION_MIN_TRADES = 15
    EXCLUSION_PF_BELOW = 0.8
    HYPOTHESIS_CANDIDATES_PER_DAY = 6
    HYPOTHESIS_DEDUP_DAYS = 14
    REVIEW_FLAG_MIN_STREAK = REVIEW_FLAG_MIN_STREAK
    # Shadow-tracking excluded pairs -- much higher bar than review_flag since
    # this REVERSES a proven-bad judgment, not just flags a new one
    SHADOW_MIN_TRADES = 10
    SHADOW_PF_ABOVE = 1.0
    SHADOW_TIME_STOP_SEC = 4 * 3600     # mirrors ScannerAgent.TIME_STOP_SEC
    SHADOW_TIME_STOP_MIN_R = 0.5        # mirrors ScannerAgent.TIME_STOP_MIN_R
    SHADOW_TRAIL_ATR_MULT = 3.0         # mirrors ScannerAgent.TRAIL_ATR_MULT
    HYPOTHESIS_WATCH_TIME_STOP_SEC = 4 * 3600
    ORDERFLOW_DEPTH_PCT = 0.0020
    ORDERFLOW_MAX_SPREAD_PCT = 0.15
    ORDERFLOW_MIN_SIDE_DEPTH_USDT = 5_000.0
    ORDERFLOW_MIN_RECENT_NOTIONAL_USDT = 1_000.0
    ORDERFLOW_MIN_TRADE_RATE_USDT_SEC = 10.0
    ORDERFLOW_HARD_ADVERSE_SCORE = -0.18
    ORDERFLOW_BOOK_WEIGHT = 0.35
    ORDERFLOW_TRADE_WEIGHT = 0.65
    ORDERFLOW_ABSORPTION_MIN_SCORE = 0.45
    ORDERFLOW_ABSORPTION_MIN_DIRECTIONAL_FLOW = 0.60
    ORDERFLOW_ABSORPTION_MIN_TRADE_RATE = 2_000.0
    ORDERFLOW_ABSORPTION_MIN_DIRECTIONAL_NOTIONAL_USDT = 8_000.0
    ORDERFLOW_ABSORPTION_MAX_RESPONSE_BPS = 0.25
    ORDERFLOW_COUNTERFLOW_MIN_DIRECTIONAL_FLOW = 0.60
    ORDERFLOW_COUNTERFLOW_MIN_TRADE_RATE = 2_000.0
    ORDERFLOW_COUNTERFLOW_MIN_DIRECTIONAL_NOTIONAL_USDT = 8_000.0
    ORDERFLOW_COUNTERFLOW_MIN_BOOK_IMBALANCE = 0.15
    ORDERFLOW_COUNTERFLOW_MIN_BOOK_STABILITY = 0.80
    ORDERFLOW_COUNTERFLOW_MAX_ADVERSE_RESPONSE_BPS = 0.25
    ORDERFLOW_DIRECTIONAL_IMPACT_FULL_RATIO = 0.015
    # A flow/depth ratio alone saturates on thin books: $911 of buying against
    # a $26k bid ladder scored a perfect impact (INJ #43). Impact quality now
    # also needs a meaningful ABSOLUTE notional and a mid price that actually
    # answered the flow.
    ORDERFLOW_IMPACT_MIN_NOTIONAL_USDT = 4_000.0
    ORDERFLOW_IMPACT_FULL_RESPONSE_BPS = 0.5
    ORDERFLOW_IMPACT_MIN_RESPONSE_FACTOR = 0.25

    def __init__(self, store, backtester, llm_client, symbols: list | None = None,
                 orderflow_source=None):
        self.store = store
        self.backtester = backtester
        self.llm = llm_client
        self.symbols = symbols if symbols is not None else SYMBOLS
        self.orderflow_source = orderflow_source
        self.daily_anchor_date: str | None = None
        self.last_run_summary: dict = {}
        self._orderflow_lock = threading.RLock()
        self._orderflow_monitor_sequence = 0
        self._orderflow_monitor: dict = {}
        self._orderflow_by_symbol: dict[str, dict] = {}
        self._orderflow_monitor_health = {
            "active": bool(orderflow_source),
            "successful_samples": 0,
            "consecutive_errors": 0,
            "symbols_covered": 0,
            "last_success_at": None,
        }

    # ── daily scheduling (mirrors ChiefTradingAgent.ensure_daily_anchor) ──
    async def maybe_run_daily(self, state: dict, force: bool = False) -> None:
        today = datetime.now(timezone.utc).date().isoformat()
        if not force and self.daily_anchor_date == today:
            return
        self.daily_anchor_date = today
        await self.daily_cycle(state)

    async def daily_cycle(self, state: dict) -> None:
        logger.info("[Raven] Starting daily research and order-flow cycle")
        closed_trades = versioned_trades(state.get("closed_trades", []))

        stats = coin_playbook_stats(closed_trades)
        candidates = exclusion_candidates(stats, self.EXCLUSION_MIN_TRADES, self.EXCLUSION_PF_BELOW)
        self._propose_exclusions(candidates)

        mistakes = mine_loss_patterns(closed_trades)
        post_trade = summarize_post_trade(closed_trades)
        rolling_pf = rolling_playbook_pf(closed_trades)
        divergence = live_vs_backtest_divergence(closed_trades, state.get("strategy", {}))
        self._snapshot_regimes(state)

        hypotheses = await self._search_hypotheses(stats)
        if divergence and divergence.get("diverging") and hypotheses:
            self._propose_strategy_switch(divergence, hypotheses)

        self.last_run_summary = {
            "ran_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "mode": "order_flow_gate",
            # coin_playbook_stats is keyed by (symbol, playbook) tuples internally —
            # flatten to a list of records so /api/raven can JSON-serialize it
            "coin_playbook_stats": [
                {"symbol": symbol, "playbook": playbook, **record}
                for (symbol, playbook), record in stats.items()
            ],
            "exclusion_candidates": candidates,
            "mistake_patterns": mistakes,
            "post_trade": post_trade,
            "rolling_playbook_pf": rolling_pf,
            "live_vs_backtest_divergence": divergence,
            "hypotheses_found": len(hypotheses),
            "note": "Live entries require the order-flow gate; research proposals remain human-approved.",
        }
        logger.info(
            f"[Raven] Daily cycle complete: {len(candidates)} exclusion "
            f"candidate(s), {len(mistakes)} loss cluster(s), "
            f"{len(hypotheses)} strategy hypothesis(es)"
        )

    @staticmethod
    def _safe_float(value, default: float = 0.0) -> float:
        try:
            if value is None:
                return default
            return float(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _depth_notional(levels: list, predicate) -> float:
        total = 0.0
        for level in levels:
            if not level or len(level) < 2:
                continue
            price = RavenAgent._safe_float(level[0])
            qty = RavenAgent._safe_float(level[1])
            if price > 0 and qty > 0 and predicate(price):
                total += price * qty
        return total

    @staticmethod
    def _side_notional(trades: list[dict], side: str) -> float:
        total = 0.0
        for trade in trades or []:
            if str(trade.get("side", "")).lower() != side:
                continue
            price = RavenAgent._safe_float(trade.get("price"))
            amount = RavenAgent._safe_float(trade.get("amount"))
            total += max(0.0, price * amount)
        return total

    @staticmethod
    def _trade_timestamp_ms(trade: dict) -> float | None:
        value = trade.get("timestamp")
        if value is None:
            value = (trade.get("info") or {}).get("time")
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def _orderflow_snapshot(self, symbol: str, action: str,
                            price: float | None = None) -> dict:
        with self._orderflow_lock:
            book = self.orderflow_source.fetch_order_book(symbol, limit=50)
            trades = self.orderflow_source.fetch_recent_trades(symbol, limit=100)
        bids = book.get("bids") or []
        asks = book.get("asks") or []
        if not bids or not asks:
            raise ValueError("empty_orderbook")

        best_bid = self._safe_float(bids[0][0])
        best_ask = self._safe_float(asks[0][0])
        mid = (
            (best_bid + best_ask) / 2
            if best_bid > 0 and best_ask > 0 else self._safe_float(price)
        )
        if mid <= 0:
            raise ValueError("invalid_mid_price")

        spread_pct = max(0.0, (best_ask - best_bid) / mid * 100)
        depth_band = self.ORDERFLOW_DEPTH_PCT
        bid_depth = self._depth_notional(
            bids, lambda p: p >= mid * (1 - depth_band)
        )
        ask_depth = self._depth_notional(
            asks, lambda p: p <= mid * (1 + depth_band)
        )
        if bid_depth <= 0 or ask_depth <= 0:
            bid_depth = self._depth_notional(bids[:20], lambda _p: True)
            ask_depth = self._depth_notional(asks[:20], lambda _p: True)
        depth_total = bid_depth + ask_depth
        book_imbalance = (
            (bid_depth - ask_depth) / depth_total if depth_total > 0 else 0.0
        )

        buy_trades = self._side_notional(trades, "buy")
        sell_trades = self._side_notional(trades, "sell")
        trade_total = buy_trades + sell_trades
        trade_flow = (
            (buy_trades - sell_trades) / trade_total if trade_total > 0 else 0.0
        )
        timestamps = [
            ts for ts in (self._trade_timestamp_ms(row) for row in trades)
            if ts is not None
        ]
        trade_window_sec = None
        trade_rate = None
        if len(timestamps) >= 2:
            trade_window_sec = max((max(timestamps) - min(timestamps)) / 1000.0, 1.0)
            trade_rate = trade_total / trade_window_sec

        direction = 1.0 if action == "buy" else -1.0
        score = direction * (
            self.ORDERFLOW_BOOK_WEIGHT * book_imbalance
            + self.ORDERFLOW_TRADE_WEIGHT * trade_flow
        )
        return {
            "best_bid": best_bid,
            "best_ask": best_ask,
            "mid": mid,
            "spread_pct": spread_pct,
            "bid_depth_usdt": bid_depth,
            "ask_depth_usdt": ask_depth,
            "book_imbalance": book_imbalance,
            "recent_buy_usdt": buy_trades,
            "recent_sell_usdt": sell_trades,
            "recent_notional_usdt": trade_total,
            "trade_flow": trade_flow,
            "trade_window_sec": trade_window_sec,
            "trade_rate_usdt_sec": trade_rate,
            "score": score,
        }

    def monitor_order_flow(self, symbol: str) -> dict:
        """Continuously sample books for visibility and market awareness.

        This monitor never grants trading permission. A real candidate still
        has to pass assess_order_flow(), which takes multiple fresh snapshots
        and is repeated immediately before the order is sent.
        """
        self._orderflow_monitor_sequence += 1
        sequence = self._orderflow_monitor_sequence
        checked_at = datetime.now(timezone.utc).isoformat(
            timespec="milliseconds"
        ).replace("+00:00", "Z")
        if not self.orderflow_source:
            result = {
                "enabled": False,
                "status": "offline",
                "symbol": symbol,
                "sequence": sequence,
                "reason": "orderflow_source_not_configured",
                "checked_at": checked_at,
            }
            self._orderflow_monitor = result
            return result

        try:
            snapshot = self._orderflow_snapshot(symbol, "buy")
        except Exception as exc:
            self._orderflow_monitor_health["consecutive_errors"] += 1
            failures = int(self._orderflow_monitor_health["consecutive_errors"])
            if failures == 1 or failures % max(len(self.symbols), 1) == 0:
                logger.warning(
                    f"[Raven] Live order-flow monitor failed for {symbol} "
                    f"({failures} consecutive): {exc}"
                )
            result = {
                "enabled": True,
                "status": "error",
                "symbol": symbol,
                "sequence": sequence,
                "reason": "orderflow_monitor_fetch_failed",
                "errors": [str(exc)[:160]],
                "checked_at": checked_at,
            }
            self._orderflow_monitor = result
            return result

        pressure_score = float(snapshot["score"])
        pressure = (
            "buy" if pressure_score >= 0.08
            else "sell" if pressure_score <= -0.08
            else "balanced"
        )
        min_depth = float(os.getenv(
            "ORDERFLOW_MIN_SIDE_DEPTH_USDT",
            str(self.ORDERFLOW_MIN_SIDE_DEPTH_USDT),
        ))
        max_spread = float(os.getenv(
            "ORDERFLOW_MAX_SPREAD_PCT",
            str(self.ORDERFLOW_MAX_SPREAD_PCT),
        ))
        min_recent = float(os.getenv(
            "ORDERFLOW_MIN_RECENT_NOTIONAL_USDT",
            str(self.ORDERFLOW_MIN_RECENT_NOTIONAL_USDT),
        ))
        healthy = (
            min(snapshot["bid_depth_usdt"], snapshot["ask_depth_usdt"]) >= min_depth
            and snapshot["spread_pct"] <= max_spread
            and snapshot["recent_notional_usdt"] >= min_recent
        )
        metrics = {
            "best_bid": round(snapshot["best_bid"], 8),
            "best_ask": round(snapshot["best_ask"], 8),
            "mid": round(snapshot["mid"], 8),
            "spread_pct": round(snapshot["spread_pct"], 4),
            "bid_depth_usdt": round(snapshot["bid_depth_usdt"], 2),
            "ask_depth_usdt": round(snapshot["ask_depth_usdt"], 2),
            "book_imbalance": round(snapshot["book_imbalance"], 4),
            "recent_buy_usdt": round(snapshot["recent_buy_usdt"], 2),
            "recent_sell_usdt": round(snapshot["recent_sell_usdt"], 2),
            "recent_notional_usdt": round(snapshot["recent_notional_usdt"], 2),
            "trade_flow": round(snapshot["trade_flow"], 4),
            "trade_window_sec": (
                round(snapshot["trade_window_sec"], 2)
                if snapshot["trade_window_sec"] is not None else None
            ),
            "trade_rate_usdt_sec": (
                round(snapshot["trade_rate_usdt_sec"], 2)
                if snapshot["trade_rate_usdt_sec"] is not None else None
            ),
        }
        result = {
            "enabled": True,
            "status": "live" if healthy else "caution",
            "symbol": symbol,
            "sequence": sequence,
            "pressure": pressure,
            "pressure_score": round(pressure_score, 4),
            "reason": "orderflow_monitor_live" if healthy else "orderflow_monitor_caution",
            "metrics": metrics,
            "checked_at": checked_at,
        }
        self._orderflow_monitor = result
        self._orderflow_by_symbol[symbol] = result
        self._orderflow_monitor_health.update({
            "active": True,
            "successful_samples": (
                int(self._orderflow_monitor_health["successful_samples"]) + 1
            ),
            "consecutive_errors": 0,
            "symbols_covered": len(self._orderflow_by_symbol),
            "last_success_at": checked_at,
        })
        return result

    def assess_order_flow(self, symbol: str, decision: dict,
                          price: float | None = None) -> dict:
        """Multi-snapshot execution-quality gate from Bybit book and tape."""
        action = str(decision.get("action", "hold")).lower()
        if action not in ("buy", "sell"):
            return {
                "enabled": bool(self.orderflow_source),
                "trade_allowed": False,
                "symbol": symbol,
                "verdict": "neutral",
                "score": 0.0,
                "quality_score": 0.0,
                "confidence_delta": 0.0,
                "reason": "no_trade_candidate",
            }
        if not self.orderflow_source:
            return {
                "enabled": False,
                "trade_allowed": False,
                "symbol": symbol,
                "action": action,
                "verdict": "caution",
                "score": 0.0,
                "quality_score": 0.0,
                "confidence_delta": -0.10,
                "reason": "orderflow_source_not_configured",
            }

        sample_count = max(2, min(int(os.getenv("ORDERFLOW_SAMPLES", "5")), 5))
        interval = max(0.0, float(os.getenv("ORDERFLOW_SAMPLE_INTERVAL_SEC", "0.75")))
        snapshots = []
        errors = []
        with self._orderflow_lock:
            for index in range(sample_count):
                try:
                    snapshots.append(self._orderflow_snapshot(symbol, action, price))
                except Exception as exc:
                    errors.append(str(exc)[:120])
                if index + 1 < sample_count and interval > 0:
                    time.sleep(interval)

        if len(snapshots) < 2:
            vote = {
                "enabled": True,
                "trade_allowed": False,
                "symbol": symbol,
                "action": action,
                "verdict": "caution",
                "score": 0.0,
                "quality_score": 0.0,
                "confidence_delta": -0.10,
                "reason": "orderflow_insufficient_samples",
                "sample_count": len(snapshots),
                "errors": errors,
                "checked_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            }
            if self.store:
                self.store.set_meta("raven_last_orderflow", vote)
            return vote

        def mean(key: str, default: float = 0.0) -> float:
            values = [row[key] for row in snapshots if row.get(key) is not None]
            return sum(values) / len(values) if values else default

        score = mean("score")
        spread_pct = max(row["spread_pct"] for row in snapshots)
        bid_depth = mean("bid_depth_usdt")
        ask_depth = mean("ask_depth_usdt")
        recent_notional = mean("recent_notional_usdt")
        trade_rate = mean("trade_rate_usdt_sec", default=-1.0)
        stability = sum(1 for row in snapshots if row["score"] >= 0) / len(snapshots)
        min_side_depth = min(bid_depth, ask_depth)
        direction = 1.0 if action == "buy" else -1.0
        directional_trade_flow = direction * mean("trade_flow")
        directional_book_imbalance = direction * mean("book_imbalance")
        signed_directional_notional = recent_notional * directional_trade_flow
        aligned_directional_notional = max(0.0, signed_directional_notional)
        opposing_directional_notional = max(0.0, -signed_directional_notional)
        directional_impact_ratio = (
            aligned_directional_notional / min_side_depth
            if min_side_depth > 0 else 0.0
        )
        first_mid = snapshots[0]["mid"]
        last_mid = snapshots[-1]["mid"]
        micro_move_bps = (
            direction * (last_mid - first_mid) / first_mid * 10_000
            if first_mid > 0 else 0.0
        )

        max_spread = float(os.getenv(
            "ORDERFLOW_MAX_SPREAD_PCT", str(self.ORDERFLOW_MAX_SPREAD_PCT)
        ))
        min_depth = float(os.getenv(
            "ORDERFLOW_MIN_SIDE_DEPTH_USDT", str(self.ORDERFLOW_MIN_SIDE_DEPTH_USDT)
        ))
        min_recent = float(os.getenv(
            "ORDERFLOW_MIN_RECENT_NOTIONAL_USDT",
            str(self.ORDERFLOW_MIN_RECENT_NOTIONAL_USDT),
        ))
        min_rate = float(os.getenv(
            "ORDERFLOW_MIN_TRADE_RATE_USDT_SEC",
            str(self.ORDERFLOW_MIN_TRADE_RATE_USDT_SEC),
        ))
        adverse_score = float(os.getenv(
            "ORDERFLOW_HARD_ADVERSE_SCORE", str(self.ORDERFLOW_HARD_ADVERSE_SCORE)
        ))
        absorption_score = float(os.getenv(
            "ORDERFLOW_ABSORPTION_MIN_SCORE",
            str(self.ORDERFLOW_ABSORPTION_MIN_SCORE),
        ))
        absorption_flow = float(os.getenv(
            "ORDERFLOW_ABSORPTION_MIN_DIRECTIONAL_FLOW",
            str(self.ORDERFLOW_ABSORPTION_MIN_DIRECTIONAL_FLOW),
        ))
        absorption_rate = float(os.getenv(
            "ORDERFLOW_ABSORPTION_MIN_TRADE_RATE",
            str(self.ORDERFLOW_ABSORPTION_MIN_TRADE_RATE),
        ))
        absorption_notional = float(os.getenv(
            "ORDERFLOW_ABSORPTION_MIN_DIRECTIONAL_NOTIONAL_USDT",
            str(self.ORDERFLOW_ABSORPTION_MIN_DIRECTIONAL_NOTIONAL_USDT),
        ))
        absorption_response = float(os.getenv(
            "ORDERFLOW_ABSORPTION_MAX_RESPONSE_BPS",
            str(self.ORDERFLOW_ABSORPTION_MAX_RESPONSE_BPS),
        ))
        counterflow_flow = float(os.getenv(
            "ORDERFLOW_COUNTERFLOW_MIN_DIRECTIONAL_FLOW",
            str(self.ORDERFLOW_COUNTERFLOW_MIN_DIRECTIONAL_FLOW),
        ))
        counterflow_rate = float(os.getenv(
            "ORDERFLOW_COUNTERFLOW_MIN_TRADE_RATE",
            str(self.ORDERFLOW_COUNTERFLOW_MIN_TRADE_RATE),
        ))
        counterflow_notional = float(os.getenv(
            "ORDERFLOW_COUNTERFLOW_MIN_DIRECTIONAL_NOTIONAL_USDT",
            str(self.ORDERFLOW_COUNTERFLOW_MIN_DIRECTIONAL_NOTIONAL_USDT),
        ))
        counterflow_book = float(os.getenv(
            "ORDERFLOW_COUNTERFLOW_MIN_BOOK_IMBALANCE",
            str(self.ORDERFLOW_COUNTERFLOW_MIN_BOOK_IMBALANCE),
        ))
        counterflow_stability_min = float(os.getenv(
            "ORDERFLOW_COUNTERFLOW_MIN_BOOK_STABILITY",
            str(self.ORDERFLOW_COUNTERFLOW_MIN_BOOK_STABILITY),
        ))
        counterflow_response = float(os.getenv(
            "ORDERFLOW_COUNTERFLOW_MAX_ADVERSE_RESPONSE_BPS",
            str(self.ORDERFLOW_COUNTERFLOW_MAX_ADVERSE_RESPONSE_BPS),
        ))
        impact_full_ratio = float(os.getenv(
            "ORDERFLOW_DIRECTIONAL_IMPACT_FULL_RATIO",
            str(self.ORDERFLOW_DIRECTIONAL_IMPACT_FULL_RATIO),
        ))
        impact_min_notional = float(os.getenv(
            "ORDERFLOW_IMPACT_MIN_NOTIONAL_USDT",
            str(self.ORDERFLOW_IMPACT_MIN_NOTIONAL_USDT),
        ))
        impact_full_response = float(os.getenv(
            "ORDERFLOW_IMPACT_FULL_RESPONSE_BPS",
            str(self.ORDERFLOW_IMPACT_FULL_RESPONSE_BPS),
        ))
        impact_min_response_factor = float(os.getenv(
            "ORDERFLOW_IMPACT_MIN_RESPONSE_FACTOR",
            str(self.ORDERFLOW_IMPACT_MIN_RESPONSE_FACTOR),
        ))
        absorption_activity = (
            (trade_rate >= 0 and trade_rate >= absorption_rate)
            or aligned_directional_notional >= absorption_notional
        )
        counterflow_activity = (
            (trade_rate >= 0 and trade_rate >= counterflow_rate)
            or opposing_directional_notional >= counterflow_notional
        )
        book_support_stability = sum(
            1
            for row in snapshots
            if direction * row["book_imbalance"] >= counterflow_book
        ) / len(snapshots)
        counterflow_absorbed = (
            directional_trade_flow <= -counterflow_flow
            and counterflow_activity
            and directional_book_imbalance >= counterflow_book
            and book_support_stability >= counterflow_stability_min
            and micro_move_bps >= -counterflow_response
        )

        trade_allowed = True
        reason = "orderflow_confirmed"
        if spread_pct > max_spread:
            trade_allowed = False
            reason = "orderflow_spread_too_wide"
        elif min_side_depth < min_depth:
            trade_allowed = False
            reason = "orderflow_depth_too_thin"
        elif recent_notional < min_recent:
            trade_allowed = False
            reason = "orderflow_tape_inactive"
        elif trade_rate >= 0 and trade_rate < min_rate:
            trade_allowed = False
            reason = "orderflow_trade_rate_too_low"
        elif counterflow_absorbed:
            # Aggressive trades against the setup are being absorbed by a
            # persistent passive wall and cannot move price through it.
            reason = "orderflow_counterflow_absorbed_by_persistent_wall"
        elif score <= adverse_score:
            trade_allowed = False
            reason = "orderflow_strongly_against_trade"
        elif score < -0.06 and stability < 0.34:
            trade_allowed = False
            reason = "orderflow_persistently_against_trade"
        elif (
            score >= absorption_score
            and directional_trade_flow >= absorption_flow
            and absorption_activity
            and micro_move_bps <= absorption_response
        ):
            # A large aggressive tape that cannot move the mid price is
            # absorption, not confirmation. This is the exact footprint of
            # buying into a passive seller near a local top (and vice versa).
            trade_allowed = False
            reason = "orderflow_absorption_no_price_response"

        spread_quality = max(0.0, 1.0 - spread_pct / max(max_spread, 1e-9))
        depth_quality = min(min_side_depth / max(min_depth * 3.0, 1.0), 1.0)
        activity_quality = min(recent_notional / max(min_recent * 4.0, 1.0), 1.0)
        directional_quality = max(0.0, min(1.0, (score + 0.35) / 0.70))
        # Relative pressure alone is not enough: scale by how much absolute
        # notional stands behind the ratio, and by whether the mid actually
        # moved with the flow. $911 that pushes nothing on a thin book is
        # noise, not confirmation.
        impact_notional_factor = min(
            1.0,
            aligned_directional_notional / max(impact_min_notional, 1.0),
        )
        if aligned_directional_notional >= impact_min_notional:
            impact_response_factor = max(
                impact_min_response_factor,
                min(1.0, micro_move_bps / max(impact_full_response, 1e-9)),
            )
        else:
            impact_response_factor = 1.0
        impact_quality = (
            min(directional_impact_ratio / max(impact_full_ratio, 1e-9), 1.0)
            * impact_notional_factor
            * impact_response_factor
        )
        # A book leaning against the trade must cost quality even when the
        # tape leans with it; stability of that lean across snapshots counts.
        aligned_book_share = sum(
            1 for row in snapshots if direction * row["book_imbalance"] >= 0
        ) / len(snapshots)
        book_alignment_quality = (
            max(0.0, min(1.0, 0.5 + directional_book_imbalance))
            * (0.4 + 0.6 * aligned_book_share)
        )
        quality_stability = stability
        if counterflow_absorbed:
            directional_quality = max(directional_quality, 0.65)
            quality_stability = max(stability, book_support_stability)
            counterflow_impact_ratio = (
                opposing_directional_notional / min_side_depth
                if min_side_depth > 0 else 0.0
            )
            impact_quality = max(
                impact_quality,
                min(
                    counterflow_impact_ratio / max(impact_full_ratio, 1e-9),
                    1.0,
                ),
            )
            # counterflow_absorbed already requires a positively aligned,
            # stable book — don't double-charge the alignment component.
            book_alignment_quality = max(book_alignment_quality, 0.65)
        quality = (
            0.25 * directional_quality
            + 0.10 * quality_stability
            + 0.10 * spread_quality
            + 0.10 * depth_quality
            + 0.10 * activity_quality
            + 0.20 * impact_quality
            + 0.15 * book_alignment_quality
        )
        if not trade_allowed:
            quality = min(quality, 0.35)
        delta = max(-0.10, min(0.10, (quality - 0.5) * 0.20))
        verdict = "supportive" if trade_allowed and quality >= 0.62 else (
            "neutral" if trade_allowed else "caution"
        )

        vote = {
            "enabled": True,
            "trade_allowed": trade_allowed,
            "symbol": symbol,
            "action": action,
            "verdict": verdict,
            "score": round(score, 4),
            "quality_score": round(max(0.0, min(1.0, quality)), 4),
            "confidence_delta": round(delta, 4),
            "reason": reason,
            "sample_count": len(snapshots),
            "metrics": {
                "best_bid": round(mean("best_bid"), 8),
                "best_ask": round(mean("best_ask"), 8),
                "spread_pct": round(spread_pct, 4),
                "bid_depth_usdt": round(bid_depth, 2),
                "ask_depth_usdt": round(ask_depth, 2),
                "book_imbalance": round(mean("book_imbalance"), 4),
                "recent_buy_usdt": round(mean("recent_buy_usdt"), 2),
                "recent_sell_usdt": round(mean("recent_sell_usdt"), 2),
                "recent_notional_usdt": round(recent_notional, 2),
                "trade_flow": round(mean("trade_flow"), 4),
                "trade_window_sec": round(mean("trade_window_sec"), 2),
                "trade_rate_usdt_sec": (
                    round(trade_rate, 2) if trade_rate >= 0 else None
                ),
                "directional_trade_flow": round(directional_trade_flow, 4),
                "signed_directional_notional_usdt": round(
                    signed_directional_notional, 2
                ),
                "aligned_directional_notional_usdt": round(
                    aligned_directional_notional, 2
                ),
                "opposing_directional_notional_usdt": round(
                    opposing_directional_notional, 2
                ),
                "directional_impact_ratio": round(directional_impact_ratio, 6),
                "directional_impact_quality": round(impact_quality, 4),
                "impact_notional_factor": round(impact_notional_factor, 4),
                "impact_response_factor": round(impact_response_factor, 4),
                "book_alignment_quality": round(book_alignment_quality, 4),
                "aligned_book_share": round(aligned_book_share, 4),
                "absorption_activity": absorption_activity,
                "directional_book_imbalance": round(directional_book_imbalance, 4),
                "book_support_stability": round(book_support_stability, 4),
                "counterflow_absorbed": counterflow_absorbed,
                "directional_stability": round(stability, 4),
                "micro_move_bps": round(micro_move_bps, 3),
            },
            "errors": errors,
            "checked_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        }
        if self.store:
            self.store.set_meta("raven_last_orderflow", vote)
        return vote

    async def _search_hypotheses(self, coin_playbook_profile: dict) -> list[dict]:
        """Walk-forward-verified strategy candidates -> proposals. Works with
        zero LLM dependency (HypothesisSearch falls back to random search on
        its own); never trades directly, only proposes."""
        if self.backtester is None:
            return []
        search = HypothesisSearch(self.backtester, self.llm)
        passing = await search.search(self.symbols, coin_playbook_profile,
                                      self.HYPOTHESIS_CANDIDATES_PER_DAY)
        self._propose_hypotheses(passing)
        return passing

    @staticmethod
    def _fingerprint_key(strategy: dict) -> str:
        """A stable string key for a condition-set + action, safe to put in a
        Python set AND to round-trip through JSON storage — a raw tuple isn't
        (it comes back as an unhashable list after json.loads)."""
        fp = conditions_fingerprint(strategy["conditions"]) + (strategy["action"],)
        return json.dumps(fp)

    def _propose_hypotheses(self, passing: list[dict]) -> None:
        """Dedup against strategy_hypothesis proposals raised in the last
        HYPOTHESIS_DEDUP_DAYS days — unlike exclusions, hypotheses are worth
        re-testing periodically since the market they were found in moves on."""
        cutoff = datetime.now(timezone.utc) - timedelta(days=self.HYPOTHESIS_DEDUP_DAYS)
        recent_fingerprints = set()
        for p in self.store.load_raven_proposals():
            if p.get("kind") != "strategy_hypothesis":
                continue
            try:
                created = datetime.strptime(p["created_at"], "%Y-%m-%d %H:%M:%S") \
                    .replace(tzinfo=timezone.utc)
            except (KeyError, ValueError):
                continue
            if created >= cutoff:
                recent_fingerprints.add(p.get("fingerprint"))

        for candidate in passing:
            strategy = candidate["strategy"]
            fp = self._fingerprint_key(strategy)
            if fp in recent_fingerprints:
                continue
            wf = candidate["walk_forward"]
            self.store.add_raven_proposal({
                "kind": "strategy_hypothesis",
                "strategy_text": candidate["strategy_text"],
                "strategy": strategy,
                "walk_forward": wf,
                "source": candidate["source"],
                "fingerprint": fp,
                "summary": f"{candidate['strategy_text']}: test PF {wf['test']['profit_factor']} "
                          f"({wf['test']['trades']} out-of-sample trades), "
                          f"train PF {wf['train']['profit_factor']}",
            })
            logger.info(f"[Raven] New strategy hypothesis proposal: {candidate['strategy_text']}")
            recent_fingerprints.add(fp)

    def _propose_strategy_switch(self, divergence: dict, hypotheses: list[dict]) -> None:
        """The currently active Flash strategy is underperforming its own
        walk-forward-tested promise (utils.drift.live_vs_backtest_divergence)
        and a fresh replacement candidate passed today's search -- offer a
        one-click swap. Dedup: at most one pending strategy_switch at a
        time (a newly-activated strategy also needs its own 10 live trades
        before divergence can fire again, so this can't spam daily)."""
        if any(p.get("kind") == "strategy_switch" and p.get("status") == "pending"
               for p in self.store.load_raven_proposals()):
            return
        best = max(hypotheses, key=lambda h: h["walk_forward"]["test"]["expectancy_r"])
        strategy, wf = best["strategy"], best["walk_forward"]
        self.store.add_raven_proposal({
            "kind": "strategy_switch",
            "strategy_text": best["strategy_text"],
            "strategy": strategy,
            "walk_forward": wf,
            "source": best["source"],
            "replaces": divergence["strategy_name"],
            "fingerprint": self._fingerprint_key(strategy),
            "summary": f"The active strategy '{divergence['strategy_name']}' is underperforming: live R "
                      f"{divergence['live_expectancy_r']} vs backtest {divergence['backtest_expectancy_r']}. "
                      f"Replacement: {best['strategy_text']} (test PF {wf['test']['profit_factor']}).",
        })
        logger.warning(f"[Raven] Strategy switch proposed: {divergence['strategy_name']} -> "
                      f"{best['strategy_text']}")

    def _max_active_exclusions(self) -> int:
        try:
            fraction = float(os.getenv("RAVEN_MAX_EXCLUSION_FRACTION", "0.30"))
        except ValueError:
            fraction = 0.30
        fraction = max(0.0, min(fraction, 1.0))
        return max(1, int(len(self.symbols) * fraction))

    def _watch_hypothesis(self, proposal: dict) -> dict:
        watched = self.store.get_meta("watched_hypotheses", []) or []
        if not any(w.get("proposal_id") == proposal["id"] for w in watched):
            watched.append({
                "proposal_id": proposal["id"],
                "kind": proposal.get("kind"),
                "strategy_text": proposal.get("strategy_text"),
                "strategy": proposal.get("strategy"),
                "walk_forward": proposal.get("walk_forward"),
                "started_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "status": "watching",
            })
            self.store.set_meta("watched_hypotheses", watched)
        return proposal

    def _ensure_hypotheses_are_watch_only(self) -> None:
        for proposal in self.store.load_raven_proposals():
            if proposal.get("kind") not in ("strategy_hypothesis", "strategy_switch"):
                continue
            if proposal.get("status") == "approved":
                proposal = self.store.update_raven_proposal(
                    proposal["id"],
                    status="watching",
                    effect="Watch mode only: no live orders; Raven tracks shadow entries/exits.",
                )
            if proposal and proposal.get("status") == "watching":
                self._watch_hypothesis(proposal)

    def _propose_exclusions(self, candidates: list[dict]) -> None:
        """Never re-propose a (symbol, playbook) pair that's already pending
        or already approved — the underlying evidence doesn't need to be
        re-argued daily."""
        existing = self.store.load_raven_proposals()
        existing_keys = {
            (p.get("symbol"), p.get("playbook"))
            for p in existing
            if p.get("kind") == "symbol_exclusion" and p.get("status") in ("pending", "approved")
        }
        for c in candidates:
            key = (c["symbol"], c["playbook"])
            if key in existing_keys:
                continue
            self.store.add_raven_proposal({
                "kind": "symbol_exclusion",
                "symbol": c["symbol"],
                "playbook": c["playbook"],
                "evidence": {"trades": c["trades"], "profit_factor": c["profit_factor"],
                            "net": c["net"]},
                "summary": f"{c['symbol']} / {c['playbook']}: PF {c['profit_factor']} "
                          f"over {c['trades']} trades",
            })
            logger.info(f"[Raven] New exclusion proposal: {c['symbol']}/{c['playbook']} "
                       f"(PF {c['profit_factor']}, {c['trades']} trades)")

    def check_recent_performance(self, state: dict) -> None:
        """Cheap, per-cycle, no LLM/backtester -- reacts to a losing pair far
        sooner than the 15-trade symbol_exclusion bar. Never trades and never
        excludes on its own: raises a review_flag proposal for the human to
        approve or reject, same workflow as symbol_exclusion, just offered
        much earlier."""
        strategy_version = current_strategy_version()
        closed_trades = versioned_trades(state.get("closed_trades", []), strategy_version)
        self._check_desk_loss_guard(closed_trades, strategy_version=strategy_version)
        streaks = consecutive_losses_by_pair(closed_trades, strategy_version=strategy_version)

        existing = self.store.load_raven_proposals()
        existing_keys = {
            (p.get("symbol"), p.get("playbook"))
            for p in existing
            if p.get("kind") == "review_flag" and p.get("status") in ("pending", "approved")
        }

        for (symbol, playbook), streak in streaks.items():
            if streak < self.REVIEW_FLAG_MIN_STREAK or (symbol, playbook) in existing_keys:
                continue
            recent = [t for t in closed_trades
                      if t.get("symbol") == symbol and t.get("playbook") == playbook][-streak:]
            net = round(sum(t.get("pnl", 0) or 0 for t in recent), 2)
            self.store.add_raven_proposal({
                "kind": "review_flag",
                "symbol": symbol,
                "playbook": playbook,
                "evidence": {"consecutive_losses": streak, "net": net},
                "summary": f"{symbol} / {playbook}: {streak} consecutive losses (${net})—"
                          f"flagged for review well before the automatic exclusion threshold "
                          f"({self.EXCLUSION_MIN_TRADES} trades)",
            })
            logger.info(f"[Raven] Review flag raised: {symbol}/{playbook} "
                       f"({streak} losses in a row, net ${net})")

    def flag_ai_validation_streak(self, symbol: str, playbook: str, streak: int, last_reason: str) -> None:
        """The AI pre-trade committee has REJECTed/PIVOTed the identical
        (symbol, playbook) setup `streak` times in a row -- a cooldown alone
        just re-asks the same question every N minutes forever, since
        support/resistance structure doesn't change that fast. Reusing the
        exact review_flag workflow means this pauses the pair via the SAME
        pending_review gate playbook_engine.evaluate() already checks (the
        deterministic engine stops proposing it at all, not just the AI
        step), and needs zero new UI -- same table, same approve/reject."""
        existing = self.store.load_raven_proposals()
        existing_keys = {
            (p.get("symbol"), p.get("playbook"))
            for p in existing
            if p.get("kind") == "review_flag" and p.get("status") in ("pending", "approved")
        }
        if (symbol, playbook) in existing_keys:
            return
        self.store.add_raven_proposal({
            "kind": "review_flag",
            "symbol": symbol,
            "playbook": playbook,
            "evidence": {"ai_committee_reject_streak": streak, "last_reason": last_reason},
            "summary": f"{symbol} / {playbook}: {streak} consecutive AI Council rejections for the same "
                      f"setup—flagged for review instead of re-querying the Council every "
                      f"{os.getenv('AI_COUNCIL_REJECT_COOLDOWN_MIN', '20')} minutes",
        })
        logger.info(f"[Raven] Review flag raised (AI committee reject streak): {symbol}/{playbook} "
                   f"({streak} rejects in a row)")

    def _check_desk_loss_guard(self, closed_trades: list[dict],
                               strategy_version: str | None = None) -> None:
        """Four stop-like losses in a row is a desk problem, not just a pair
        problem: pause new entries immediately, keep managing open positions,
        and leave a review record for the human."""
        guard = build_desk_loss_review(closed_trades, strategy_version=strategy_version)
        if not guard:
            return

        existing_guard = self.store.get_meta("desk_loss_guard", {}) or {}
        if existing_guard.get("evidence_trade_ids") == guard["evidence_trade_ids"]:
            # Same streak as before, whether still active or already
            # manually resumed -- a resume must stick until a genuinely NEW
            # trade closes (which changes evidence_trade_ids). Without this,
            # resuming is a no-op: the next cycle sees the identical last-4
            # losses and re-pauses within one scan interval.
            return

        guard["previous_live_paused"] = self.store.get_meta("live_trading_paused", False)
        self.store.set_meta("desk_loss_guard", guard)
        self.store.set_meta("live_trading_paused", True)

        summary = guard["review"]["summary"]
        self.store.add_critical_alert(f"Raven guard: {summary}")

        existing_proposals = self.store.load_raven_proposals()
        ids = guard["evidence_trade_ids"]
        duplicate = any(
            p.get("kind") == "desk_pause_review"
            and p.get("evidence", {}).get("trade_ids") == ids
            for p in existing_proposals
        )
        if not duplicate:
            self.store.add_raven_proposal({
                "kind": "desk_pause_review",
                "status": "auto_approved",
                "evidence": {
                    "trade_ids": ids,
                    "streak_len": guard["streak_len"],
                    "total_pnl": guard["total_pnl"],
                    "stop_like_count": guard["stop_like_count"],
                },
                "summary": summary + " New entries are stopped until manually resumed.",
                "review": guard["review"],
            })
        logger.warning(f"[Raven] DESK LOSS GUARD ACTIVE: {summary}")

    # ── Shadow-tracking excluded pairs -- automatic, evidence-based reinclusion ──
    def track_shadow_entry(self, symbol: str, decision: dict, current_price: float) -> None:
        """A setup that would have been a real entry, blocked only by an
        exclusion (see PlaybookEngine.evaluate's would_be_stop/would_be_atr) --
        track it as a hypothetical position so real evidence, not just hope,
        can justify bringing the pair back. One shadow position per pair at
        a time, same as the real 'no duplicate position' rule."""
        setup = decision.get("setup") or {}
        playbook = setup.get("playbook")
        direction = setup.get("direction")
        stop_price = decision.get("would_be_stop")
        atr = decision.get("would_be_atr")
        if not playbook or not direction or not stop_price:
            return

        shadows = self.store.get_meta("shadow_positions", [])
        if any(s["symbol"] == symbol and s["playbook"] == playbook for s in shadows):
            return

        entry_fill = costs.entry_fill_price(current_price, direction)
        sl_distance = abs(entry_fill - stop_price)
        if sl_distance <= 0:
            return
        if direction == "buy":
            tp1 = entry_fill + RiskManagerAgent.TP1_R * sl_distance
            tp2 = entry_fill + RiskManagerAgent.TP2_R * sl_distance
        else:
            tp1 = entry_fill - RiskManagerAgent.TP1_R * sl_distance
            tp2 = entry_fill - RiskManagerAgent.TP2_R * sl_distance

        shadows.append({
            "symbol": symbol, "playbook": playbook, "action": direction,
            "entry_price": round(entry_fill, 6), "sl": round(stop_price, 6),
            "tp1": round(tp1, 6), "tp2": round(tp2, 6),
            "sl_distance": round(sl_distance, 6), "atr": atr,
            "tp1_done": False,
            "high_water": round(entry_fill, 6), "low_water": round(entry_fill, 6),
            "opened_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        })
        self.store.set_meta("shadow_positions", shadows)
        logger.info(f"[Raven] Shadow-tracking {symbol}/{playbook} started (excluded pair)")

    def _resolve_shadow(self, s: dict, price: float) -> tuple[str, float] | None:
        """Mirrors ScannerAgent._manage_long/_manage_short: TP1 -> breakeven
        -> chandelier trail -> TP2, plus the same 4h time-stop -- so a shadow
        position measures exactly what the real system would have done.
        Mutates `s` in place for intermediate states (TP1 fill, trail moves);
        returns (reason, exit_price) only once the position is fully closed."""
        action = s["action"]
        atr = s.get("atr") or (s["sl_distance"] / RiskManagerAgent.ATR_SL_MULTIPLIER)

        if action == "buy":
            if s.get("tp1") and not s.get("tp1_done") and price >= s["tp1"]:
                s["tp1_done"] = True
                s["sl"] = s["entry_price"]
                return None
            if s.get("tp1_done"):
                s["high_water"] = max(s.get("high_water", price), price)
                trail = s["high_water"] - self.SHADOW_TRAIL_ATR_MULT * atr
                if trail > s["sl"]:
                    s["sl"] = round(trail, 6)
            if price <= s["sl"]:
                reason = "stop_loss" if not s.get("tp1_done") else (
                    "protective_stop" if s["sl"] <= s["entry_price"] else "trail_stop")
                return reason, s["sl"]
            if price >= s["tp2"]:
                return "take_profit", s["tp2"]
        else:
            if s.get("tp1") and not s.get("tp1_done") and price <= s["tp1"]:
                s["tp1_done"] = True
                s["sl"] = s["entry_price"]
                return None
            if s.get("tp1_done"):
                s["low_water"] = min(s.get("low_water", price), price)
                trail = s["low_water"] + self.SHADOW_TRAIL_ATR_MULT * atr
                if trail < s["sl"]:
                    s["sl"] = round(trail, 6)
            if price >= s["sl"]:
                reason = "stop_loss" if not s.get("tp1_done") else (
                    "protective_stop" if s["sl"] >= s["entry_price"] else "trail_stop")
                return reason, s["sl"]
            if price <= s["tp2"]:
                return "take_profit", s["tp2"]

        if not s.get("tp1_done"):
            opened = datetime.strptime(s["opened_at"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            elapsed = (datetime.now(timezone.utc) - opened).total_seconds()
            if elapsed >= self.SHADOW_TIME_STOP_SEC:
                gross = (price - s["entry_price"]) if action == "buy" else (s["entry_price"] - price)
                if gross < self.SHADOW_TIME_STOP_MIN_R * s["sl_distance"]:
                    return "time_stop", price
        return None

    def update_shadow_positions(self, data_manager) -> None:
        """Called once per scan cycle. Resolves any shadow position whose
        hypothetical exit has been hit, records an honest (fee/slippage-
        adjusted) R-multiple, and checks whether the evidence now justifies
        automatically lifting the real exclusion."""
        shadows = self.store.get_meta("shadow_positions", [])
        if not shadows:
            return
        results = self.store.get_meta("shadow_results", [])
        remaining = []
        for s in shadows:
            ticker = data_manager.fetch_ticker(s["symbol"])
            if ticker is None:
                remaining.append(s)
                continue
            outcome = self._resolve_shadow(s, ticker["last"])
            if outcome is None:
                remaining.append(s)
                continue
            reason, exit_level = outcome
            exit_fill = costs.exit_fill_price(exit_level, s["action"], reason)
            gross = (exit_fill - s["entry_price"]) if s["action"] == "buy" else (s["entry_price"] - exit_fill)
            fee_drag = costs.taker_fee(s["entry_price"]) + costs.taker_fee(exit_fill)
            net = gross - fee_drag
            r_multiple = round(net / s["sl_distance"], 3) if s["sl_distance"] else 0.0
            results.append({
                "symbol": s["symbol"], "playbook": s["playbook"], "r_multiple": r_multiple,
                "reason": reason,
                "closed_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            })
            logger.info(f"[Raven] Shadow trade resolved {s['symbol']}/{s['playbook']}: "
                       f"{reason} ({r_multiple:+.2f}R)")
        self.store.set_meta("shadow_positions", remaining)
        self.store.set_meta("shadow_results", results[-500:])
        self._maybe_reinclude(results)

    def _resolve_hypothesis_shadow(self, pos: dict, price: float) -> tuple[str, float] | None:
        action = pos["action"]
        if action == "buy":
            if price <= pos["sl"]:
                return "stop_loss", pos["sl"]
            if price >= pos["tp"]:
                return "take_profit", pos["tp"]
        else:
            if price >= pos["sl"]:
                return "stop_loss", pos["sl"]
            if price <= pos["tp"]:
                return "take_profit", pos["tp"]

        opened = datetime.strptime(pos["opened_at"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        if (datetime.now(timezone.utc) - opened).total_seconds() >= self.HYPOTHESIS_WATCH_TIME_STOP_SEC:
            return "time_stop", price
        return None

    def _hypothesis_observation_stats(self) -> dict:
        results = self.store.get_meta("hypothesis_shadow_results", []) or []
        stats = {}
        for rec in results:
            key = str(rec.get("proposal_id"))
            row = stats.setdefault(key, {"trades": 0, "wins": 0, "losses": 0, "net_r": 0.0})
            r = float(rec.get("r_multiple") or 0)
            row["trades"] += 1
            row["net_r"] = round(row["net_r"] + r, 3)
            if r > 0:
                row["wins"] += 1
            else:
                row["losses"] += 1
        for row in stats.values():
            row["win_rate"] = round(row["wins"] / row["trades"] * 100, 1) if row["trades"] else 0.0
        return stats

    def observe_hypotheses(self, symbol: str, price: float, dfs: dict,
                           base_decision: dict, atr: float | None = None) -> None:
        """Paper-observe Raven-approved hypotheses. This never opens,
        closes, or edits a real exchange order; it only records hypothetical
        entries/exits so a proposal can earn trust before live activation."""
        watched = [
            w for w in (self.store.get_meta("watched_hypotheses", []) or [])
            if w.get("status") == "watching" and w.get("strategy")
        ]
        if not watched or price <= 0:
            return

        shadows = self.store.get_meta("hypothesis_shadow_positions", []) or []
        results = self.store.get_meta("hypothesis_shadow_results", []) or []
        remaining = []
        changed = False

        for pos in shadows:
            if pos.get("symbol") != symbol:
                remaining.append(pos)
                continue
            outcome = self._resolve_hypothesis_shadow(pos, price)
            if outcome is None:
                remaining.append(pos)
                continue
            reason, exit_level = outcome
            exit_fill = costs.exit_fill_price(exit_level, pos["action"], reason)
            gross = (exit_fill - pos["entry_price"]) if pos["action"] == "buy" else (pos["entry_price"] - exit_fill)
            fee_drag = costs.taker_fee(pos["entry_price"]) + costs.taker_fee(exit_fill)
            net = gross - fee_drag
            r_multiple = round(net / pos["risk_per_unit"], 3) if pos.get("risk_per_unit") else 0.0
            results.append({
                "proposal_id": pos["proposal_id"],
                "symbol": symbol,
                "action": pos["action"],
                "entry_price": pos["entry_price"],
                "exit_price": round(exit_fill, 6),
                "reason": reason,
                "r_multiple": r_multiple,
                "opened_at": pos["opened_at"],
                "closed_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            })
            changed = True
            logger.info(f"[Raven] Hypothesis shadow closed #{pos['proposal_id']} "
                       f"{symbol}: {reason} ({r_multiple:+.2f}R)")

        open_keys = {(p.get("proposal_id"), p.get("symbol")) for p in remaining}
        snapshot = strategy_rules.build_snapshot(dfs)
        for item in watched:
            proposal_id = item["proposal_id"]
            if (proposal_id, symbol) in open_keys:
                continue
            strategy = item["strategy"]
            scope = strategy.get("symbols") or []
            if scope and symbol not in scope:
                continue
            matched, details = strategy_rules.strategy_matches(strategy, price, snapshot)
            if not matched:
                continue
            action = strategy.get("action", "buy")
            sl_distance = max(float(atr or 0), price * 0.003) * RiskManagerAgent.ATR_SL_MULTIPLIER
            tp_distance = max(float(atr or 0), price * 0.003) * RiskManagerAgent.ATR_TP_MULTIPLIER
            if action == "buy":
                sl, tp = price - sl_distance, price + tp_distance
            else:
                sl, tp = price + sl_distance, price - tp_distance
            entry = costs.entry_fill_price(price, action)
            remaining.append({
                "proposal_id": proposal_id,
                "symbol": symbol,
                "action": action,
                "entry_price": round(entry, 6),
                "sl": round(sl, 6),
                "tp": round(tp, 6),
                "risk_per_unit": round(sl_distance, 6),
                "details": details,
                "opened_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            })
            changed = True
            logger.info(f"[Raven] Hypothesis shadow opened #{proposal_id} "
                       f"{symbol} {action.upper()} @ {entry:.6f}")

        if changed:
            self.store.set_meta("hypothesis_shadow_positions", remaining[-200:])
            self.store.set_meta("hypothesis_shadow_results", results[-500:])

    def _maybe_reinclude(self, results: list[dict]) -> None:
        excluded = {tuple(pair) for pair in self.store.load_symbol_exclusions()}
        if not excluded:
            return
        by_pair: dict[tuple, list] = {}
        for r in results:
            by_pair.setdefault((r["symbol"], r["playbook"]), []).append(r)

        for pair, records in by_pair.items():
            if pair not in excluded:
                continue
            recent = records[-self.SHADOW_MIN_TRADES:]
            if len(recent) < self.SHADOW_MIN_TRADES:
                continue
            gross_win = sum(r["r_multiple"] for r in recent if r["r_multiple"] > 0)
            gross_loss = abs(sum(r["r_multiple"] for r in recent if r["r_multiple"] <= 0))
            pf = gross_win / gross_loss if gross_loss > 0 else (999.0 if gross_win > 0 else 0.0)
            if pf <= self.SHADOW_PF_ABOVE:
                continue
            symbol, playbook = pair
            self.store.remove_symbol_exclusion(symbol, playbook)
            self.store.add_raven_proposal({
                "kind": "reinclusion",
                "symbol": symbol,
                "playbook": playbook,
                "status": "auto_approved",
                "evidence": {"shadow_trades": len(recent), "profit_factor": round(pf, 2)},
                "summary": f"{symbol} / {playbook}: automatically reinstated—"
                          f"{len(recent)} shadow trades, PF {pf:.2f}",
            })
            logger.warning(f"[Raven] AUTO-REINCLUDED {symbol}/{playbook} -- "
                          f"shadow PF {pf:.2f} over {len(recent)} trades")

    def _snapshot_regimes(self, state: dict) -> None:
        """One row per symbol per day — cheap, enough granularity for
        regime-mix drift detection, no need for per-scan logging."""
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        market_data = state.get("market_data", {})
        for symbol in self.symbols:
            regime = (market_data.get(symbol) or {}).get("regime")
            if regime:
                self.store.add_regime_snapshot(ts, symbol, regime)

    # ── snapshot for /api/raven ──
    def snapshot(self) -> dict:
        llm_health = self.llm.health() if self.llm else {
            "enabled": False, "calls_today": 0, "daily_limit_hint": 0, "circuit_tripped": [],
        }
        return {
            "mode": "order_flow_gate",
            "last_run": self.last_run_summary,
            "proposals": self.store.load_raven_proposals(),
            "symbol_exclusions": self.store.load_symbol_exclusion_records(active_only=True),
            "max_symbol_exclusions": self._max_active_exclusions(),
            "watched_hypotheses": self.store.get_meta("watched_hypotheses", []) or [],
            "hypothesis_shadow_positions": self.store.get_meta("hypothesis_shadow_positions", []) or [],
            "hypothesis_observation_stats": self._hypothesis_observation_stats(),
            "last_orderflow": self.store.get_meta("raven_last_orderflow", {}) or {},
            "orderflow_monitor": dict(self._orderflow_monitor),
            "orderflow_monitor_health": {
                **self._orderflow_monitor_health,
                "symbols_total": len(self.symbols),
            },
            "desk_loss_guard": self.store.get_meta("desk_loss_guard", {"active": False}),
            "llm": llm_health,
        }

    # ── human approval workflow ──
    async def decide_proposal(self, proposal_id: int, action: str) -> dict | None:
        if action not in ("approve", "reject"):
            return None
        existing = next((p for p in self.store.load_raven_proposals()
                         if p.get("id") == proposal_id), None)
        if not existing:
            return None

        proposal = self.store.update_raven_proposal(
            proposal_id, status="approved" if action == "approve" else "rejected"
        )
        if not proposal:
            return None
        if action == "approve" and proposal.get("kind") in ("symbol_exclusion", "review_flag"):
            active = self.store.load_symbol_exclusions()
            pair = [proposal["symbol"], proposal["playbook"]]
            if pair not in active and len(active) >= self._max_active_exclusions():
                proposal = self.store.update_raven_proposal(
                    proposal_id,
                    status="blocked_limit",
                    effect=f"Not applied: exclusion cap reached ({self._max_active_exclusions()})."
                )
                logger.warning(f"[Raven] Exclusion blocked by cap: {proposal['symbol']}/{proposal['playbook']}")
                return proposal
            ttl_days = self.store._exclusion_ttl_days()
            self.store.add_symbol_exclusion(
                proposal["symbol"], proposal["playbook"],
                ttl_days=ttl_days, source=proposal.get("kind"), proposal_id=proposal_id,
            )
            expires_at = next(
                (r.get("expires_at") for r in self.store.load_symbol_exclusion_records()
                 if r["symbol"] == proposal["symbol"] and r["playbook"] == proposal["playbook"]),
                None,
            )
            proposal = self.store.update_raven_proposal(
                proposal_id,
                effect=f"New entries for {proposal['symbol']} / {proposal['playbook']} blocked until {expires_at}.",
                expires_at=expires_at,
            )
            logger.info(f"[Raven] Temporary exclusion approved: {proposal['symbol']}/{proposal['playbook']} until {expires_at}")
        return proposal
