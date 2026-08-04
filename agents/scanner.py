"""
Scanner Engine — continuously scans all tracked symbols across 3 timeframes.
Produces a ranked signal list and updates the global system state.

Honesty contract:
- a symbol whose data cannot be fetched is marked STALE and skipped, never
  analyzed on fabricated data;
- open positions accrue funding and can be liquidated;
- SL/TP fills happen at their levels with slippage, not at the polled price.
"""
import asyncio
import os
import time
from datetime import datetime, timezone
from loguru import logger
from utils.data_manager import DataManager, SYMBOLS
from utils import costs
from utils import strategy_b
from utils import strategy_rules
from utils.stats import playbook_stats
from utils.mood import build_fear_greed
from utils.liquidity_zones import liquidity_zones
from utils.post_trade import summarize_post_trade
from utils.telegram_notifier import notify_telegram
from utils.strategy_version import (
    current_strategy_version,
    ensure_strategy_version_state,
    versioned_trades,
)
from utils.ai_pipeline import (
    APPROVED_TRADE_DECISION,
    fallback_market_decision,
    market_allows_action,
    market_decision_is_valid,
    action_to_direction,
    normalize_symbol,
)
from utils.market_brief import build_market_brief


class ScannerAgent:
    """Runs the never-stopping multi-symbol scan loop."""

    SCAN_INTERVAL = 60  # seconds between full scans

    def __init__(self, data_manager: DataManager,
                 chart_watcher, indicator_analyst, news_analyst,
                 chief_trader, position_manager, state: dict,
                 playbook_engine=None, news_classifier=None,
                 live_mode: bool = False, symbols: list | None = None,
                 raven=None, ai_council=None, gatekeeper=None):
        self.dm               = data_manager
        self.chart_watcher    = chart_watcher
        self.indicator_analyst= indicator_analyst
        self.news_analyst     = news_analyst
        self.chief_trader     = chief_trader
        self.position_manager = position_manager
        self.engine           = playbook_engine
        self.news_classifier  = news_classifier
        self.state            = state
        self.running          = False
        self.scan_count       = 0
        self.live_mode        = live_mode
        self.symbols          = symbols or SYMBOLS
        self.raven            = raven
        self.ai_council       = ai_council
        self.gatekeeper       = gatekeeper
        self._strategy_b_market_context: dict | None = None
        self._pending_validations: dict[str, asyncio.Task] = {}
        # Same (symbol, action, source, playbook) key as _validation_key --
        # a REJECT/PIVOT/no-quorum verdict doesn't change the underlying
        # support/resistance structure in the next 60-100s, so re-asking
        # the AI committee every scan cycle just burns the shared free
        # OpenRouter budget on an answer that won't change. Cleared only by
        # time, not by a new scan (the setup itself may still be valid).
        self._pretrade_cooldown_until: dict[str, float] = {}
        self._pretrade_blocks: dict[str, dict] = self._load_pretrade_blocks()
        self._expire_stale_pending_validations()
        self._seed_pretrade_blocks_from_history()
        self._seed_symbol_cooldowns_from_history()
        # Consecutive REJECT/PIVOT/no-quorum verdicts for the same (symbol,
        # playbook) -- a cooldown alone re-asks the identical question every
        # N minutes forever if the setup stays structurally valid; after
        # AI_COUNCIL_REJECT_STREAK_LIMIT in a row this raises a review_flag
        # (see RavenAgent.flag_ai_validation_streak) that pauses the pair at
        # the engine level, same as a real loss streak would.
        self._ai_reject_streaks: dict[tuple, int] = {}
        # Consecutive INFRASTRUCTURE failures (timeouts / zero valid votes /
        # empty model pool) per validation key. An infra failure is not a
        # trading opinion: it never starts a cooldown, the candidate is simply
        # retried next scan. After AI_COUNCIL_INFRA_FALLBACK_AFTER failures in
        # a row the desk trades on its own deterministic gates (engine + risk
        # manager already fully approved the candidate) instead of staying
        # frozen for as long as the free-model pool happens to be down.
        self._ai_infra_failures: dict[str, int] = {}

        if not market_decision_is_valid(self.state.get("market_decision")):
            self.state["market_decision"] = fallback_market_decision(
                "startup_waiting_for_ai_market_analysis", self.symbols, "WAIT"
            )

    async def start(self):
        """Start the continuous scan loop."""
        self.running = True
        logger.info("Scanner started. Scanning {} symbols every {}s".format(
            len(self.symbols), self.SCAN_INTERVAL))
        # First scan immediately after startup
        await asyncio.sleep(2)
        while self.running:
            await self._full_scan()
            self.scan_count += 1
            self.state["scan_count"] = self.scan_count
            logger.info(f"Scan #{self.scan_count} complete. Next in {self.SCAN_INTERVAL}s.")
            await asyncio.sleep(self.SCAN_INTERVAL)

    async def _full_scan(self):
        """Scan all symbols sequentially (rate-limit safe)."""
        self.state["system_status"] = "scanning"
        self.chief_trader.ensure_daily_anchor()

        # Fetch global news once per scan cycle
        logger.info("Fetching global crypto news...")
        news = self.dm.fetch_news()
        await self._classify_news_with_llm(news)
        news_report = self.news_analyst.analyze(news)
        self.state["news_report"] = news_report
        self.state["news_headlines"] = [
            {"title": n.get("title"), "sentiment": n.get("sentiment", 0.0)}
            for n in (news or []) if n.get("title")
        ][:12]
        self.state["ai_council"] = {"enabled": False, "reason": "replaced_by_strategy_b_gatekeeper"}

        # Update open positions P&L against latest prices
        await self._update_open_positions()

        # Live mode: catch any real Bybit position we don't recognize —
        # alert only, never touched automatically (see LiveTradingAgent.reconcile_orphans).
        # Offloaded to a thread: it's a blocking HTTP call and must never
        # freeze the event loop (and with it, /api/state and every other
        # open position's monitoring) while it runs.
        if self.live_mode and hasattr(self.chief_trader, "reconcile_orphans"):
            known = {p["symbol"] for p in self.position_manager.open_positions}
            try:
                await asyncio.to_thread(self.chief_trader.reconcile_orphans, known)
            except Exception as e:
                logger.error(f"[Scanner] reconcile_orphans failed: {e}")

        if self.chief_trader.store:
            ensure_strategy_version_state(self.chief_trader.store, self.state)
        self.state["strategy_version"] = current_strategy_version()
        current_closed = versioned_trades(self.position_manager.closed_positions)
        self.state["closed_trades_current_version"] = current_closed

        # Honest per-playbook stats drive trading rights (see engine demotion)
        self._pb_stats = playbook_stats(self.position_manager.closed_positions)
        self.state["playbook_stats"] = self._pb_stats

        # Cheap, no-LLM review-flag check -- reacts to a losing pair far
        # sooner than Raven's 15-trade exclusion bar. Runs every cycle in
        # BOTH paper and live (unlike raven_daily_cycle, which is gated off
        # in live -- see main.py's lifespan()).
        if self.raven:
            try:
                self.raven.check_recent_performance(self.state)
                self.state["desk_loss_guard"] = self.chief_trader.store.get_meta(
                    "desk_loss_guard", {"active": False}
                ) if self.chief_trader.store else {"active": False}
            except Exception as e:
                logger.error(f"[Scanner] check_recent_performance failed: {e}")
            try:
                self.raven.update_shadow_positions(self.dm)
            except Exception as e:
                logger.error(f"[Scanner] update_shadow_positions failed: {e}")

        # Raven-approved symbol/playbook exclusions (see playbook_engine.evaluate)
        raw_exclusions = self.chief_trader.store.get_meta("symbol_exclusions", []) if self.chief_trader.store else []
        self._symbol_exclusions = {tuple(pair) for pair in (raw_exclusions or [])}

        # Pairs with a review_flag still awaiting the user's decision -- a
        # purely protective pause, reverts the instant the user rejects it
        # (rebuilt fresh every cycle, same pattern as _symbol_exclusions above)
        self._pending_review_flags = {
            (p.get("symbol"), p.get("playbook"))
            for p in (self.raven.store.load_raven_proposals() if self.raven else [])
            if p.get("kind") == "review_flag" and p.get("status") == "pending"
        }

        strategy = self.state.get("strategy", {})
        if strategy:
            strategy["matched_symbols"] = []
            self._check_strategy_expiry(strategy)

        signals = []
        stale_symbols = []
        self._refresh_strategy_b_market_context()

        for idx, symbol in enumerate(self.symbols):
            self.state["scan_progress"] = {"current": symbol, "index": idx + 1, "total": len(self.symbols)}
            logger.info(f"[Scanner] Scanning {symbol} ({idx+1}/{len(self.symbols)})...")

            try:
                signal = await self._scan_symbol(symbol, news_report, execute=False)
                signals.append(signal)
                self.state["market_data"][symbol] = signal
                if signal.get("stale"):
                    stale_symbols.append(symbol)
            except Exception as e:
                logger.error(f"[Scanner] Error scanning {symbol}: {e}")
                stale_symbols.append(symbol)

            # Small delay between symbol fetches (rate limit)
            await asyncio.sleep(0.5)

        # Rank first, execute second. Sequential symbol order must never decide
        # which otherwise-valid setup receives the desk's risk budget.
        signals.sort(key=lambda s: s.get("opportunity_score", 0), reverse=True)
        await self._execute_ranked_candidates(signals)
        for signal in signals:
            if not signal.get("stale"):
                self._journal(signal)
        self.state["signals"] = signals
        self.state["data_health"] = {
            "mode": "mock" if self.dm.mock_mode else "live",
            "exchange": getattr(self.dm, "exchange_id", "unknown"),
            "stale_symbols": stale_symbols,
            "news_available": news_report.get("available", False),
            "news_source": self.dm.last_news_source,
        }
        self.state["system_status"] = "idle"

    async def _classify_news_with_llm(self, news: list | None) -> None:
        """Overwrite sentiment only for headlines the LLM actually scored;
        unclassified/failed/deduped headlines keep DataManager's keyword
        score. NewsAnalystAgent.analyze() itself never changes — it stays
        the single deterministic aggregator regardless of where each
        headline's sentiment came from."""
        if not news or not self.news_classifier:
            return
        titles = [n.get("title", "") for n in news if n.get("title")]
        if not titles:
            return
        try:
            scored = await self.news_classifier.classify_news_sentiment(titles)
        except Exception as e:
            logger.warning(f"[Scanner] LLM news classification failed, keeping keyword scores: {e}")
            return
        if not scored:
            return
        for item in news:
            title = item.get("title")
            if title in scored:
                item["sentiment"] = scored[title]

    def _journal(self, signal: dict):
        """Decision journal: every verdict is answerable after the fact."""
        store = self.chief_trader.store
        if not store:
            return
        decision = signal.get("decision") or {}
        detail_keys = (
            "direction",
            "level",
            "level_quality",
            "trigger_15m",
            "market_context",
            "raven_orderflow",
            "raven_orderflow_entry",
            "execution_quality",
            "selection_score",
            "risk_multiplier",
            "entry_drift_pct",
            "post_orderflow_drift_pct",
            "stop_price",
            "tp_grid",
            "take_profits",
            "risk_denial",
        )
        details = {
            key: decision[key]
            for key in detail_keys
            if decision.get(key) is not None
        }
        if details:
            details.update({
                "selection_status": signal.get("selection_status"),
                "trade_opened": bool(signal.get("trade_opened")),
                "opportunity_score": signal.get("opportunity_score"),
            })
            # A fully-formed setup (stop and grid computed) that did NOT
            # become a trade is a shadow candidate: scripts/shadow_outcomes.py
            # replays these from candles to compare rejected vs allowed
            # signals without risking money.
            if details.get("stop_price") is not None and not details["trade_opened"]:
                details["shadow_candidate"] = True
        store.add_journal({
            "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "symbol": signal["symbol"],
            "action": signal.get("action", "hold"),
            "reason": signal.get("hold_reason"),
            "regime": signal.get("regime"),
            "playbook": signal.get("playbook"),
            "confidence": signal.get("confidence", 0),
            "price": signal.get("price", 0),
            "details": details or None,
        })

    def _stale_signal(self, symbol: str, stale_parts: list[str]) -> dict:
        """Honest placeholder for a symbol without fresh data — no analysis,
        no trade, clearly labelled."""
        logger.warning(f"[Scanner] {symbol} STALE — missing: {', '.join(stale_parts)}")
        return {
            "symbol": symbol,
            "stale": True,
            "stale_parts": stale_parts,
            "price": 0,
            "change_24h": 0,
            "volume_24h": 0,
            "action": "hold",
            "confidence": 0,
            "opportunity_score": 0,
            "mtf_confluence": False,
            "scores": {},
            "chart": {},
            "indicators": {},
            "series": {},
            "atr": 0,
            "trade_opened": False,
            "strategy_match": False,
        }

    async def _scan_symbol(self, symbol: str, news_report: dict,
                           execute: bool = True) -> dict:
        """Full MTF analysis for one symbol (closed candles only)."""
        dfs = {}
        for tf in ['15m', '1h', '4h']:
            # 250 bars: enough for EMA200/ADX on 4h and stable percentile ranks
            dfs[tf] = self.dm.fetch_ohlcv(symbol, tf, limit=250)

        missing = [tf for tf, df in dfs.items() if df is None]
        ticker = self.dm.fetch_ticker(symbol)
        if ticker is None:
            missing.append("ticker")
        if missing:
            return self._stale_signal(symbol, missing)

        current_price = ticker['last']

        # Chart Watcher / Indicator Analyst per timeframe (UI chips + Flash rules)
        cw_results = {tf: self.chart_watcher.analyze(df) for tf, df in dfs.items()}
        ia_results = {tf: self.indicator_analyst.analyze(df) for tf, df in dfs.items()}

        # Get ATR from 1h for risk sizing
        atr_1h = ia_results['1h'].get("atr", 0)

        # Swing high/low + equal-highs/lows (stop-hunt liquidity pools) on
        # 1h -- feeds AI Council context only, doesn't touch stop/size math
        liquidity = liquidity_zones(dfs['1h'])

        # Decision core: Regime (4h) → Setup (1h) → Trigger (15m)
        decision, reject_reason = strategy_b.evaluate_symbol(
            symbol=symbol,
            df_1h=dfs["1h"],
            df_4h=dfs["4h"],
            price=current_price,
            df_15m=dfs["15m"],
            benchmark_return_pct=(self._strategy_b_market().get("btc_15m_return_pct")),
        )
        if decision is None:
            decision = {
                "action": "hold",
                "symbol": symbol,
                "source": "strategy_b",
                "playbook": "strategy_b",
                "hold_reason": f"strategy_b_{reject_reason}",
                "confidence": 0,
                "scores": {},
            }
        else:
            decision = {
                **decision,
                "symbol": symbol,
                "regime": {"regime": f"4h_{decision.get('trend_4h', 'FLAT').lower()}"},
                "scores": {"strategy_b_score": decision.get("score")},
            }

        if decision["action"] != "hold":
            decision = self._apply_strategy_b_profitability_rules(decision)

        if self.raven and decision["action"] != "hold":
            try:
                raven_vote = await asyncio.to_thread(
                    self.raven.assess_order_flow,
                    symbol,
                    decision,
                    current_price,
                )
                base_confidence = float(decision.get("confidence") or 0)
                adjusted_confidence = max(
                    0.0,
                    min(1.0, base_confidence + float(raven_vote.get("confidence_delta") or 0)),
                )
                decision = {
                    **decision,
                    "confidence": round(adjusted_confidence, 4),
                    "raven_orderflow": {
                        **raven_vote,
                        "confidence_before": round(base_confidence, 4),
                        "confidence_after": round(adjusted_confidence, 4),
                    },
                }
                self.state["raven_orderflow_last"] = decision["raven_orderflow"]
                if not raven_vote.get("trade_allowed", False):
                    decision.update({
                        "action": "hold",
                        "hold_reason": raven_vote.get(
                            "reason", "orderflow_not_confirmed"
                        ),
                        "confidence": 0,
                    })
                else:
                    decision = self._apply_execution_quality(decision)
                    if not decision["execution_quality"]["passed"]:
                        decision.update({
                            "action": "hold",
                            "hold_reason": "strategy_b_execution_quality_below_min",
                            "confidence": 0,
                        })
            except Exception as e:
                logger.error(f"[Raven] order-flow assessment failed for {symbol}: {e}")
                if self.live_mode and os.getenv("B_REQUIRE_ORDERFLOW", "1") == "1":
                    decision = {
                        **decision,
                        "action": "hold",
                        "hold_reason": "orderflow_unavailable",
                        "confidence": 0,
                    }
        elif (decision["action"] != "hold" and self.live_mode
              and os.getenv("B_REQUIRE_ORDERFLOW", "1") == "1"):
            decision = {
                **decision,
                "action": "hold",
                "hold_reason": "orderflow_required_but_not_configured",
                "confidence": 0,
            }

        guard = self._desk_loss_guard()
        if decision["action"] != "hold" and guard.get("active"):
            logger.warning(f"[Scanner] Entry blocked by desk loss guard on {symbol}: "
                           f"{guard.get('streak_len')} losses in a row")
            decision = {
                **decision,
                "action": "hold",
                "hold_reason": "desk_loss_guard",
                "source": "desk_loss_guard",
                "loss_guard": guard,
                "confidence": 0,
            }

        if decision["action"] != "hold" and self._strategy_pause_active(decision):
            decision = {
                **decision,
                "action": "hold",
                "hold_reason": "strategy_stop_loss_cooldown",
                "confidence": 0,
            }

        if decision["action"] != "hold" and self._symbol_pause_active(decision):
            decision = {
                **decision,
                "action": "hold",
                "hold_reason": "symbol_stop_loss_cooldown",
                "confidence": 0,
            }

        trade = None
        if decision["action"] != "hold" and current_price > 0:
            risk_preview = self._risk_preview(decision, current_price, atr_1h)
            if risk_preview.get("status") != "approved":
                decision = {
                    **decision,
                    "action": "hold",
                    "hold_reason": "risk_denied",
                    "risk_denial": risk_preview.get("reason"),
                    "confidence": 0,
                }
            else:
                gate = await self._gatekeeper_check(
                    decision=decision,
                    risk_preview=risk_preview,
                    news_report=news_report,
                    chart=cw_results,
                    indicators=ia_results,
                    liquidity=liquidity,
                )
                if not gate.get("allowed", True):
                    decision = {
                        **decision,
                        "action": "hold",
                        "hold_reason": "ai_veto",
                        "gatekeeper": gate,
                        "confidence": 0,
                    }
                else:
                    decision = {
                        **decision,
                        "gatekeeper": gate,
                        "ai_validation": {
                            "decision": APPROVED_TRADE_DECISION,
                            "reason": gate.get("reason", "strategy_b_gatekeeper_allow"),
                            "confidence": gate.get("confidence", 0),
                        },
                    }
                    if execute:
                        trade = await self._execute_strategy_b_candidate(
                            decision, current_price, atr_1h
                        )
                    if execute and not trade:
                        decision = {
                            **decision,
                            "action": "hold",
                            "hold_reason": "execution_denied",
                            "confidence": 0,
                        }

        opp_score = decision.get("selection_score", decision.get("expected_value_r", 0))

        return {
            "symbol": symbol,
            "stale": False,
            "price": round(current_price, 6),
            "change_24h": ticker.get('change', 0),
            "volume_24h": ticker.get('volume', 0),
            "decision": decision,
            "action": decision["action"],
            "confidence": decision.get("confidence", 0),
            "opportunity_score": round(opp_score, 4),
            "mtf_confluence": decision.get("mtf_confluence", False),
            "regime": (decision.get("regime") or {}).get("regime"),
            "playbook": decision.get("playbook"),
            "hold_reason": decision.get("hold_reason"),
            "scores": decision.get("scores", {}),
            "chart": {
                "15m": cw_results["15m"],
                "1h":  cw_results["1h"],
                "4h":  cw_results["4h"],
            },
            "indicators": {
                "15m": ia_results["15m"],
                "1h":  ia_results["1h"],
                "4h":  ia_results["4h"],
            },
            "series": {
                tf: [round(float(v), 6) for v in dfs[tf]["close"].tail(80).tolist()]
                for tf in ['15m', '1h', '4h']
            },
            "atr": atr_1h,
            "liquidity": liquidity,
            "trade_opened": trade is not None,
            "trade_ready": decision.get("action") != "hold" and not execute,
            "strategy_match": decision.get("source") == "flash_strategy",
        }

    def _refresh_strategy_b_market_context(self) -> dict:
        try:
            df_btc_4h = self.dm.fetch_ohlcv("BTC/USDT", "4h", limit=250)
        except Exception as exc:
            logger.warning(f"[Strategy B] BTC market context unavailable: {exc}")
            df_btc_4h = None
        try:
            df_btc_15m = self.dm.fetch_ohlcv("BTC/USDT", "15m", limit=40)
        except Exception as exc:
            logger.warning(f"[Strategy B] BTC 15m benchmark unavailable: {exc}")
            df_btc_15m = None
        regime = strategy_b.market_regime_4h(df_btc_4h)
        context = {
            "symbol": "BTC/USDT",
            "timeframe": "4h",
            "regime": regime,
            "available": df_btc_4h is not None,
            "btc_15m_return_pct": strategy_b.benchmark_return_15m(df_btc_15m),
        }
        self._strategy_b_market_context = context
        self.state["strategy_b_market_context"] = context
        return context

    def _strategy_b_market(self) -> dict:
        return self._strategy_b_market_context or self._refresh_strategy_b_market_context()

    def _historical_strategy_b_expectancy(self, symbol: str) -> dict:
        outcomes = []
        for trade in self.position_manager.closed_positions:
            if trade.get("symbol") != symbol or trade.get("playbook") != "strategy_b":
                continue
            try:
                risk = float(trade.get("initial_risk_amount") or trade.get("risk_amount") or 0)
                pnl = float(trade.get("pnl") or 0)
            except (TypeError, ValueError):
                continue
            if risk > 0:
                outcomes.append(pnl / risk)
        return {
            "trades": len(outcomes),
            "expectancy_r": round(sum(outcomes) / len(outcomes), 4) if outcomes else None,
        }

    def _strategy_b_risk_policy(self, direction: str) -> dict:
        action = "buy" if direction.upper() == "LONG" else "sell"
        side_trades = [
            trade for trade in self.position_manager.closed_positions
            if trade.get("playbook") == "strategy_b" and trade.get("action") == action
        ]
        gross_win = sum(max(float(trade.get("pnl") or 0), 0.0) for trade in side_trades)
        gross_loss = sum(abs(min(float(trade.get("pnl") or 0), 0.0)) for trade in side_trades)
        profit_factor = gross_win / gross_loss if gross_loss > 0 else (999.0 if gross_win > 0 else 0.0)
        min_trades = int(os.getenv("B_FULL_RISK_MIN_TRADES", "20"))
        min_pf = float(os.getenv("B_FULL_RISK_MIN_PF", "1.10"))
        confirmed = len(side_trades) >= min_trades and profit_factor >= min_pf
        probation_multiplier = float(os.getenv("B_PROBATION_RISK_MULTIPLIER", "0.75"))
        return {
            "direction": direction.upper(),
            "confirmed": confirmed,
            "closed_trades": len(side_trades),
            "profit_factor": round(profit_factor, 3),
            "required_trades": min_trades,
            "required_profit_factor": min_pf,
            "risk_multiplier": 1.0 if confirmed else max(0.0, min(1.0, probation_multiplier)),
        }

    def _long_risk_policy(self) -> dict:
        """Backward-compatible alias for diagnostics using the old method."""
        return self._strategy_b_risk_policy("LONG")

    def _apply_strategy_b_profitability_rules(self, decision: dict) -> dict:
        market = self._strategy_b_market()
        direction = str(decision.get("direction") or "").upper()
        if not direction:
            direction = "LONG" if decision.get("action") == "buy" else "SHORT"
        if (os.getenv("B_LONG_MARKET_FILTER_ENABLED", "1") == "1"
                and direction == "LONG" and market.get("regime") == "BEARISH"):
            return {
                **decision,
                "action": "hold",
                "hold_reason": "strategy_b_btc_bearish_blocks_long",
                "market_context": market,
                "confidence": 0,
            }

        quality = decision.get("level_quality") or {}
        quality_score = float(quality.get("score", decision.get("confidence", 0.5)) or 0.5)
        model_ev = strategy_b.expected_value_r(
            quality_score,
            market_regime=market.get("regime", "UNKNOWN"),
            direction=direction,
        )
        empirical = self._historical_strategy_b_expectancy(decision.get("symbol", ""))
        min_empirical = int(os.getenv("B_EXPECTANCY_MIN_LIVE_TRADES", "8"))
        if empirical["trades"] >= min_empirical and empirical["expectancy_r"] is not None:
            weight = empirical["trades"] / (empirical["trades"] + 20.0)
            ranked_ev = (1.0 - weight) * model_ev + weight * empirical["expectancy_r"]
        else:
            ranked_ev = model_ev

        result = {
            **decision,
            "market_context": market,
            "model_expected_value_r": round(model_ev, 4),
            "empirical_expectancy": empirical,
            "expected_value_r": round(ranked_ev, 4),
        }
        risk_policy = self._strategy_b_risk_policy(direction)
        result["risk_multiplier"] = risk_policy["risk_multiplier"]
        result["strategy_b_risk_policy"] = risk_policy
        if direction == "LONG":
            result["long_risk_policy"] = risk_policy
        if ranked_ev < strategy_b.MIN_EXPECTANCY_R:
            result.update({
                "action": "hold",
                "hold_reason": "strategy_b_expectancy_below_min",
                "confidence": 0,
            })
        return result

    def _apply_execution_quality(self, decision: dict) -> dict:
        """Blend setup, 15m trigger and live tape into selection and sizing."""
        level_score = float(
            (decision.get("level_quality") or {}).get("score") or 0.0
        )
        trigger_score = float(
            (decision.get("trigger_15m") or {}).get("score") or 0.0
        )
        flow_score = float(
            (decision.get("raven_orderflow") or {}).get("quality_score") or 0.0
        )
        selection_score = (
            0.25 * level_score
            + 0.35 * trigger_score
            + 0.40 * flow_score
        )
        minimum = max(
            0.0,
            min(1.0, float(os.getenv("B_MIN_EXECUTION_QUALITY", "0.70"))),
        )
        passed = selection_score >= minimum

        policy = decision.get("strategy_b_risk_policy") or {}
        if policy.get("confirmed"):
            risk_multiplier = 1.0
        else:
            base = float(os.getenv("B_PROBATION_RISK_MULTIPLIER", "0.75"))
            bonus_start = float(os.getenv("B_QUALITY_RISK_BONUS_START", "0.65"))
            bonus = max(0.0, selection_score - bonus_start) * 0.75
            risk_multiplier = min(1.0, max(0.0, base + bonus))

        return {
            **decision,
            "selection_score": round(selection_score, 4),
            "execution_quality": {
                "level": round(level_score, 4),
                "trigger_15m": round(trigger_score, 4),
                "orderflow": round(flow_score, 4),
                "score": round(selection_score, 4),
                "minimum": round(minimum, 4),
                "passed": passed,
            },
            "risk_multiplier": round(risk_multiplier, 4),
        }

    async def _execute_strategy_b_candidate(self, decision: dict,
                                            current_price: float, atr_1h: float):
        mood = build_fear_greed(self.state)
        trade = await asyncio.to_thread(
            self.chief_trader.execute_trade,
            decision, current_price, atr_1h,
            self.position_manager.open_positions,
            mood.get("label"),
        )
        if trade:
            self.position_manager.add_position(trade)
            self.state["balance"] = self.chief_trader.balance
            self._notify_telegram(
                f"TRADE OPENED #{trade.get('id')} {trade.get('symbol')} "
                f"{str(trade.get('action')).upper()} @ {trade.get('entry_price')} | Strategy B"
            )
        return trade

    async def _execute_ranked_candidates(self, signals: list[dict]) -> None:
        limit = max(0, int(os.getenv("B_MAX_NEW_TRADES_PER_SCAN", "1")))
        max_drift_pct = max(0.0, float(os.getenv("B_MAX_ENTRY_DRIFT_PCT", "0.20")))
        opened = 0
        for signal in signals:
            if opened >= limit:
                if signal.get("trade_ready"):
                    signal["selection_status"] = "ranked_not_selected"
                continue
            if not signal.get("trade_ready"):
                continue
            decision = signal["decision"]
            ticker = self.dm.fetch_ticker(signal["symbol"])
            reference_price = float(signal["price"])
            fresh_price = float((ticker or {}).get("last") or 0)
            drift_pct = (
                abs(fresh_price - reference_price) / reference_price * 100
                if reference_price > 0 and fresh_price > 0 else float("inf")
            )
            if drift_pct > max_drift_pct:
                decision.update({
                    "action": "hold",
                    "hold_reason": "strategy_b_entry_drift",
                    "entry_drift_pct": round(drift_pct, 4) if drift_pct != float("inf") else None,
                    "confidence": 0,
                })
                signal.update({
                    "action": "hold",
                    "confidence": 0,
                    "hold_reason": "strategy_b_entry_drift",
                    "trade_ready": False,
                    "selection_status": "entry_drift_rejected",
                })
                continue
            signal["price"] = round(fresh_price, 6)
            decision["entry_drift_pct"] = round(drift_pct, 4)
            if self.raven and decision.get("raven_orderflow"):
                try:
                    fresh_vote = await asyncio.to_thread(
                        self.raven.assess_order_flow,
                        signal["symbol"],
                        decision,
                        fresh_price,
                    )
                except Exception as exc:
                    logger.error(
                        f"[Raven] entry-time order-flow refresh failed for "
                        f"{signal['symbol']}: {exc}"
                    )
                    fresh_vote = {
                        "trade_allowed": False,
                        "reason": "orderflow_entry_refresh_failed",
                    }
                if not fresh_vote.get("trade_allowed", False):
                    reason = fresh_vote.get("reason", "orderflow_entry_not_confirmed")
                    decision.update({
                        "action": "hold",
                        "hold_reason": reason,
                        "confidence": 0,
                        "raven_orderflow_entry": fresh_vote,
                    })
                    signal.update({
                        "action": "hold",
                        "confidence": 0,
                        "hold_reason": reason,
                        "trade_ready": False,
                        "selection_status": "entry_orderflow_rejected",
                    })
                    continue
                decision["raven_orderflow_entry"] = fresh_vote
                decision["raven_orderflow"] = fresh_vote
                decision = self._apply_execution_quality(decision)
                signal["decision"] = decision
                if not decision["execution_quality"]["passed"]:
                    reason = "strategy_b_execution_quality_below_min"
                    decision.update({
                        "action": "hold",
                        "hold_reason": reason,
                        "confidence": 0,
                    })
                    signal.update({
                        "action": "hold",
                        "confidence": 0,
                        "hold_reason": reason,
                        "trade_ready": False,
                        "selection_status": "entry_execution_quality_rejected",
                    })
                    continue

                # Order-flow confirmation now observes several snapshots. Get
                # the price again afterwards so a valid tape cannot turn into
                # a stale market order while the confirmation window runs.
                confirmed_ticker = self.dm.fetch_ticker(signal["symbol"])
                confirmed_price = float((confirmed_ticker or {}).get("last") or 0)
                post_flow_drift_pct = (
                    abs(confirmed_price - reference_price) / reference_price * 100
                    if reference_price > 0 and confirmed_price > 0 else float("inf")
                )
                if post_flow_drift_pct > max_drift_pct:
                    decision.update({
                        "action": "hold",
                        "hold_reason": "strategy_b_post_orderflow_drift",
                        "post_orderflow_drift_pct": (
                            round(post_flow_drift_pct, 4)
                            if post_flow_drift_pct != float("inf") else None
                        ),
                        "confidence": 0,
                    })
                    signal.update({
                        "action": "hold",
                        "confidence": 0,
                        "hold_reason": "strategy_b_post_orderflow_drift",
                        "trade_ready": False,
                        "selection_status": "post_orderflow_drift_rejected",
                    })
                    continue
                fresh_price = confirmed_price
                signal["price"] = round(fresh_price, 6)
                decision["post_orderflow_drift_pct"] = round(post_flow_drift_pct, 4)

            direction = str(decision.get("direction") or "").upper()
            level = float(decision.get("level") or 0)
            if direction in {"LONG", "SHORT"} and level > 0:
                fresh_levels = strategy_b.calc_trade_levels(
                    fresh_price,
                    direction,
                    level,
                    float(signal.get("atr") or 0),
                )
                if not fresh_levels:
                    decision.update({
                        "action": "hold",
                        "hold_reason": "strategy_b_fresh_levels_invalid",
                        "confidence": 0,
                    })
                    signal.update({
                        "action": "hold",
                        "confidence": 0,
                        "hold_reason": "strategy_b_fresh_levels_invalid",
                        "trade_ready": False,
                        "selection_status": "fresh_levels_rejected",
                    })
                    continue
                decision.update({
                    "stop_price": fresh_levels["stop"],
                    "stop_pct": fresh_levels["stop_pct"],
                    "tp_grid": fresh_levels["tp_grid"],
                })

            trade = await self._execute_strategy_b_candidate(
                decision, fresh_price, float(signal.get("atr") or 0)
            )
            if trade:
                opened += 1
                signal["trade_opened"] = True
                signal["trade_ready"] = False
                signal["selection_status"] = "selected_by_execution_quality"
            else:
                decision.update({
                    "action": "hold",
                    "hold_reason": "execution_denied",
                    "confidence": 0,
                })
                signal.update({
                    "action": "hold",
                    "confidence": 0,
                    "hold_reason": "execution_denied",
                    "trade_ready": False,
                    "selection_status": "execution_denied",
                })

    def _pretrade_validation_enabled(self) -> bool:
        return bool(self.ai_council and self.ai_council.health().get("enabled"))

    def _current_market_decision(self) -> dict:
        decision = self.state.get("market_decision")
        if market_decision_is_valid(decision):
            return decision
        fallback = fallback_market_decision(
            "market_decision_missing_or_expired", self.symbols, "WAIT"
        )
        self.state["market_decision"] = fallback
        if self.chief_trader.store:
            self.chief_trader.store.set_meta("market_decision", fallback)
        logger.warning("[AI MarketDecision] missing/expired -> WAIT")
        return fallback

    def _apply_market_decision_gate(self, symbol: str, decision: dict) -> dict:
        market_decision = self._current_market_decision()
        allowed, reason = market_allows_action(market_decision, symbol, decision.get("action"))
        if allowed:
            return {**decision, "market_decision": market_decision}
        logger.info(f"[AI Pipeline] Candidate blocked by MarketDecision: "
                    f"{symbol} {decision.get('action')} -> {reason}")
        return {
            **decision,
            "action": "hold",
            "hold_reason": reason,
            "market_decision": market_decision,
            "confidence": 0,
        }

    def _strategy_key(self, decision_or_trade: dict) -> str | None:
        source = decision_or_trade.get("source")
        playbook = decision_or_trade.get("playbook")
        strategy_name = decision_or_trade.get("strategy_name")
        if not (source or playbook or strategy_name):
            return None
        return ":".join([str(source or "-"), str(playbook or "-"), str(strategy_name or "-")])

    def _strategy_pause_active(self, decision: dict) -> bool:
        if not self.chief_trader.store:
            return False
        key = self._strategy_key(decision)
        if not key:
            return False
        pauses = self.chief_trader.store.get_meta("strategy_stop_cooldowns", {}) or {}
        pause = pauses.get(key)
        if not pause:
            return False
        try:
            until = float(pause.get("blocked_until") or 0)
        except (TypeError, ValueError):
            until = 0
        if until > time.time():
            logger.info(f"[AI Pipeline] Strategy paused after stop loss: {key} "
                        f"until {pause.get('blocked_until_utc')}")
            return True
        pauses.pop(key, None)
        self.chief_trader.store.set_meta("strategy_stop_cooldowns", pauses)
        return False

    def _pause_strategy_after_stop(self, trade: dict) -> None:
        if not self.chief_trader.store:
            return
        if trade.get("close_reason") not in {"stop_loss", "protective_stop", "liquidation"}:
            return
        key = self._strategy_key(trade)
        if not key:
            return
        minutes = int(os.getenv("STRATEGY_STOP_LOSS_COOLDOWN_MIN", "60"))
        blocked_until = time.time() + minutes * 60
        pauses = self.chief_trader.store.get_meta("strategy_stop_cooldowns", {}) or {}
        pauses[key] = {
            "key": key,
            "symbol": trade.get("symbol"),
            "source": trade.get("source"),
            "playbook": trade.get("playbook"),
            "strategy_name": trade.get("strategy_name"),
            "reason": trade.get("close_reason"),
            "blocked_until": blocked_until,
            "blocked_until_utc": datetime.fromtimestamp(blocked_until, timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.chief_trader.store.set_meta("strategy_stop_cooldowns", pauses)
        logger.warning(f"[AI Pipeline] Strategy paused after {trade.get('close_reason')}: {key}")

    def _symbol_pause_key(self, decision_or_trade: dict) -> str | None:
        symbol = decision_or_trade.get("symbol")
        if not symbol:
            return None
        return normalize_symbol(symbol)

    def _symbol_pause_active(self, decision: dict) -> bool:
        if not self.chief_trader.store:
            return False
        key = self._symbol_pause_key(decision)
        if not key:
            return False
        pauses = self.chief_trader.store.get_meta("symbol_stop_cooldowns", {}) or {}
        pause = pauses.get(key)
        if not pause:
            return False
        try:
            until = float(pause.get("blocked_until") or 0)
        except (TypeError, ValueError):
            until = 0
        if until > time.time():
            logger.warning(f"[AI Pipeline] Symbol paused after stop loss: "
                           f"{decision.get('symbol')} until {pause.get('blocked_until_utc')}")
            return True
        pauses.pop(key, None)
        self.chief_trader.store.set_meta("symbol_stop_cooldowns", pauses)
        return False

    def _pause_symbol_after_stop(self, trade: dict) -> None:
        if not self.chief_trader.store:
            return
        if trade.get("close_reason") not in {"stop_loss", "protective_stop", "liquidation"}:
            return
        key = self._symbol_pause_key(trade)
        if not key:
            return
        seconds = self._symbol_stop_cooldown_seconds()
        blocked_until = time.time() + seconds
        hours = seconds / 3600
        pauses = self.chief_trader.store.get_meta("symbol_stop_cooldowns", {}) or {}
        pauses[key] = {
            "key": key,
            "symbol": trade.get("symbol"),
            "action": trade.get("action"),
            "source": trade.get("source"),
            "playbook": trade.get("playbook"),
            "strategy_name": trade.get("strategy_name"),
            "reason": trade.get("close_reason"),
            "blocked_until": blocked_until,
            "blocked_until_utc": datetime.fromtimestamp(blocked_until, timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        }
        self.chief_trader.store.set_meta("symbol_stop_cooldowns", pauses)
        logger.warning(f"[AI Pipeline] Symbol paused after {trade.get('close_reason')}: "
                       f"{trade.get('symbol')} for {hours:g}h")

    def _symbol_stop_cooldown_seconds(self) -> float:
        try:
            hours = float(os.getenv("SYMBOL_STOP_LOSS_COOLDOWN_HOURS", "24"))
        except (TypeError, ValueError):
            hours = 24.0
        return max(0.0, hours) * 3600

    def _trade_close_ts(self, trade: dict) -> float | None:
        closed_at = trade.get("closed_at")
        if closed_at:
            try:
                return datetime.strptime(closed_at, "%Y-%m-%d %H:%M:%S").replace(
                    tzinfo=timezone.utc
                ).timestamp()
            except (TypeError, ValueError):
                pass
        try:
            return float(trade.get("closed_ts") or trade.get("opened_ts") or 0)
        except (TypeError, ValueError):
            return None

    def _seed_symbol_cooldowns_from_history(self) -> None:
        if not self.chief_trader.store:
            return
        seconds = self._symbol_stop_cooldown_seconds()
        if seconds <= 0:
            return
        now = time.time()
        pauses = self.chief_trader.store.get_meta("symbol_stop_cooldowns", {}) or {}
        changed = False
        for trade in self.state.get("closed_trades", []) or []:
            if trade.get("close_reason") not in {"stop_loss", "protective_stop", "liquidation"}:
                continue
            key = self._symbol_pause_key(trade)
            close_ts = self._trade_close_ts(trade)
            if not key or not close_ts:
                continue
            blocked_until = close_ts + seconds
            if blocked_until <= now:
                continue
            current_until = 0
            try:
                current_until = float((pauses.get(key) or {}).get("blocked_until") or 0)
            except (TypeError, ValueError):
                current_until = 0
            if current_until >= blocked_until:
                continue
            pauses[key] = {
                "key": key,
                "symbol": trade.get("symbol"),
                "action": trade.get("action"),
                "source": trade.get("source"),
                "playbook": trade.get("playbook"),
                "strategy_name": trade.get("strategy_name"),
                "reason": trade.get("close_reason"),
                "blocked_until": blocked_until,
                "blocked_until_utc": datetime.fromtimestamp(blocked_until, timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "seeded_from_history": True,
            }
            changed = True
        if changed:
            self.chief_trader.store.set_meta("symbol_stop_cooldowns", pauses)

    def _risk_preview(self, decision: dict, current_price: float, atr_1h: float) -> dict:
        balance = self.state.get("balance")
        if balance is None:
            balance = self.chief_trader.balance
        proposal = {
            "action": decision.get("action", "hold"),
            "symbol": decision.get("symbol", "?"),
            "price": current_price,
            "balance": balance,
            "atr": atr_1h,
            "daily_start_balance": self.chief_trader.daily_start_balance or balance,
            "open_positions": self.position_manager.open_positions,
            "requested_leverage": decision.get("requested_leverage"),
            "stop_loss_pct": decision.get("stop_loss_pct"),
            "take_profit_pct": decision.get("take_profit_pct"),
            "stop_price": decision.get("stop_price"),
            "exit_model": decision.get("exit_model"),
            "tp_grid": decision.get("tp_grid"),
            "risk_multiplier": decision.get("risk_multiplier"),
        }
        return self.chief_trader.risk_manager.analyze(proposal)

    async def _gatekeeper_check(self, decision: dict, risk_preview: dict,
                                news_report: dict, chart: dict,
                                indicators: dict, liquidity: dict) -> dict:
        if not self.gatekeeper:
            return {
                "allowed": True,
                "decision": "ALLOW",
                "fail_open": True,
                "confidence": 0.0,
                "reason": "gatekeeper_not_configured_fail_open",
                "risk_flags": [],
            }
        context = {
            "news_report": news_report,
            "news_headlines": self.state.get("news_headlines", []),
            "risk_preview": risk_preview,
            "chart": chart,
            "indicators": indicators,
            "liquidity": liquidity,
            "raven_orderflow": decision.get("raven_orderflow", {}),
            "open_positions": self.state.get("open_positions", []),
            "closed_tail": self.state.get("closed_trades", [])[-8:],
            "desk_loss_guard": self.state.get("desk_loss_guard", {}),
        }
        context["market_brief"] = build_market_brief(
            candidate=decision,
            state=self.state,
            risk_preview=risk_preview,
            news_report=news_report,
            news_headlines=self.state.get("news_headlines", []),
            chart=chart,
            indicators=indicators,
            liquidity=liquidity,
        )
        return await self.gatekeeper.allow(decision, context)

    def _validation_key(self, symbol: str, decision: dict) -> str:
        return ":".join([
            symbol,
            str(decision.get("action", "hold")),
            str(decision.get("source", "engine")),
            str(decision.get("playbook") or decision.get("strategy_name") or "-"),
        ])

    def _pretrade_cooldown_active(self, key: str) -> bool:
        until = self._pretrade_cooldown_until.get(key)
        if until is not None and time.monotonic() < until:
            return True
        block = self._pretrade_blocks.get(key)
        if not block:
            return False
        try:
            blocked_until = float(block.get("blocked_until") or 0)
        except (TypeError, ValueError):
            blocked_until = 0
        if blocked_until > time.time():
            return True
        self._pretrade_blocks.pop(key, None)
        self._persist_pretrade_blocks()
        return False

    def _load_pretrade_blocks(self) -> dict[str, dict]:
        if not self.chief_trader.store:
            return {}
        raw = self.chief_trader.store.get_meta("ai_pretrade_blocks", {}) or {}
        if not isinstance(raw, dict):
            return {}
        now = time.time()
        active = {}
        for key, block in raw.items():
            if not isinstance(block, dict):
                continue
            try:
                blocked_until = float(block.get("blocked_until") or 0)
            except (TypeError, ValueError):
                blocked_until = 0
            if blocked_until > now:
                active[key] = block
        if active != raw:
            self.chief_trader.store.set_meta("ai_pretrade_blocks", active)
        return active

    def _persist_pretrade_blocks(self) -> None:
        if self.chief_trader.store:
            self.chief_trader.store.set_meta("ai_pretrade_blocks", self._pretrade_blocks)

    def _start_pretrade_cooldown(self, key: str, candidate: dict | None = None,
                                 reason: str | None = None) -> None:
        minutes = int(os.getenv("AI_COUNCIL_REJECT_COOLDOWN_MIN", "120"))
        self._pretrade_cooldown_until[key] = time.monotonic() + minutes * 60
        existing = self._pretrade_blocks.get(key, {})
        counts_as_quality_reject = self._ai_reject_counts_toward_review(reason)
        reject_count = int(existing.get("reject_count") or 0) + 1 if counts_as_quality_reject else 0
        hard_limit = int(os.getenv("AI_COUNCIL_REJECT_STREAK_LIMIT", "3"))
        hard_minutes = int(os.getenv("AI_COUNCIL_REPEAT_BLOCK_MIN", "360"))
        block_minutes = hard_minutes if counts_as_quality_reject and reject_count >= hard_limit else minutes
        blocked_until = time.time() + block_minutes * 60
        self._pretrade_blocks[key] = {
            "key": key,
            "blocked_until": blocked_until,
            "blocked_until_utc": datetime.fromtimestamp(blocked_until, timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "reject_count": reject_count,
            "reason": reason,
            "candidate": {
                "symbol": (candidate or {}).get("symbol"),
                "action": (candidate or {}).get("action"),
                "source": (candidate or {}).get("source"),
                "playbook": (candidate or {}).get("playbook"),
                "strategy_name": (candidate or {}).get("strategy_name"),
            },
        }
        self._persist_pretrade_blocks()

    def _clear_pretrade_block(self, key: str) -> None:
        self._pretrade_cooldown_until.pop(key, None)
        if key in self._pretrade_blocks:
            self._pretrade_blocks.pop(key, None)
            self._persist_pretrade_blocks()

    @staticmethod
    def _ai_reject_counts_toward_review(reason: str | None) -> bool:
        reason = str(reason or "").lower()
        if not reason:
            return False
        infra_reasons = (
            "no_valid_votes",
            "no_valid_ai_votes",
            "no_models_available",
            "insufficient_quorum",
            "timeout",
            "candidate_ttl_expired",
            "execution_denied",
        )
        return not any(token in reason for token in infra_reasons)

    def _track_ai_reject(self, symbol: str, playbook: str, reason: str) -> None:
        """A cooldown alone re-asks the identical rejected setup forever;
        past a streak limit, hand it to Raven's review_flag workflow so a
        human decides instead of the committee re-litigating it every N
        minutes indefinitely."""
        pair_key = (symbol, playbook)
        if not self._ai_reject_counts_toward_review(reason):
            self._ai_reject_streaks[pair_key] = 0
            return
        streak = self._ai_reject_streaks.get(pair_key, 0) + 1
        self._ai_reject_streaks[pair_key] = streak
        limit = int(os.getenv("AI_COUNCIL_REJECT_STREAK_LIMIT", "3"))
        if streak >= limit and self.raven:
            try:
                self.raven.flag_ai_validation_streak(symbol, playbook, streak, reason)
            except Exception as e:
                logger.error(f"[Scanner] flag_ai_validation_streak failed: {e}")
            self._ai_reject_streaks[pair_key] = 0

    def _remember_validation(self, record: dict) -> None:
        records = self.state.setdefault("ai_trade_validations", [])
        existing = next((r for r in records if r.get("id") == record.get("id")), None)
        if existing:
            existing.update(record)
        else:
            records.append(record)
        del records[:-20]
        if self.chief_trader.store:
            self.chief_trader.store.set_meta("ai_trade_validations", records)

    def _expire_stale_pending_validations(self) -> None:
        records = self.state.get("ai_trade_validations") or []
        if not records:
            return
        ttl = int(os.getenv("AI_COUNCIL_CANDIDATE_TTL_SEC", "120"))
        now = datetime.now(timezone.utc)
        changed = False
        for record in records:
            if record.get("status") != "pending":
                continue
            try:
                created = datetime.strptime(record["created_at"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
            except (KeyError, ValueError):
                continue
            if (now - created).total_seconds() <= ttl:
                continue
            record.update({
                "status": "expired",
                "close_reason": "stale_pending_after_restart",
                "resolved_at": now.strftime("%Y-%m-%d %H:%M:%S"),
            })
            changed = True
        if changed and self.chief_trader.store:
            self.chief_trader.store.set_meta("ai_trade_validations", records[-20:])

    def _seed_pretrade_blocks_from_history(self) -> None:
        """Carry recent AI REJECT history across restarts.

        Without this, a restart forgets that a setup has already been rejected
        several times and immediately asks the committee the same question
        again. Two recent failed validations for the same key are enough to
        start the normal persisted cooldown.
        """
        records = self.state.get("ai_trade_validations") or []
        if not records:
            return
        reject_statuses = {"rejected", "reject", "pivot", "blocked", "expired", "not_executed"}
        counts: dict[str, int] = {}
        latest: dict[str, dict] = {}
        for record in records:
            key = record.get("key")
            status = str(record.get("status") or "").lower()
            if not key:
                continue
            if status not in reject_statuses:
                counts.pop(key, None)
                latest.pop(key, None)
                continue
            counts[key] = counts.get(key, 0) + 1
            latest[key] = record

        threshold = int(os.getenv("AI_COUNCIL_REJECT_HISTORY_BLOCK_MIN", "2"))
        for key, count in counts.items():
            if count < threshold or self._pretrade_cooldown_active(key):
                continue
            record = latest[key]
            candidate = record.get("candidate") or {}
            verdict = record.get("verdict") or {}
            reason = verdict.get("reason") or record.get("close_reason") or "recent_ai_reject_history"
            if not self._ai_reject_counts_toward_review(reason):
                continue
            self._start_pretrade_cooldown(key, candidate, reason)

    def _queue_pretrade_validation(self, symbol: str, decision: dict, current_price: float,
                                   atr_1h: float, risk_preview: dict, news_report: dict,
                                   chart: dict, indicators: dict, liquidity: dict,
                                   series: dict) -> dict:
        key = self._validation_key(symbol, decision)
        existing = self._pending_validations.get(key)
        if existing and not existing.done():
            records = self.state.get("ai_trade_validations", [])
            return next((r for r in records if r.get("key") == key and r.get("status") == "pending"),
                        {"id": key, "key": key, "status": "pending"})

        validation_id = f"{int(time.time())}-{symbol.replace('/', '')}-{decision.get('action')}"
        candidate = {
            "id": validation_id,
            "symbol": symbol,
            "action": decision.get("action"),
            "direction": action_to_direction(decision.get("action")),
            "source": decision.get("source"),
            "playbook": decision.get("playbook"),
            "strategy_name": decision.get("strategy_name"),
            "proposed_entry": round(current_price, 6),
            "stop_loss": risk_preview.get("stop_loss"),
            "take_profit": risk_preview.get("take_profit"),
            "tp1": risk_preview.get("tp1"),
            "tp2": risk_preview.get("tp2"),
            "rr_ratio": risk_preview.get("rr_ratio"),
            "risk_amount": risk_preview.get("risk_amount"),
            "leverage": risk_preview.get("leverage"),
            "confidence": decision.get("confidence", 0),
            "scores": decision.get("scores", {}),
        }
        context = {
            "now_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "days_since_last_trade": self._days_since_last_trade(),
            "news_report": news_report,
            "global_council": self.state.get("ai_council", {}),
            "market_decision": self._current_market_decision(),
            "loss_guard": self.state.get("desk_loss_guard", {}),
            "closed_tail": self.state.get("closed_trades", [])[-8:],
            "open_positions": self.state.get("open_positions", []),
            "chart": chart,
            "indicators": indicators,
            "liquidity": liquidity,
            "series": series,
        }
        record = {
            "id": validation_id,
            "key": key,
            "status": "pending",
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "candidate": candidate,
            "market_decision": context["market_decision"],
            "verdict": None,
            "votes": [],
        }
        self._remember_validation(record)
        task = asyncio.create_task(
            self._validate_and_maybe_execute(key, record, decision, current_price, atr_1h, candidate, context)
        )
        self._pending_validations[key] = task
        logger.info(f"[PreTrade AI] Queued {validation_id}: {symbol} {decision.get('action')}")
        return record

    async def _validate_and_maybe_execute(self, key: str, record: dict, decision: dict,
                                          current_price: float, atr_1h: float,
                                          candidate: dict, context: dict) -> None:
        timeout = int(os.getenv("AI_COUNCIL_TRADE_TIMEOUT_SEC", "45"))
        try:
            result = await asyncio.wait_for(
                self.ai_council.validate_trade_candidate(candidate, context),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            result = None
            logger.warning(f"[PreTrade AI] Validation timeout: {candidate.get('id')}")
        except Exception as e:
            result = None
            logger.error(f"[PreTrade AI] Validation failed: {e}")

        if not result:
            await self._handle_ai_unavailable(
                key, record, decision, current_price, atr_1h, candidate,
                "ai_validation_timeout_or_error",
            )
            return

        verdict = result.get("verdict", {})
        verdict["decision"] = self._normalize_trade_decision(verdict.get("decision"))
        infra_reason = str(verdict.get("reason") or result.get("error") or "")
        if verdict.get("decision") != APPROVED_TRADE_DECISION and any(
                token in infra_reason for token in ("no_valid_votes", "no_models_available")):
            record.update({
                "votes": result.get("votes", []),
                "models_used": result.get("models_used", []),
                "partial": result.get("partial", False),
            })
            await self._handle_ai_unavailable(
                key, record, decision, current_price, atr_1h, candidate, infra_reason,
            )
            return

        record.update({
            "status": "approved" if verdict.get("decision") == APPROVED_TRADE_DECISION else verdict.get("decision", "REJECT_TRADE").lower(),
            "verdict": verdict,
            "votes": result.get("votes", []),
            "models_used": result.get("models_used", []),
            "partial": result.get("partial", False),
            "resolved_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        })
        self._remember_validation(record)
        # Any content-based committee answer means the AI layer is reachable
        self._ai_infra_failures.pop(key, None)

        if verdict.get("decision") != APPROVED_TRADE_DECISION:
            self._pending_validations.pop(key, None)
            reason = verdict.get("reason") or verdict.get("decision", "REJECT_TRADE")
            self._notify_telegram(
                f"AI {verdict.get('decision')} {candidate.get('symbol')} "
                f"{candidate.get('direction')}: {reason}"
            )
            self._start_pretrade_cooldown(key, candidate, reason)
            self._track_ai_reject(candidate["symbol"], candidate.get("playbook") or "-",
                                 reason)
            return

        self._clear_pretrade_block(key)
        await self._finish_approved(key, record, decision, current_price, atr_1h,
                                    candidate, verdict)

    async def _handle_ai_unavailable(self, key: str, record: dict, decision: dict,
                                     current_price: float, atr_1h: float,
                                     candidate: dict, reason: str) -> None:
        """The committee gave NO opinion (timeout / zero valid votes / empty
        model pool). That is an infrastructure failure, not a trade rejection:
        no cooldown, no reject streak — retry next scan. After N consecutive
        failures the desk stops waiting for a committee that isn't there and
        executes on its own deterministic gates, loudly labelled as such."""
        fails = self._ai_infra_failures.get(key, 0) + 1
        self._ai_infra_failures[key] = fails
        limit = int(os.getenv("AI_COUNCIL_INFRA_FALLBACK_AFTER", "3"))
        self._pending_validations.pop(key, None)

        if fails < limit:
            record.update({
                "status": "no_quorum",
                "close_reason": reason,
                "verdict": {
                    "decision": "WAIT",
                    "reason": f"{reason} (infra failure {fails}/{limit}, retry next scan)",
                    "confidence": 0.0,
                },
                "resolved_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            })
            self._remember_validation(record)
            logger.warning(f"[PreTrade AI] {candidate.get('symbol')} "
                           f"{candidate.get('direction')}: AI unavailable ({reason}), "
                           f"attempt {fails}/{limit} — no cooldown, retrying next scan")
            return

        self._ai_infra_failures.pop(key, None)
        verdict = {
            "decision": APPROVED_TRADE_DECISION,
            "reason": f"ai_unavailable_deterministic_fallback (after {fails} infra failures)",
            "confidence": 0.0,
            "deterministic_fallback": True,
            "suggested_direction": candidate.get("direction", "hold").lower(),
        }
        record.update({
            "status": "approved",
            "verdict": verdict,
            "resolved_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        })
        self._remember_validation(record)
        logger.warning(f"[PreTrade AI] {candidate.get('symbol')} "
                       f"{candidate.get('direction')}: AI unreachable {fails}x in a row — "
                       f"executing on deterministic gates (engine + risk manager)")
        self._notify_telegram(
            f"AI was unavailable {fails} times in a row; {candidate.get('symbol')} "
            f"{candidate.get('direction')} is being handled by deterministic engine rules (without AI)"
        )
        await self._finish_approved(key, record, decision, current_price, atr_1h,
                                    candidate, verdict)

    async def _finish_approved(self, key: str, record: dict, decision: dict,
                               current_price: float, atr_1h: float,
                               candidate: dict, verdict: dict) -> None:
        """Final safety re-checks + execution for an approved candidate.
        Everything here re-validates state that may have changed while the
        committee was deliberating."""
        ttl = int(os.getenv("AI_COUNCIL_CANDIDATE_TTL_SEC", "120"))
        created = datetime.strptime(record["created_at"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        if (datetime.now(timezone.utc) - created).total_seconds() > ttl:
            record.update({"status": "expired", "close_reason": "candidate_ttl_expired"})
            self._remember_validation(record)
            self._notify_telegram(
                f"AI REJECT_TRADE {candidate.get('symbol')} {candidate.get('direction')}: "
                f"candidate_ttl_expired"
            )
            self._pending_validations.pop(key, None)
            self._start_pretrade_cooldown(key, candidate, "candidate_ttl_expired")
            return
        if self._desk_loss_guard().get("active"):
            record.update({"status": "blocked", "close_reason": "desk_loss_guard"})
            self._remember_validation(record)
            self._pending_validations.pop(key, None)
            self._start_pretrade_cooldown(key, candidate, "desk_loss_guard")
            return

        allowed, reason = market_allows_action(
            self._current_market_decision(), candidate.get("symbol"), candidate.get("action")
        )
        if not allowed:
            record.update({
                "status": "rejected",
                "close_reason": reason,
                "verdict": {"decision": "REJECT_TRADE", "reason": reason, "confidence": 0},
            })
            self._remember_validation(record)
            self._pending_validations.pop(key, None)
            self._start_pretrade_cooldown(key, candidate, reason)
            return

        ticker = self.dm.fetch_ticker(candidate["symbol"])
        latest_price = ticker["last"] if ticker and ticker.get("last", 0) > 0 else current_price
        trade_decision = {
            **decision,
            "ai_validation": verdict,
            "trade_decision": verdict,
            "market_decision": self._current_market_decision(),
            "pretrade_validation_id": record["id"],
        }
        mood = build_fear_greed(self.state)
        trade = await asyncio.to_thread(
            self.chief_trader.execute_trade,
            trade_decision, latest_price, atr_1h,
            self.position_manager.open_positions,
            mood.get("label"),
        )
        if trade:
            self.position_manager.add_position(trade)
            self.state["balance"] = self.chief_trader.balance
            record.update({"status": "executed", "trade_id": trade.get("id")})
            self._ai_reject_streaks[(candidate["symbol"], candidate.get("playbook") or "-")] = 0
            self._notify_telegram(
                f"TRADE OPENED #{trade.get('id')} {trade.get('symbol')} "
                f"{str(trade.get('action')).upper()} @ {trade.get('entry_price')} | "
                f"AI confidence {verdict.get('confidence')}"
            )
        else:
            record.update({"status": "not_executed", "close_reason": "execution_denied"})
            self._start_pretrade_cooldown(key, candidate, "execution_denied")
            self._notify_telegram(
                f"AI APPROVE_TRADE but execution denied {candidate.get('symbol')} "
                f"{candidate.get('direction')}"
            )
        self._remember_validation(record)
        self._pending_validations.pop(key, None)

    @staticmethod
    def _normalize_trade_decision(decision: str | None) -> str:
        raw = str(decision or "REJECT_TRADE").upper()
        if raw == "APPROVE":
            return "APPROVE_TRADE"
        if raw in {"REJECT", "PIVOT", "REVERSE", "SKIP"}:
            return "REJECT_TRADE"
        if raw in {"APPROVE_TRADE", "REJECT_TRADE", "WAIT", "NEED_MORE_CONFIRMATION"}:
            return raw
        return "REJECT_TRADE"

    def _notify_telegram(self, message: str) -> None:
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(asyncio.to_thread(notify_telegram, message))
        except RuntimeError:
            notify_telegram(message)
        except Exception as e:
            logger.warning(f"[Telegram] notification wrapper failed: {e}")

    def _desk_loss_guard(self) -> dict:
        if not self.chief_trader.store:
            return {"active": False}
        return self.chief_trader.store.get_meta("desk_loss_guard", {"active": False}) or {"active": False}

    async def _run_ai_council(self, news: list | None, news_report: dict) -> None:
        if not self.ai_council:
            return
        previous_decision = self.state.get("market_decision") or {}
        interval_sec = int(os.getenv("AI_MARKET_ANALYSIS_INTERVAL_MIN", "240")) * 60
        generated = previous_decision.get("generated_at")
        is_startup_fallback = (
            str(previous_decision.get("reason") or "").startswith("startup_waiting")
            or int(previous_decision.get("confidence") or 0) <= 0
        )
        if generated and market_decision_is_valid(previous_decision) and not is_startup_fallback:
            try:
                last = datetime.strptime(generated, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
                if (datetime.now(timezone.utc) - last).total_seconds() < interval_sec:
                    return
            except ValueError:
                pass
        try:
            brief = await asyncio.wait_for(
                self.ai_council.deliberate(
                    news=news,
                    news_report=news_report,
                    market_snapshot=self._market_snapshot_for_council(),
                    loss_streak=self._loss_streak_for_council(),
                    strategy=self.state.get("strategy", {}),
                    symbols=self.symbols,
                    min_confidence=int(os.getenv("AI_MARKET_MIN_CONFIDENCE", "60")),
                ),
                timeout=int(os.getenv("AI_COUNCIL_TIMEOUT_SEC", "45")),
            )
        except asyncio.TimeoutError:
            logger.warning("[AI Council] deliberation timed out; scan continues")
            self._set_fallback_market_decision("ai_market_analysis_timeout")
            return
        except Exception as e:
            logger.error(f"[AI Council] deliberation failed: {e}")
            self._set_fallback_market_decision(f"ai_market_analysis_failed: {e}")
            return
        if brief:
            self.state["ai_council"] = brief
            market_decision = brief.get("market_decision") or fallback_market_decision(
                "ai_market_analysis_returned_no_decision", self.symbols, "WAIT"
            )
            self.state["market_decision"] = market_decision
            self._notify_telegram(
                f"AI MarketDecision: {market_decision.get('mode')} "
                f"confidence={market_decision.get('confidence')} "
                f"valid_until={market_decision.get('valid_until')} | "
                f"{market_decision.get('reason')}"
            )
            if self.chief_trader.store:
                self.chief_trader.store.set_meta("ai_council", brief)
                self.chief_trader.store.set_meta("market_decision", market_decision)

    def _set_fallback_market_decision(self, reason: str) -> None:
        decision = fallback_market_decision(reason, self.symbols, "WAIT")
        self.state["market_decision"] = decision
        self.state["ai_council"] = {"enabled": False, "error": reason, "market_decision": decision}
        if self.chief_trader.store:
            self.chief_trader.store.set_meta("market_decision", decision)
            self.chief_trader.store.set_meta("ai_council", self.state["ai_council"])
        logger.warning(f"[AI MarketDecision] fallback WAIT: {reason}")

    def _loss_streak_for_council(self) -> dict | None:
        from utils.loss_streak import diagnose_recent_losses

        streak = diagnose_recent_losses(self.state.get("closed_trades", []))
        if not streak:
            return None

        guard = self._desk_loss_guard()
        self.state["desk_loss_guard"] = guard
        streak_ids = [t.get("id") for t in streak.get("trades", [])]
        guard_ids = guard.get("evidence_trade_ids") or []
        evidence_matches = bool(streak_ids and guard_ids and streak_ids == guard_ids)
        active = bool(guard.get("active"))
        resolved_same_streak = evidence_matches and not active and bool(guard.get("resolved_at"))
        streak["desk_loss_guard"] = {
            "active": active,
            "hard_block": active,
            "mode": guard.get("mode"),
            "triggered_at": guard.get("triggered_at"),
            "resolved_at": guard.get("resolved_at"),
            "evidence_trade_ids": guard_ids,
            "evidence_matches_current_streak": evidence_matches,
            "acknowledged_by_manual_resume": resolved_same_streak,
        }
        notes = []
        if resolved_same_streak:
            notes.append(
                "The current loss streak was already acknowledged by manual resume; "
                "treat it as risk context, not as an active desk-loss hard block."
            )
        if streak.get("stale"):
            notes.append(
                f"This loss streak is {streak.get('age_hours')}h old — it is history, "
                "not a current condition. Do not use it to justify NO_TRADE today."
            )
        if notes:
            streak["operator_note"] = " ".join(notes)
        streak["days_since_last_trade"] = self._days_since_last_trade()
        return streak

    def _days_since_last_trade(self) -> float | None:
        """Age of the most recent trade activity in days — lets the council
        see that 'recent losses' happened N days ago, not this morning."""
        latest = None
        for trade in (self.state.get("closed_trades") or []):
            for key in ("closed_at", "opened_at"):
                value = trade.get(key)
                if not value:
                    continue
                try:
                    ts = datetime.strptime(value, "%Y-%m-%d %H:%M:%S")
                except (TypeError, ValueError):
                    continue
                if latest is None or ts > latest:
                    latest = ts
        if latest is None:
            return None
        return round((datetime.now() - latest).total_seconds() / 86400, 1)

    def _market_snapshot_for_council(self) -> dict:
        signals = self.state.get("signals") or []
        market_data = self.state.get("market_data") or {}
        rows = signals[:8] if signals else list(market_data.values())[:8]
        compact = []
        for signal in rows:
            if not signal:
                continue
            compact.append({
                "symbol": signal.get("symbol"),
                "price": signal.get("price"),
                "change_24h": signal.get("change_24h"),
                "action": signal.get("action"),
                "confidence": signal.get("confidence"),
                "regime": signal.get("regime"),
                "playbook": signal.get("playbook"),
                "scores": signal.get("scores"),
                "hold_reason": signal.get("hold_reason"),
                "liquidity": signal.get("liquidity"),
            })
        guard = self._desk_loss_guard()
        self.state["desk_loss_guard"] = guard
        return {
            "top_symbols": compact,
            "open_positions": self.state.get("open_positions", []),
            "closed_tail": self.state.get("closed_trades", [])[-8:],
            "playbook_stats": self.state.get("playbook_stats", {}),
            "post_trade": summarize_post_trade(self.state.get("closed_trades", [])),
            "desk_loss_guard": guard,
        }

    def _check_strategy_expiry(self, strategy: dict):
        expires_at = strategy.get("expires_at")
        if not expires_at or strategy.get("status") not in {"active", "signals_only"}:
            return
        try:
            expiry = datetime.strptime(expires_at, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return
        if datetime.now() >= expiry:
            strategy["status"] = "expired"
            strategy["message"] = "The strategy expired, so Flash stopped it."
            if self.chief_trader.store:
                self.chief_trader.store.set_meta("strategy", strategy)
            logger.info("[Flash] Strategy expired")

    def _evaluate_active_strategy(self, symbol: str, price: float,
                                  dfs: dict, base_decision: dict,
                                  news_report: dict) -> dict | None:
        """Evaluate the Flash strategy via the shared rules module.

        'active' strategies may trade; 'signals_only' strategies (failed the
        backtest gate) still report matches but never override the decision.
        """
        strategy = self.state.get("strategy", {})
        status = strategy.get("status")
        if status not in {"active", "signals_only"}:
            return None
        if not (strategy.get("conditions") or []):
            return None

        # Symbol scope: an empty list means all tracked symbols
        scope = strategy.get("symbols") or []
        if scope and symbol not in scope:
            return None

        allowed_regimes = strategy.get("allowed_regimes") or []
        base_regime = (base_decision.get("regime") or {}).get("regime")
        if allowed_regimes and base_regime not in allowed_regimes:
            logger.info(f"[Flash] {symbol} skipped: regime {base_regime} not in {allowed_regimes}")
            return None

        snapshot = strategy_rules.build_snapshot(dfs)
        matched, details = strategy_rules.strategy_matches(strategy, price, snapshot)
        strategy["last_checked"] = datetime.now().strftime("%H:%M:%S")
        if not matched:
            return None

        matched_symbols = strategy.setdefault("matched_symbols", [])
        if symbol not in matched_symbols:
            matched_symbols.append(symbol)
        strategy["last_match"] = {
            "symbol": symbol,
            "time": datetime.now().strftime("%H:%M:%S"),
            "action": strategy.get("action", "buy"),
            "details": details,
        }

        if status != "active":
            logger.info(f"[Flash] Signals-only match on {symbol} (no trade)")
            return None

        # Strategy-level position cap
        max_positions = strategy.get("max_positions")
        if max_positions:
            flash_open = sum(1 for p in self.position_manager.open_positions
                             if p.get("source") == "flash_strategy")
            if flash_open >= max_positions:
                logger.info(f"[Flash] Match on {symbol} skipped: "
                            f"strategy cap {max_positions} positions reached")
                return None

        # Same direction/news gate the built-in engine has always had --
        # a user-configured strategy gets no free pass to fight the trend
        # or ignore strongly adverse news (see PlaybookEngine.evaluate).
        direction = strategy.get("action", "buy")
        regime = base_decision.get("regime") or {}
        if not self.engine.regime_allows_direction(regime, direction):
            logger.info(f"[Flash] Match on {symbol} suppressed: {direction} against "
                        f"{regime.get('regime')} regime")
            return None
        if self.engine.news_vetoes(news_report, direction):
            logger.info(f"[Flash] Match on {symbol} suppressed: news veto")
            return None

        return {
            "action": strategy.get("action", "buy"),
            "confidence": max(0.75, base_decision.get("confidence", 0)),
            "composite_score": base_decision.get("composite_score", 0),
            "scores": base_decision.get("scores", {}),
            "mtf_confluence": base_decision.get("mtf_confluence", False),
            "news_veto": False,
            "symbol": symbol,
            "source": "flash_strategy",
            "strategy_name": strategy.get("raw", "")[:80],
            "requested_leverage": strategy.get("requested_leverage"),
            "stop_loss_pct": strategy.get("stop_loss_pct"),
            "take_profit_pct": strategy.get("take_profit_pct"),
            "allowed_regimes": strategy.get("allowed_regimes") or [],
            "max_hold_hours": strategy.get("max_hold_hours"),
            "expected_r": strategy.get("expected_r"),
            "entry_note": strategy.get("entry_note"),
            "structural_stop_note": strategy.get("structural_stop_note"),
            "invalidation_note": strategy.get("invalidation_note"),
        }

    # ── Open position upkeep ──
    def _accrue_funding(self, pos: dict, price: float):
        """Charge perp funding every 8h: longs pay, shorts receive."""
        last_ts = pos.get("last_funding_ts") or time.time()
        periods = int((time.time() - last_ts) // costs.FUNDING_PERIOD_SEC)
        if periods <= 0:
            return
        notional = price * pos["size"]
        payment = notional * costs.FUNDING_RATE_8H * periods
        if pos["action"] == "buy":
            pos["funding_paid"] = round(pos.get("funding_paid", 0) + payment, 4)
        else:
            pos["funding_paid"] = round(pos.get("funding_paid", 0) - payment, 4)
        pos["last_funding_ts"] = last_ts + periods * costs.FUNDING_PERIOD_SEC
        self.chief_trader._persist_trade(pos)
        logger.info(f"[Scanner] Funding on #{pos['id']} {pos['symbol']}: "
                    f"{'-' if pos['action'] == 'buy' else '+'}${payment:.4f} × {periods} period(s)")

    def _close(self, pos: dict, level: float, reason: str):
        closed = self.chief_trader.close_position(pos, level, reason)
        if closed is None:
            # Live mode: the real close order failed (see LiveTradingAgent.
            # close_position) -- the position is untouched and still open
            # on Bybit. Do NOT remove it from open_positions; sync_position
            # will keep monitoring the still-real position next cycle.
            logger.warning(f"[Scanner] Close failed for #{pos.get('id')} {pos.get('symbol')} "
                           f"({reason}) -- still open, will retry")
            return
        self.position_manager.close_position(closed)
        self.state["balance"] = self.chief_trader.balance
        self._pause_strategy_after_stop(closed)
        self._pause_symbol_after_stop(closed)

    TIME_STOP_SEC = 4 * 3600   # playbook trades: 4h without progress → out
    TIME_STOP_MIN_R = 0.5      # "progress" = at least +0.5R unrealized
    TRAIL_ATR_MULT = 3.0       # chandelier trail for the runner after TP1
    RUNNER_STOP_R  = 0.25      # post-TP1 stop sits 0.25R below entry, not AT it
    TRAIL_ARM_R    = 1.3       # trail/BE-lock arms only from +1.3R onward
                               # (both match LiveTradingAgent — audit 07.07:
                               # BE-scratches were killing runners headed to ~2R)

    def _manage_long(self, pos: dict, price: float):
        if pos.get("exit_model") == "fixed_grid":
            return self._manage_fixed_grid(pos, price)
        liq = pos.get("liq_price")
        if liq and price <= liq:
            self._close(pos, liq, "liquidation")
            return
        # TP1: bank half, tighten the runner's stop to entry − 0.25R
        if pos.get("tp1") and not pos.get("tp1_done") and price >= pos["tp1"]:
            self.chief_trader.partial_close(pos, pos["tp1"], 0.5)
            rpu = pos.get("risk_per_unit") or 0
            pos["sl"] = round(pos["entry_price"] - self.RUNNER_STOP_R * rpu, 6)
            pos["be_moved"] = True
            return  # levels moved; re-evaluate next cycle
        # Chandelier trail for the runner — armed from +1.3R, floored at BE
        if pos.get("tp1_done"):
            pos["high_water"] = max(pos.get("high_water", price), price)
            rpu = pos.get("risk_per_unit") or 0
            if rpu and pos["high_water"] >= pos["entry_price"] + self.TRAIL_ARM_R * rpu:
                trail = max(pos["entry_price"],
                            pos["high_water"] - self.TRAIL_ATR_MULT * (pos.get("atr") or 0))
                if trail > pos["sl"]:
                    pos["sl"] = round(trail, 6)
        if price <= pos["sl"]:
            if not pos.get("tp1_done"):
                reason = "stop_loss"
            elif pos["sl"] <= pos["entry_price"]:
                reason = "protective_stop"
            else:
                reason = "trail_stop"
            self._close(pos, pos["sl"], reason)
            return
        tp_final = pos.get("tp2") or pos.get("tp")
        if tp_final and price >= tp_final:
            self._close(pos, tp_final, "take_profit")
            return
        self._check_time_stop(pos, price)

    def _manage_short(self, pos: dict, price: float):
        if pos.get("exit_model") == "fixed_grid":
            return self._manage_fixed_grid(pos, price)
        liq = pos.get("liq_price")
        if liq and price >= liq:
            self._close(pos, liq, "liquidation")
            return
        if pos.get("tp1") and not pos.get("tp1_done") and price <= pos["tp1"]:
            self.chief_trader.partial_close(pos, pos["tp1"], 0.5)
            rpu = pos.get("risk_per_unit") or 0
            pos["sl"] = round(pos["entry_price"] + self.RUNNER_STOP_R * rpu, 6)
            pos["be_moved"] = True
            return
        if pos.get("tp1_done"):
            pos["low_water"] = min(pos.get("low_water", price), price)
            rpu = pos.get("risk_per_unit") or 0
            if rpu and pos["low_water"] <= pos["entry_price"] - self.TRAIL_ARM_R * rpu:
                trail = min(pos["entry_price"],
                            pos["low_water"] + self.TRAIL_ATR_MULT * (pos.get("atr") or 0))
                if trail < pos["sl"]:
                    pos["sl"] = round(trail, 6)
        if price >= pos["sl"]:
            if not pos.get("tp1_done"):
                reason = "stop_loss"
            elif pos["sl"] >= pos["entry_price"]:
                reason = "protective_stop"
            else:
                reason = "trail_stop"
            self._close(pos, pos["sl"], reason)
            return
        tp_final = pos.get("tp2") or pos.get("tp")
        if tp_final and price <= tp_final:
            self._close(pos, tp_final, "take_profit")
            return
        self._check_time_stop(pos, price)

    def _fixed_grid_fraction(self, pos: dict, target_fraction: float) -> float:
        initial = pos.get("initial_size") or pos.get("size") or 0
        current = pos.get("size") or 0
        if initial <= 0 or current <= 0:
            return 0.0
        qty = min(current, initial * target_fraction)
        return max(0.0, min(1.0, qty / current))

    def _apply_fixed_grid_profit_lock(self, pos: dict) -> bool:
        rpu = float(pos.get("risk_per_unit") or 0)
        direction = "LONG" if pos.get("action") == "buy" else "SHORT"
        lock = strategy_b.profit_lock_stop(
            float(pos.get("entry_price") or 0), direction, rpu, pos.get("mfe_r"),
        )
        if not lock:
            return False
        desired_stop, lock_r = lock
        current_stop = float(pos.get("sl") or 0)
        improvement = (desired_stop - current_stop) if direction == "LONG" else (current_stop - desired_stop)
        if improvement < strategy_b.PROFIT_LOCK_MIN_STEP_R * rpu:
            return False
        pos["sl"] = round(desired_stop, 6)
        pos["be_moved"] = True
        pos["profit_lock_r"] = lock_r
        return True

    def _manage_fixed_grid(self, pos: dict, price: float):
        is_long = pos.get("action") == "buy"
        liq = pos.get("liq_price")
        if liq and ((is_long and price <= liq) or (not is_long and price >= liq)):
            self._close(pos, liq, "liquidation")
            return

        if (is_long and price <= pos["sl"]) or (not is_long and price >= pos["sl"]):
            reason = "stop_loss" if not pos.get("be_moved") else "protective_stop"
            self._close(pos, pos["sl"], reason)
            return

        self._apply_fixed_grid_profit_lock(pos)
        if (is_long and price <= pos["sl"]) or (not is_long and price >= pos["sl"]):
            self._close(pos, pos["sl"], "protective_stop")
            return

        tp_grid = pos.get("tp_grid") or []
        if len(tp_grid) < 2:
            return
        tp1, tp2 = [float(row["price"]) for row in tp_grid[:2]]
        hit_tp1 = (is_long and price >= tp1) or (not is_long and price <= tp1)
        hit_tp2 = (is_long and price >= tp2) or (not is_long and price <= tp2)

        if hit_tp2 and not pos.get("tp2_done"):
            if not pos.get("tp1_done"):
                self.chief_trader.partial_close(
                    pos, tp1, self._fixed_grid_fraction(pos, tp_grid[0]["fraction"]),
                    reason="take_profit_1",
                )
                pos["tp1_done"] = True
            pos["tp2_done"] = True
            self._close(pos, tp2, "take_profit")
            return
        if hit_tp1 and not pos.get("tp1_done"):
            self.chief_trader.partial_close(
                pos, tp1, self._fixed_grid_fraction(pos, tp_grid[0]["fraction"]),
                reason="take_profit_1",
            )
            m = 1 if is_long else -1
            # Fee-aware breakeven — mirrors LiveTradingAgent._handle_tp1_fill
            # so paper stats don't flatter the live results (audit fix 13.07).
            offset = strategy_b.breakeven_offset_pct()
            fee_stop = pos["entry_price"] * (1 + m * offset / 100)
            lock = strategy_b.profit_lock_stop(
                pos["entry_price"], "LONG" if is_long else "SHORT",
                float(pos.get("risk_per_unit") or 0), max(float(pos.get("mfe_r") or 0), 1.0),
            )
            lock_stop = lock[0] if lock else fee_stop
            runner_stop = max(fee_stop, lock_stop) if is_long else min(fee_stop, lock_stop)
            pos["sl"] = round(runner_stop, 6)
            pos["profit_lock_r"] = lock[1] if lock else None
            pos["tp1_done"] = True
            pos["be_moved"] = True
            return

        self._check_time_stop(pos, price)

    def _check_time_stop(self, pos: dict, price: float):
        """Cut positions that outlive their strategy's time contract."""
        if pos.get("source") == "flash_strategy" and pos.get("max_hold_hours"):
            opened_ts = pos.get("opened_ts")
            hold_sec = float(pos.get("max_hold_hours") or 0) * 3600
            if opened_ts and hold_sec > 0 and (time.time() - opened_ts) >= hold_sec:
                logger.info(f"[Scanner] Flash time stop on #{pos['id']} {pos['symbol']}: "
                            f"held {pos.get('max_hold_hours')}h")
                self._close(pos, price, "flash_time_stop")
            return

        # Strategy B: a position that hasn't reached TP1 within B_EXPIRY_HOURS
        # is closed at market — a real order, real fill, real PnL (never a
        # synthetic 0 like the original bot's EXPIRED bucket). B trades one
        # position at a time, so a stalled trade blocks every new candidate.
        # B_EXPIRY_HOURS existed but was never enforced (audit fix 13.07).
        if pos.get("source") == "strategy_b" or pos.get("exit_model") == "fixed_grid":
            if pos.get("tp1_done"):
                return  # runner is protected by the post-TP1 stop; let it work
            opened_ts = pos.get("opened_ts")
            expiry_sec = strategy_b.EXPIRY_HOURS * 3600
            if opened_ts and expiry_sec > 0 and (time.time() - opened_ts) >= expiry_sec:
                logger.info(f"[Scanner] B expiry time stop on #{pos['id']} {pos['symbol']}: "
                            f"no TP1 in {strategy_b.EXPIRY_HOURS:g}h")
                self._close(pos, price, "expiry_time_stop")
            return

        # Playbook trades that go nowhere for 4h get cut at market.
        if pos.get("source") != "playbook_engine" or pos.get("tp1_done"):
            return
        opened_ts = pos.get("opened_ts")
        if not opened_ts or (time.time() - opened_ts) < self.TIME_STOP_SEC:
            return
        risk_value = (pos.get("risk_per_unit") or 0) * pos.get("initial_size", pos["size"])
        if risk_value <= 0:
            return
        if pos["action"] == "buy":
            gross = (price - pos["entry_price"]) * pos["size"]
        else:
            gross = (pos["entry_price"] - price) * pos["size"]
        if gross < self.TIME_STOP_MIN_R * risk_value:
            logger.info(f"[Scanner] Time stop on #{pos['id']} {pos['symbol']}: "
                        f"4h without progress ({gross:.2f} < {self.TIME_STOP_MIN_R}R)")
            self._close(pos, price, "time_stop")

    async def _update_open_positions(self):
        """Accrue funding, then manage exits per position.

        Order is pessimistic: liquidation, then TP1/trailing bookkeeping,
        then stop, then final take-profit, then the time stop — if the polled
        price crossed several levels since the last scan we assume the worst
        one hit first.
        """
        if not self.position_manager.open_positions:
            return

        for pos in list(self.position_manager.open_positions):
            symbol = pos["symbol"]
            ticker = self.dm.fetch_ticker(symbol)
            if ticker is None:
                logger.warning(f"[Scanner] No price for open position {symbol} — skipping this cycle")
                continue
            price = ticker["last"]
            if price <= 0:
                continue

            self.chief_trader.update_position_pnl(pos, price)

            try:
                if self.live_mode:
                    # Real exchange state (SL/TP1/TP2/liquidation/external close)
                    # replaces client-side price-crossing simulation — see
                    # LiveTradingAgent.sync_position. Funding is already deducted
                    # from the real Bybit balance, so it is not simulated here.
                    closed = await asyncio.to_thread(self.chief_trader.sync_position, pos, price)
                    if closed:
                        self.position_manager.close_position(closed)
                        self.state["balance"] = self.chief_trader.balance
                        self._pause_strategy_after_stop(closed)
                        self._pause_symbol_after_stop(closed)
                        continue
                    self._check_time_stop(pos, price)
                else:
                    self._accrue_funding(pos, price)
                    if pos["action"] == "buy":
                        self._manage_long(pos, price)
                    else:
                        self._manage_short(pos, price)
            except Exception as e:
                # A live position must never be left un-monitored because of
                # an exchange/ccxt quirk we didn't anticipate -- log and pick
                # it back up next cycle rather than killing the scan loop for
                # every other open position too.
                logger.error(f"[Scanner] Error managing position #{pos.get('id')} {symbol}: {e}")

        # Sync closed list to state
        self.state["closed_trades"] = self.position_manager.closed_positions
        self.state["open_positions"] = self.position_manager.open_positions
        self.state["win_rate"]       = self.chief_trader.win_rate
        self.state["total_pnl"]      = self.chief_trader.total_pnl
