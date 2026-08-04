"""
LiveTradingAgent -- real Bybit execution and accounting core.

Standalone class (not a ChiefTradingAgent subclass) exposing the exact same
public surface ScannerAgent already calls on `chief_trader`
(execute_trade / partial_close / close_position / update_position_pnl /
balance / win_rate / total_pnl / store / ensure_daily_anchor) -- so
ScannerAgent's decision-to-signal code needs no changes to run against a
real exchange instead of the paper simulation.

Decisions still come from the same PlaybookEngine (Regime -> Setup ->
Trigger) and the same RiskManagerAgent (position sizing, leverage, SL/TP
math) the paper path uses -- both are exchange-agnostic already. This
agent's only job is "how does an approved decision become a real order":
- real exchange-side stop-loss, placed immediately after every entry fill
- a real reduce-only TP1 limit order (half size) placed at the same time
- reject a size below the exchange's minimum qty/notional -- never resize
- balance/PnL/liquidation price are always read from Bybit, never
  locally simulated -- more honest than the paper path, not less
"""
import time
from datetime import datetime, timezone

from loguru import logger
from utils import strategy_b
from utils.post_trade import initialize_excursion, update_excursion, finalize_post_trade
from utils.ai_pipeline import market_allows_action, trade_approved
from utils.strategy_version import current_strategy_version


class LiveTradingAgent:
    """Drop-in for ChiefTradingAgent, backed by a real BybitExecutor."""

    EQUITY_CACHE_TTL = 30.0
    SL_ALERT_EVERY_N_RETRIES = 10   # avoid spamming critical_alerts every scan cycle
    TRAIL_ATR_MULT = 3.0            # matches ScannerAgent's paper chandelier trail
    RUNNER_STOP_R  = 0.25           # after TP1 the runner's stop sits 0.25R below
                                    # entry, not AT entry — a shallow pullback to
                                    # breakeven was scratching runners that then
                                    # ran to ~2R without us (live audit 07.07)
    TRAIL_ARM_R    = 1.3            # trail/BE-lock arms only once the runner has
                                    # reached +1.3R; before that the stop stays put
    CLOSED_PNL_RETRY_DELAYS = (0.0, 0.25, 0.50, 1.0)

    def __init__(self, risk_manager, store, bybit_executor):
        self.risk_manager = risk_manager
        self.store = store
        self.exchange = bybit_executor
        self.next_trade_id = 1
        self.daily_anchor_date: str | None = None
        self.daily_start_balance: float | None = None
        self.wins = 0
        self.losses = 0
        self.total_pnl = 0.0
        self._equity_cache: tuple[float, float] | None = None  # (fetched_monotonic, value)

        self.restore_account()

    # ── Persistence ──
    def restore_account(self):
        snapshot = self.store.get_meta("account") if self.store else None
        if not snapshot:
            return
        self.daily_anchor_date   = snapshot.get("daily_anchor_date")
        self.daily_start_balance = snapshot.get("daily_start_balance")
        self.next_trade_id       = snapshot.get("next_trade_id", 1)
        self.wins                = snapshot.get("wins", 0)
        self.losses              = snapshot.get("losses", 0)
        self.total_pnl           = snapshot.get("total_pnl", 0.0)
        logger.info(f"[LiveTrader] Account restored: {self.wins}W/{self.losses}L, "
                    f"next trade #{self.next_trade_id}")

    def _persist_account(self):
        if not self.store:
            return
        self.store.set_meta("account", {
            "daily_anchor_date": self.daily_anchor_date,
            "daily_start_balance": self.daily_start_balance,
            "next_trade_id": self.next_trade_id,
            "wins": self.wins,
            "losses": self.losses,
            "total_pnl": self.total_pnl,
        })

    def _persist_trade(self, trade: dict):
        if self.store:
            self.store.save_trade(trade)

    @property
    def win_rate(self) -> float:
        total = self.wins + self.losses
        return (self.wins / total) if total > 0 else 0.5

    # ── Real balance -- never locally mutated by fee/PnL math ──
    @property
    def balance(self) -> float:
        now = time.monotonic()
        if self._equity_cache and (now - self._equity_cache[0]) < self.EQUITY_CACHE_TTL:
            return self._equity_cache[1]
        equity = self.exchange.fetch_equity()
        if equity is None:
            # Never fabricate a balance -- serve the last known (stale, not
            # fake) value rather than 0, which would deny every trade on a
            # transient network blip.
            return self._equity_cache[1] if self._equity_cache else 0.0
        self._equity_cache = (now, equity)
        return equity

    def ensure_daily_anchor(self):
        today = datetime.now(timezone.utc).date().isoformat()
        if self.daily_anchor_date != today:
            self.daily_anchor_date = today
            self.daily_start_balance = self.balance
            self._persist_account()
            logger.info(f"[LiveTrader] Daily anchor reset: ${self.balance:.2f} ({today} UTC)")

    # ── Execution ──
    def execute_trade(self, decision: dict, current_price: float,
                      atr: float, open_positions: list,
                      mood_label: str | None = None) -> dict | None:
        action = decision.get("action", "hold")
        symbol = decision.get("symbol", "?")
        if action == "hold":
            return None

        is_strategy_b = self._is_strategy_b(decision)
        if not is_strategy_b and not trade_approved(decision):
            logger.warning("[LiveTrader] Trade denied: missing APPROVE_TRADE from AI")
            return None

        if not is_strategy_b:
            allowed, reason = market_allows_action(decision.get("market_decision"), symbol, action)
            if not allowed:
                logger.warning(f"[LiveTrader] Trade denied by MarketDecision: {reason}")
                return None
            if (decision.get("market_decision") or {}).get("risk_level") == "HIGH":
                logger.warning("[LiveTrader] Trade denied: MarketDecision risk is HIGH")
                return None

        if self._has_open_strategy_position(decision, open_positions):
            logger.warning("[LiveTrader] Trade denied: strategy already has an open position")
            return None

        if self.store and self.store.get_meta("live_trading_paused", False):
            logger.info("[LiveTrader] Trade denied: live trading is paused (kill switch)")
            return None

        self.ensure_daily_anchor()
        balance = self.balance
        if balance <= 0:
            logger.warning("[LiveTrader] Trade denied: no usable balance (Bybit fetch failed or empty)")
            return None

        proposal = {
            "action": action, "symbol": symbol, "price": current_price,
            "balance": balance, "atr": atr,
            "daily_start_balance": self.daily_start_balance or balance,
            "open_positions": open_positions,
            "requested_leverage": decision.get("requested_leverage"),
            "stop_loss_pct": decision.get("stop_loss_pct"),
            "take_profit_pct": decision.get("take_profit_pct"),
            "stop_price": decision.get("stop_price"),
            "exit_model": decision.get("exit_model"),
            "tp_grid": decision.get("tp_grid"),
            "risk_multiplier": decision.get("risk_multiplier", 1.0),
        }
        risk = self.risk_manager.analyze(proposal)
        if risk["status"] != "approved":
            logger.warning(f"[LiveTrader] Trade denied: {risk.get('reason')}")
            return None

        # Exchange-minimum guard -- reject, never silently resize (same
        # philosophy as every other honesty guard in this codebase). A
        # symbol that isn't listed on Bybit at all (or was delisted) fails
        # here too -- denied cleanly, not an uncaught crash mid-scan.
        try:
            limits = self.exchange.get_market_limits(symbol)
            qty = self.exchange.amount_to_precision(symbol, risk["position_size"])
        except Exception as e:
            logger.warning(f"[LiveTrader] Trade denied: {symbol} not tradeable on Bybit -- {e}")
            return None
        min_qty = limits.get("min_qty")
        min_notional = limits.get("min_notional")
        if min_qty and qty < min_qty:
            logger.warning(f"[LiveTrader] Trade denied: {symbol} size {qty} below exchange "
                           f"min_qty {min_qty} -- balance too small for this symbol")
            return None
        if min_notional and qty * current_price < min_notional:
            logger.warning(f"[LiveTrader] Trade denied: {symbol} notional "
                           f"${qty * current_price:.2f} below exchange min_notional "
                           f"${min_notional} -- balance too small for this symbol")
            return None

        entry_submitted_ts = time.time()
        try:
            self.exchange.set_leverage(symbol, risk["leverage"])
            order = self.exchange.market_entry(symbol, action, qty)
        except Exception as e:
            logger.error(f"[LiveTrader] Entry order failed for {symbol}: {e}")
            return None

        liq_price = None
        live_pos = None
        try:
            live_pos = self.exchange.fetch_position(symbol)
            if live_pos:
                liq_price = live_pos.get("liquidationPrice")
        except Exception as e:
            logger.warning(f"[LiveTrader] Could not fetch real liquidation price for {symbol}: {e}")

        fill_price = float(order.get("average") or order.get("price") or 0.0)
        filled_qty = float(order.get("filled") or 0.0)
        if live_pos:
            fill_price = fill_price or float(
                live_pos.get("entryPrice")
                or live_pos.get("average")
                or (live_pos.get("info") or {}).get("avgPrice")
                or 0.0
            )
            filled_qty = filled_qty or float(live_pos.get("contracts") or 0.0)
        fill_price = fill_price or current_price
        filled_qty = filled_qty or qty
        entry_fee = float((order.get("fee") or {}).get("cost") or 0.0)
        fill_confirmed = bool(
            order.get("fill_confirmed",
                      bool(order.get("filled") and (order.get("average") or order.get("price"))))
        )
        fee_confirmed = bool(
            order.get(
                "fee_confirmed",
                isinstance(order.get("fee"), dict)
                and order.get("fee", {}).get("cost") is not None,
            )
        )

        if risk.get("exit_model") == "fixed_grid" and decision.get("level"):
            direction = "LONG" if action == "buy" else "SHORT"
            rebased = strategy_b.calc_trade_levels(
                fill_price,
                direction,
                float(decision["level"]),
                atr,
            )
            if rebased:
                risk["stop_loss"] = rebased["stop"]
                risk["tp_grid"] = rebased["tp_grid"]
                risk["tp1"] = rebased["tp_grid"][0]["price"]
                risk["tp2"] = rebased["tp_grid"][1]["price"]
                risk["tp3"] = (
                    rebased["tp_grid"][2]["price"]
                    if len(rebased["tp_grid"]) > 2 else None
                )
                risk["take_profit"] = rebased["tp_grid"][-1]["price"]
                risk["sl_distance"] = abs(fill_price - rebased["stop"])
                risk["tp_distance"] = abs(fill_price - risk["take_profit"])
                risk["rr_ratio"] = risk["tp_distance"] / risk["sl_distance"]
                risk["risk_amount"] = round(filled_qty * risk["sl_distance"], 4)
                risk["margin"] = round(filled_qty * fill_price / risk["leverage"], 4)

        trade = {
            "id": self.next_trade_id,
            "symbol": symbol,
            "strategy_version": current_strategy_version(),
            "action": action,
            "signal_price": current_price,
            "entry_price": round(fill_price, 6),
            "leverage": risk["leverage"],
            "size": filled_qty,
            "value": round(filled_qty * fill_price, 2),
            "margin": risk["margin"],
            "sl": risk["stop_loss"],
            "tp": risk["take_profit"],
            "tp1": risk.get("tp1"),
            "tp2": risk.get("tp2"),
            "tp3": risk.get("tp3"),
            "tp_grid": risk.get("tp_grid"),
            "exit_model": risk.get("exit_model"),
            "tp1_done": False,
            "tp2_done": False,
            "be_moved": False,
            "initial_size": filled_qty,
            "realized_partial": 0.0,
            "high_water": round(fill_price, 6),
            "low_water": round(fill_price, 6),
            "risk_per_unit": risk["sl_distance"],
            "opened_ts": entry_submitted_ts,
            "liq_price": round(float(liq_price), 6) if liq_price else None,
            "cluster": risk.get("cluster"),
            "risk_amount": risk["risk_amount"],
            "rr_ratio": risk["rr_ratio"],
            "atr": risk["atr"],
            "status": "open",
            "pnl": 0.0,
            "pnl_pct": 0.0,
            "entry_fee": round(entry_fee, 4),
            "fees_paid": round(entry_fee, 4),
            "entry_order_id": order.get("id"),
            "entry_fill_confirmed": fill_confirmed,
            "entry_fee_confirmed": fee_confirmed,
            "accounting_status": (
                "confirmed" if fill_confirmed and fee_confirmed
                else "entry_reconciliation_pending"
            ),
            "funding_paid": 0.0,
            "last_funding_ts": time.time(),
            "confidence": decision.get("confidence", 0),
            "scores": decision.get("scores", {}),
            "source": decision.get("source", "live_trader"),
            "playbook": decision.get("playbook"),
            "regime": (decision.get("regime") or {}).get("regime"),
            "mood_at_entry": mood_label,
            "strategy_name": decision.get("strategy_name"),
            "allowed_regimes": decision.get("allowed_regimes") or [],
            "max_hold_hours": decision.get("max_hold_hours"),
            "expected_r": decision.get("expected_r"),
            "entry_note": decision.get("entry_note"),
            "structural_stop_note": decision.get("structural_stop_note"),
            "invalidation_note": decision.get("invalidation_note"),
            "gatekeeper": decision.get("gatekeeper"),
            "trigger_15m": decision.get("trigger_15m"),
            "raven_orderflow": decision.get("raven_orderflow_entry")
            or decision.get("raven_orderflow"),
            "execution_quality": decision.get("execution_quality"),
            "selection_score": decision.get("selection_score"),
            "sl_order_id": None,
            "tp1_order_id": None,
            "tp2_order_id": None,
            "tp3_order_id": None,
            "sl_retry_count": 0,
            "tp_retry_count": 0,
            "live": True,
        }
        initialize_excursion(trade)
        self.next_trade_id += 1

        # Real exchange-side protection, placed immediately -- before
        # anything else, and never skipped even if it fails (we alert
        # instead of silently continuing unprotected).
        close_side = "sell" if action == "buy" else "buy"
        try:
            sl_order = self.exchange.place_stop_market(symbol, close_side, filled_qty, risk["stop_loss"])
            trade["sl_order_id"] = sl_order.get("id")
        except Exception as e:
            logger.error(f"[LiveTrader] CRITICAL: SL placement failed for #{trade['id']} {symbol}: {e}")
            self._critical_alert(
                f"SL placement FAILED for {symbol} #{trade['id']} -- position is UNPROTECTED. {e}")

        # Take-profit: split into TP1 (half, locks in profit + moves SL to
        # breakeven) + TP2 (the other half, the runner's final target) when
        # the decision carries a structural stop (PlaybookEngine trades).
        # A decision with only a flat stop_loss_pct/take_profit_pct (Flash
        # strategies) has no tp1/tp2 split -- that must NOT mean "no
        # take-profit at all": a single full-size order goes on tp2 instead,
        # so every live position always has both a real SL and a real TP.
        # tp2_qty defaults to the FULL size -- it is only ever narrowed to a
        # half once TP1 has genuinely been placed, below. Every step here
        # (including the amount_to_precision calls) is inside one try/except:
        # once the entry fill above has gone through, real money has moved
        # and this function MUST return a trade dict no matter what happens
        # next, or the position becomes invisible to WOLF STREET forever --
        # a crash here previously left the real Bybit fill untracked, so the
        # very next scan cycle saw no open position and opened ANOTHER one
        # on the same symbol, compounding indefinitely.
        min_qty = limits.get("min_qty")
        tp1_price = risk.get("tp1")
        tp2_price = risk.get("tp2") or risk.get("take_profit")
        tp2_qty = filled_qty
        if risk.get("exit_model") == "fixed_grid" and risk.get("tp_grid"):
            try:
                remaining = filled_qty
                for idx, row in enumerate(risk["tp_grid"], 1):
                    target_qty = filled_qty * row["fraction"] if idx < len(risk["tp_grid"]) else remaining
                    qty = self.exchange.amount_to_precision(symbol, min(remaining, target_qty))
                    if min_qty and qty < min_qty:
                        raise ValueError(f"TP{idx} qty {qty} below min_qty {min_qty}")
                    order = self.exchange.place_reduce_only_limit(symbol, close_side, qty, row["price"])
                    trade[f"tp{idx}_order_id"] = order.get("id")
                    remaining = round(remaining - qty, 8)
            except Exception as e:
                logger.error(f"[LiveTrader] Fixed-grid TP placement failed for #{trade['id']} {symbol}: {e}")
                self._critical_alert(
                    f"Fixed-grid TP placement failed for {symbol} #{trade['id']} -- "
                    f"falling back to one full-size final take-profit. {e}")
                for key in ("tp1_order_id", "tp2_order_id", "tp3_order_id"):
                    trade[key] = None
                try:
                    final_tp = risk.get("take_profit")
                    tp_order = self.exchange.place_reduce_only_limit(symbol, close_side, filled_qty, final_tp)
                    trade["tp2_order_id"] = tp_order.get("id")
                except Exception as final_error:
                    logger.error(f"[LiveTrader] Final take-profit fallback failed for #{trade['id']} {symbol}: {final_error}")
                    self._critical_alert(
                        f"Take-profit placement FAILED for {symbol} #{trade['id']} -- SL still protects "
                        f"the downside, but there is no automatic profit-taking yet. {final_error}")
        elif tp1_price and risk.get("tp2") and (not min_qty or (filled_qty / 2) >= min_qty):
            try:
                tp1_qty = self.exchange.amount_to_precision(symbol, filled_qty * 0.5)
                tp2_qty_candidate = self.exchange.amount_to_precision(symbol, filled_qty - tp1_qty)
                tp1_order = self.exchange.place_reduce_only_limit(symbol, close_side, tp1_qty, tp1_price)
                trade["tp1_order_id"] = tp1_order.get("id")
                tp2_qty = tp2_qty_candidate  # commit to the split size only once TP1 actually placed
            except Exception as e:
                logger.error(f"[LiveTrader] TP1 placement failed for #{trade['id']} {symbol}: {e}")
                self._critical_alert(
                    f"TP1 placement failed for {symbol} #{trade['id']} -- SL still protects the position. {e}")
                # tp2_qty stays at the full filled_qty -- TP1 never went in,
                # so the whole position still needs a take-profit target.
        if risk.get("exit_model") == "fixed_grid":
            pass
        elif tp2_price:
            try:
                tp2_order = self.exchange.place_reduce_only_limit(symbol, close_side, tp2_qty, tp2_price)
                trade["tp2_order_id"] = tp2_order.get("id")
            except Exception as e:
                logger.error(f"[LiveTrader] Take-profit placement failed for #{trade['id']} {symbol}: {e}")
                self._critical_alert(
                    f"Take-profit placement FAILED for {symbol} #{trade['id']} -- SL still protects the "
                    f"downside, but there is no automatic profit-taking yet. {e}")
        else:
            logger.warning(f"[LiveTrader] No take-profit level computed for #{trade['id']} {symbol} "
                           f"-- only SL is active")

        logger.info(
            f"[LiveTrader] LIVE TRADE OPENED #{trade['id']} | {action.upper()} {symbol} @ {fill_price:.4f} | "
            f"Size: {filled_qty:.6f} | Lev: {trade['leverage']}x | SL: {trade['sl']:.4f} "
            f"(order {trade['sl_order_id']}) | TP1: {trade['tp1']} (order {trade['tp1_order_id']}) | "
            f"TP2: {tp2_price} (order {trade['tp2_order_id']})"
        )
        self._persist_trade(trade)
        self._persist_account()
        return trade

    @staticmethod
    def _is_strategy_b(decision: dict) -> bool:
        return (
            decision.get("source") == "strategy_b"
            or decision.get("playbook") == "strategy_b"
            or decision.get("exit_model") == "fixed_grid"
        )

    @staticmethod
    def _has_open_strategy_position(decision: dict, open_positions: list) -> bool:
        source = decision.get("source")
        playbook = decision.get("playbook")
        strategy_name = decision.get("strategy_name")
        if not (source or playbook or strategy_name):
            return False
        for pos in open_positions or []:
            if pos.get("status", "open") != "open":
                continue
            if source and pos.get("source") != source:
                continue
            if playbook and pos.get("playbook") != playbook:
                continue
            if strategy_name and pos.get("strategy_name") != strategy_name:
                continue
            return True
        return False

    def update_position_pnl(self, trade: dict, current_price: float) -> dict:
        """Formula-based fallback -- normally superseded by sync_position()'s
        real unrealizedPnl read, but kept as a baseline so a position always
        has a PnL value even before the first successful sync."""
        update_excursion(trade, current_price)
        if trade["action"] == "buy":
            gross = (current_price - trade["entry_price"]) * trade["size"]
        else:
            gross = (trade["entry_price"] - current_price) * trade["size"]
        net = gross - trade.get("fees_paid", 0) - trade.get("funding_paid", 0)
        trade["pnl_gross"] = round(gross, 4)
        trade["pnl"] = round(net, 4)
        trade["unrealized_pnl"] = trade["pnl"]
        trade["locked_pnl"] = round(trade.get("realized_partial", 0.0), 4)
        trade["total_position_pnl"] = round(trade["locked_pnl"] + trade["unrealized_pnl"], 4)
        trade["current_price"] = round(current_price, 6)
        base = trade.get("margin") or trade.get("value", 0)
        if base:
            trade["pnl_pct"] = round(net / base * 100, 2)
            trade["total_position_pnl_pct"] = round(trade["total_position_pnl"] / base * 100, 2)
        return trade

    def _reconcile_entry_fill(self, pos: dict) -> None:
        if pos.get("entry_fill_confirmed") and pos.get("entry_fee_confirmed"):
            return
        order_id = pos.get("entry_order_id")
        if not order_id or not hasattr(self.exchange, "fetch_order_fill"):
            return
        try:
            order = self.exchange.fetch_order_fill(
                order_id,
                pos["symbol"],
                expected_qty=pos.get("initial_size"),
            )
        except Exception as exc:
            logger.warning(
                f"[LiveTrader] Entry fill reconciliation failed for "
                f"#{pos['id']} {pos['symbol']}: {exc}"
            )
            return

        if order.get("fill_confirmed"):
            old_entry = float(pos.get("entry_price") or 0.0)
            fill_price = float(order.get("average") or order.get("price") or old_entry)
            filled_qty = float(order.get("filled") or pos.get("initial_size") or 0.0)
            if fill_price > 0:
                pos["entry_price"] = round(fill_price, 6)
            if filled_qty > 0 and not pos.get("tp1_done"):
                pos["initial_size"] = filled_qty
            pos["entry_fill_confirmed"] = True
            if old_entry > 0 and fill_price > 0:
                drift_pct = abs(fill_price - old_entry) / old_entry * 100
                if drift_pct > 0.10:
                    self._critical_alert(
                        f"Entry fill for {pos['symbol']} #{pos['id']} was reconciled "
                        f"{drift_pct:.3f}% away from the provisional price; verify SL/TP."
                    )

        if order.get("fee_confirmed"):
            fee = float((order.get("fee") or {}).get("cost") or 0.0)
            old_fee = float(pos.get("entry_fee") or 0.0)
            pos["entry_fee"] = round(fee, 6)
            pos["fees_paid"] = round(
                float(pos.get("fees_paid") or 0.0) - old_fee + fee, 6
            )
            pos["entry_fee_confirmed"] = True

        if pos.get("entry_fill_confirmed") and pos.get("entry_fee_confirmed"):
            pos["accounting_status"] = "confirmed"
        else:
            pos["accounting_status"] = "entry_reconciliation_pending"
        self._persist_trade(pos)

    # ── Reconciliation / fill detection (replaces paper's price-crossing
    # simulation for live positions -- see ScannerAgent._update_open_positions) ──
    def sync_position(self, pos: dict, current_price: float) -> dict | None:
        """Reconcile one live position against real Bybit state. Returns a
        closed trade dict if the exchange shows it flat (SL/TP2 fill,
        liquidation, or external/manual close); otherwise updates `pos` in
        place (TP1 fill detection, real unrealized PnL) and returns None."""
        symbol = pos["symbol"]
        try:
            live_pos = self.exchange.fetch_position(symbol)
        except Exception as e:
            logger.warning(f"[LiveTrader] fetch_position failed for {symbol}: {e}")
            return None

        if live_pos is None:
            try:
                return self._handle_external_close(pos)
            except Exception as e:
                logger.error(f"[LiveTrader] _handle_external_close crashed for #{pos['id']} "
                            f"{symbol} -- will retry next cycle: {e}")
                return None

        try:
            self._reconcile_entry_fill(pos)
            update_excursion(pos, current_price)
            if pos.get("tp1_order_id") and not pos.get("tp1_done"):
                tp1_order = self.exchange.fetch_order(pos["tp1_order_id"], symbol)
                if tp1_order and tp1_order.get("status") == "closed":
                    self._handle_tp1_fill(pos, tp1_order)
            if (pos.get("exit_model") == "fixed_grid"
                    and pos.get("tp2_order_id") and not pos.get("tp2_done")):
                tp2_order = self.exchange.fetch_order(pos["tp2_order_id"], symbol)
                if tp2_order and tp2_order.get("status") == "closed":
                    self._handle_tp2_fill(pos, tp2_order)

            self._update_trailing_stop(pos, current_price)

            unrealized = live_pos.get("unrealizedPnl")
            if unrealized is not None:
                pos["pnl"] = round(float(unrealized), 4)
                pos["unrealized_pnl"] = pos["pnl"]
                pos["locked_pnl"] = round(pos.get("realized_partial", 0.0), 4)
                pos["total_position_pnl"] = round(pos["locked_pnl"] + pos["unrealized_pnl"], 4)
                base = pos.get("margin") or pos.get("value", 0)
                if base:
                    pos["pnl_pct"] = round(pos["pnl"] / base * 100, 2)
                    pos["total_position_pnl_pct"] = round(pos["total_position_pnl"] / base * 100, 2)
            pos["current_price"] = round(current_price, 6)

            # Self-heal: never leave a live position without a resting SL, and
            # never leave it without a resting take-profit either. tp2_order_id
            # covers "the final target for whatever is currently open" in both
            # the split (tp1+tp2) and flat (single target) cases -- it should
            # always be set after a successful open unless placement failed.
            if float(pos.get("size") or 0) > 0:
                if not pos.get("sl_order_id"):
                    self._retry_missing_sl(pos)
                if not pos.get("tp2_order_id"):
                    self._retry_missing_tp(pos)

            self._persist_trade(pos)
        except Exception as e:
            # Never let an exchange/ccxt quirk we didn't anticipate propagate
            # out of here -- that would kill the scanner's whole loop (a
            # crashed background task never restarts itself), leaving every
            # open position, not just this one, unmonitored until a manual
            # restart. Log it and try again on the next cycle instead.
            logger.error(f"[LiveTrader] sync_position crashed for #{pos['id']} {symbol} -- "
                        f"will retry next cycle: {e}")
        return None

    def _confirmed_fill(self, order: dict, symbol: str) -> dict:
        fee = order.get("fee")
        has_fee = isinstance(fee, dict) and fee.get("cost") is not None
        if (order.get("filled") and (order.get("average") or order.get("price"))
                and has_fee):
            return order
        order_id = order.get("id")
        if order_id and hasattr(self.exchange, "fetch_order_fill"):
            try:
                return self.exchange.fetch_order_fill(order_id, symbol)
            except Exception as exc:
                logger.warning(
                    f"[LiveTrader] Fill detail refresh failed for {symbol} "
                    f"order {order_id}: {exc}"
                )
        return order

    def _handle_tp1_fill(self, pos: dict, tp1_order: dict) -> None:
        tp1_order = self._confirmed_fill(tp1_order, pos["symbol"])
        filled_qty = float(tp1_order.get("filled") or 0)
        fill_price = float(tp1_order.get("average") or tp1_order.get("price") or pos["tp1"])
        exit_fee = float((tp1_order.get("fee") or {}).get("cost") or 0.0)
        if pos["action"] == "buy":
            gross = (fill_price - pos["entry_price"]) * filled_qty
        else:
            gross = (pos["entry_price"] - fill_price) * filled_qty
        net = round(gross - exit_fee, 4)

        remaining = round(pos["size"] - filled_qty, 8)
        pos["size"]  = remaining
        pos["value"] = round(remaining * pos["entry_price"], 2)
        pos["fees_paid"] = round(pos.get("fees_paid", 0) + exit_fee, 4)
        pos["realized_partial"] = round(pos.get("realized_partial", 0) + net, 4)
        pos["tp1_done"] = True
        update_excursion(pos, fill_price)

        logger.info(f"[LiveTrader] TP1 FILLED #{pos['id']} | {pos['symbol']} | "
                    f"{filled_qty:.6f} @ {fill_price:.4f} | Net: ${net:.2f}")

        # Tighten SL to entry − 0.25R (long) / entry + 0.25R (short) -- NOT to
        # exact breakeven: the audit showed shallow pullbacks to entry were
        # scratching runners that then continued to ~2R. Worst case the trade
        # still nets +0.5R (TP1) − 0.125R (runner) = +0.375R. New order placed
        # BEFORE cancelling the old one, so the position is never naked even
        # for one poll cycle.
        if pos.get("exit_model") == "fixed_grid":
            m = 1 if pos["action"] == "buy" else -1
            # Fee-aware breakeven, not a flat +0.05% (which was below the
            # round-trip taker cost). Uses the REAL entry fee when recorded.
            notional = (pos.get("initial_size") or 0) * pos["entry_price"]
            entry_fee_pct = (pos.get("entry_fee", 0) / notional * 100) if notional else None
            offset = strategy_b.breakeven_offset_pct(entry_fee_pct)
            fee_stop = pos["entry_price"] * (1 + m * offset / 100)
            lock = strategy_b.profit_lock_stop(
                pos["entry_price"], "LONG" if m == 1 else "SHORT",
                float(pos.get("risk_per_unit") or 0), max(float(pos.get("mfe_r") or 0), 1.0),
            )
            lock_stop = lock[0] if lock else fee_stop
            runner_stop = max(fee_stop, lock_stop) if m == 1 else min(fee_stop, lock_stop)
            pos["profit_lock_r"] = lock[1] if lock else None
            runner_stop = round(runner_stop, 6)
            self._replace_stop_after_partial(pos, runner_stop, "post-TP1 fixed-grid")
            return

        close_side = "sell" if pos["action"] == "buy" else "buy"
        old_sl_id = pos.get("sl_order_id")
        rpu = pos.get("risk_per_unit") or 0
        if pos["action"] == "buy":
            runner_stop = pos["entry_price"] - self.RUNNER_STOP_R * rpu
        else:
            runner_stop = pos["entry_price"] + self.RUNNER_STOP_R * rpu
        try:
            new_sl = self.exchange.place_stop_market(pos["symbol"], close_side, remaining, runner_stop)
            pos["sl_order_id"] = new_sl.get("id")
            pos["sl"] = round(runner_stop, 6)
            pos["be_moved"] = True
            if old_sl_id:
                self.exchange.cancel_order(old_sl_id, pos["symbol"])
        except Exception as e:
            logger.error(f"[LiveTrader] CRITICAL: post-TP1 SL move failed for #{pos['id']}: {e}")
            self._critical_alert(
                f"Post-TP1 SL move failed for {pos['symbol']} #{pos['id']} -- "
                f"old SL {old_sl_id} may still be active at the original level. {e}")

    def _handle_tp2_fill(self, pos: dict, tp2_order: dict) -> None:
        tp2_order = self._confirmed_fill(tp2_order, pos["symbol"])
        filled_qty = float(tp2_order.get("filled") or 0)
        fill_price = float(tp2_order.get("average") or tp2_order.get("price") or pos["tp2"])
        exit_fee = float((tp2_order.get("fee") or {}).get("cost") or 0.0)
        if pos["action"] == "buy":
            gross = (fill_price - pos["entry_price"]) * filled_qty
        else:
            gross = (pos["entry_price"] - fill_price) * filled_qty
        net = round(gross - exit_fee, 4)
        remaining = round(pos["size"] - filled_qty, 8)
        pos["size"] = remaining
        pos["value"] = round(remaining * pos["entry_price"], 2)
        pos["fees_paid"] = round(pos.get("fees_paid", 0) + exit_fee, 4)
        pos["realized_partial"] = round(pos.get("realized_partial", 0) + net, 4)
        pos["tp2_done"] = True
        update_excursion(pos, fill_price)
        logger.info(f"[LiveTrader] TP2 FILLED #{pos['id']} | {pos['symbol']} | "
                    f"{filled_qty:.6f} @ {fill_price:.4f} | Net: ${net:.2f}")
        if remaining <= 0:
            for key in ("sl_order_id", "tp3_order_id"):
                order_id = pos.get(key)
                if order_id:
                    try:
                        self.exchange.cancel_order(order_id, pos["symbol"])
                    except Exception as e:
                        logger.warning(f"[LiveTrader] Could not cancel {key} after full TP2 "
                                       f"for #{pos['id']}: {e}")
                    pos[key] = None
            self._persist_trade(pos)
            return
        self._replace_stop_after_partial(pos, pos["tp1"], "post-TP2 fixed-grid")

    def _replace_stop_after_partial(self, pos: dict, runner_stop: float, label: str) -> None:
        close_side = "sell" if pos["action"] == "buy" else "buy"
        old_sl_id = pos.get("sl_order_id")
        try:
            new_sl = self.exchange.place_stop_market(pos["symbol"], close_side, pos["size"], runner_stop)
            pos["sl_order_id"] = new_sl.get("id")
            pos["sl"] = round(runner_stop, 6)
            pos["be_moved"] = True
            if old_sl_id:
                self.exchange.cancel_order(old_sl_id, pos["symbol"])
            self._persist_trade(pos)
        except Exception as e:
            logger.error(f"[LiveTrader] CRITICAL: {label} SL move failed for #{pos['id']}: {e}")
            self._critical_alert(
                f"{label} SL move failed for {pos['symbol']} #{pos['id']} -- "
                f"old SL is still active. {e}")

    def _update_trailing_stop(self, pos: dict, current_price: float) -> None:
        """Chandelier trail for the runner after TP1 -- same math as
        ScannerAgent._manage_long/_manage_short, but tightens a real exchange
        stop order instead of an in-memory number. Only ever moves the stop
        in the protective direction; a failed replace leaves the existing
        (still valid) SL in place rather than losing protection.

        The trail arms only once the runner has reached TRAIL_ARM_R (1.3R):
        before that the post-TP1 stop (entry − 0.25R) stays put so the runner
        has room to breathe on the way to TP2. Once armed, the stop is floored
        at breakeven -- from 1.3R on, the trade can no longer turn into a
        runner loss."""
        if pos.get("exit_model") == "fixed_grid":
            self._update_fixed_grid_profit_lock(pos, current_price)
            return
        if not pos.get("tp1_done"):
            return
        atr = pos.get("atr") or 0
        rpu = pos.get("risk_per_unit") or 0
        entry = pos["entry_price"]
        if pos["action"] == "buy":
            pos["high_water"] = max(pos.get("high_water", current_price), current_price)
            if not rpu or pos["high_water"] < entry + self.TRAIL_ARM_R * rpu:
                return
            trail = max(entry, pos["high_water"] - self.TRAIL_ATR_MULT * atr)
            improved = trail > pos["sl"]
        else:
            pos["low_water"] = min(pos.get("low_water", current_price), current_price)
            if not rpu or pos["low_water"] > entry - self.TRAIL_ARM_R * rpu:
                return
            trail = min(entry, pos["low_water"] + self.TRAIL_ATR_MULT * atr)
            improved = trail < pos["sl"]
        if not improved:
            return

        close_side = "sell" if pos["action"] == "buy" else "buy"
        old_sl_id = pos.get("sl_order_id")
        try:
            new_sl = self.exchange.place_stop_market(pos["symbol"], close_side, pos["size"], trail)
            pos["sl_order_id"] = new_sl.get("id")
            pos["sl"] = round(trail, 6)
            if old_sl_id:
                self.exchange.cancel_order(old_sl_id, pos["symbol"])
            logger.info(f"[LiveTrader] Trailing stop tightened for #{pos['id']} {pos['symbol']} "
                        f"-> {pos['sl']}")
        except Exception as e:
            logger.error(f"[LiveTrader] Trailing-stop update failed for #{pos['id']} "
                        f"{pos['symbol']}: {e}")

    def _update_fixed_grid_profit_lock(self, pos: dict, current_price: float) -> None:
        rpu = float(pos.get("risk_per_unit") or 0)
        if rpu <= 0 or float(pos.get("size") or 0) <= 0:
            return
        direction = "LONG" if pos.get("action") == "buy" else "SHORT"
        lock = strategy_b.profit_lock_stop(
            float(pos.get("entry_price") or 0), direction, rpu, pos.get("mfe_r"),
        )
        if not lock:
            return
        desired_stop, lock_r = lock
        current_stop = float(pos.get("sl") or 0)
        improvement = (desired_stop - current_stop) if direction == "LONG" else (current_stop - desired_stop)
        if improvement < strategy_b.PROFIT_LOCK_MIN_STEP_R * rpu:
            return
        # A stale MFE restored after downtime can put the theoretical stop
        # beyond the current market, which exchanges reject as an invalid
        # trigger. The next valid favorable poll can tighten it safely.
        if ((direction == "LONG" and desired_stop >= current_price)
                or (direction == "SHORT" and desired_stop <= current_price)):
            return
        self._replace_stop_after_partial(pos, desired_stop, f"profit-lock {lock_r:.2f}R")
        if abs(float(pos.get("sl") or 0) - desired_stop) < 1e-6:
            pos["profit_lock_r"] = lock_r
            self._persist_trade(pos)

    def _retry_missing_sl(self, pos: dict) -> None:
        pos["sl_retry_count"] = pos.get("sl_retry_count", 0) + 1
        close_side = "sell" if pos["action"] == "buy" else "buy"
        try:
            sl_order = self.exchange.place_stop_market(pos["symbol"], close_side, pos["size"], pos["sl"])
            pos["sl_order_id"] = sl_order.get("id")
            logger.info(f"[LiveTrader] Recovered missing SL for #{pos['id']} {pos['symbol']}")
        except Exception as e:
            logger.error(f"[LiveTrader] Still unable to place SL for #{pos['id']} {pos['symbol']}: {e}")
            if pos["sl_retry_count"] % self.SL_ALERT_EVERY_N_RETRIES == 1:
                self._critical_alert(
                    f"Position {pos['symbol']} #{pos['id']} is STILL UNPROTECTED "
                    f"(no SL on exchange, retry #{pos['sl_retry_count']}). {e}")

    def _retry_missing_tp(self, pos: dict) -> None:
        """Same self-heal as _retry_missing_sl, for the take-profit side --
        the position isn't at uncontrolled risk without a TP (the SL still
        covers the downside), but profit would never be taken automatically."""
        tp_price = pos.get("tp2") or pos.get("tp")
        if not tp_price:
            return
        pos["tp_retry_count"] = pos.get("tp_retry_count", 0) + 1
        close_side = "sell" if pos["action"] == "buy" else "buy"
        try:
            tp_order = self.exchange.place_reduce_only_limit(pos["symbol"], close_side, pos["size"], tp_price)
            pos["tp2_order_id"] = tp_order.get("id")
            logger.info(f"[LiveTrader] Recovered missing take-profit for #{pos['id']} {pos['symbol']}")
        except Exception as e:
            logger.error(f"[LiveTrader] Still unable to place take-profit for #{pos['id']} {pos['symbol']}: {e}")
            if pos["tp_retry_count"] % self.SL_ALERT_EVERY_N_RETRIES == 1:
                self._critical_alert(
                    f"Position {pos['symbol']} #{pos['id']} has NO take-profit order on the exchange "
                    f"(SL still protects the downside, retry #{pos['tp_retry_count']}). {e}")

    @staticmethod
    def _closed_pnl_value(record: dict) -> float | None:
        info = record.get("info") or {}
        for container, key in (
            (info, "closedPnl"),
            (record, "realizedPnl"),
            (record, "closedPnl"),
        ):
            if key in container and container.get(key) is not None:
                try:
                    return float(container.get(key))
                except (TypeError, ValueError):
                    return None
        return None

    @staticmethod
    def _closed_record_timestamp(record: dict) -> float | None:
        info = record.get("info") or {}
        for value in (
            record.get("timestamp"),
            info.get("updatedTime"),
            info.get("createdTime"),
            record.get("updatedTime"),
            record.get("createdTime"),
        ):
            try:
                if value is not None:
                    return float(value)
            except (TypeError, ValueError):
                continue
        return None

    @staticmethod
    def _closed_record_size(record: dict) -> float | None:
        info = record.get("info") or {}
        for value in (
            info.get("qty"),
            info.get("closedSize"),
            record.get("qty"),
            record.get("closedSize"),
            record.get("contracts"),
            record.get("amount"),
        ):
            try:
                if value is not None and float(value) > 0:
                    return float(value)
            except (TypeError, ValueError):
                continue
        return None

    @staticmethod
    def _trade_closed_timestamp_ms(pos: dict) -> float | None:
        raw = pos.get("closed_ts")
        try:
            if raw is not None:
                value = float(raw)
                return value if value > 10_000_000_000 else value * 1000.0
        except (TypeError, ValueError):
            pass
        closed_at = pos.get("closed_at")
        if not closed_at:
            return None
        try:
            return (
                datetime.strptime(closed_at, "%Y-%m-%d %H:%M:%S").timestamp()
                * 1000.0
            )
        except (TypeError, ValueError):
            return None

    def _summarize_closed_pnl(self, pos: dict, records: list[dict]) -> dict | None:
        opened_ms = float(pos.get("opened_ts") or 0.0) * 1000.0
        closed_ms = self._trade_closed_timestamp_ms(pos)
        filtered = []
        seen = set()
        for index, record in enumerate(records or []):
            timestamp = self._closed_record_timestamp(record)
            if timestamp is not None and opened_ms and timestamp < opened_ms - 5_000:
                continue
            if timestamp is not None and closed_ms and timestamp > closed_ms + 5_000:
                continue
            info = record.get("info") or {}
            pnl = self._closed_pnl_value(record)
            if pnl is None:
                continue
            dedup_key = (
                info.get("orderId") or record.get("id") or index,
                timestamp,
                pnl,
            )
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            filtered.append((index, timestamp, record, pnl))
        if not filtered:
            return None

        known_sizes = [
            size for _, _, record, _ in filtered
            if (size := self._closed_record_size(record)) is not None
        ]
        initial_size = float(pos.get("initial_size") or 0.0)
        if known_sizes and initial_size > 0 and sum(known_sizes) < initial_size * 0.995:
            return None

        filtered.sort(
            key=lambda row: (
                row[1] if row[1] is not None else opened_ms + row[0]
            )
        )
        latest = filtered[-1][2]
        latest_info = latest.get("info") or {}
        exit_price = float(
            latest_info.get("avgExitPrice")
            or latest.get("avgExitPrice")
            or latest.get("average")
            or latest.get("price")
            or pos.get("current_price")
            or pos["entry_price"]
        )
        return {
            "pnl": round(sum(row[3] for row in filtered), 6),
            "exit_price": exit_price,
            "records": len(filtered),
            "covered_size": round(sum(known_sizes), 8) if known_sizes else None,
        }

    def _fetch_closed_pnl_summary(self, pos: dict) -> dict | None:
        symbol = pos["symbol"]
        since_ms = int(float(pos["opened_ts"]) * 1000)
        real_exchange = bool(getattr(self.exchange, "enabled", False))
        for delay in self.CLOSED_PNL_RETRY_DELAYS:
            if delay > 0 and real_exchange:
                time.sleep(delay)
            try:
                records = self.exchange.fetch_closed_pnl(symbol, since_ms=since_ms)
            except Exception as exc:
                logger.warning(f"[LiveTrader] fetch_closed_pnl failed for {symbol}: {exc}")
                records = []
            summary = self._summarize_closed_pnl(pos, records)
            if summary:
                return summary
        return None

    def _handle_external_close(self, pos: dict) -> dict | None:
        """Finalize a flat Bybit position only after Closed PnL is complete."""
        symbol = pos["symbol"]
        summary = self._fetch_closed_pnl_summary(pos)
        if not summary:
            attempts = int(pos.get("closed_pnl_reconcile_attempts") or 0) + 1
            pos["closed_pnl_reconcile_attempts"] = attempts
            pos["exchange_flat"] = True
            pos["accounting_status"] = "closed_pnl_reconciliation_pending"
            pos["reconciliation_last_attempt_at"] = datetime.now(
                timezone.utc
            ).strftime("%Y-%m-%d %H:%M:%S")
            self._persist_trade(pos)
            logger.warning(
                f"[LiveTrader] Closed PnL for #{pos['id']} {symbol} is not "
                f"available yet (attempt {attempts}); keeping it pending, not recording zero."
            )
            if attempts % self.SL_ALERT_EVERY_N_RETRIES == 0:
                self._critical_alert(
                    f"Closed PnL reconciliation is still pending for "
                    f"{symbol} #{pos['id']} after {attempts} cycles."
                )
            return None

        realized = float(summary["pnl"])
        exit_price = float(summary["exit_price"])
        requested_reason = pos.get("requested_close_reason")
        reason = requested_reason or "closed_externally"
        try:
            sl_status = (
                self.exchange.fetch_order(pos["sl_order_id"], symbol)
                if pos.get("sl_order_id") else None
            )
        except Exception:
            sl_status = None
        try:
            tp2_status = (
                self.exchange.fetch_order(pos["tp2_order_id"], symbol)
                if pos.get("tp2_order_id") else None
            )
        except Exception:
            tp2_status = None

        if sl_status and sl_status.get("status") == "closed":
            protected = (
                pos.get("be_moved")
                or pos.get("profit_lock_r") is not None
                or (
                    pos.get("action") == "buy" and exit_price >= pos["entry_price"]
                )
                or (
                    pos.get("action") == "sell" and exit_price <= pos["entry_price"]
                )
            )
            reason = "protective_stop" if protected else "stop_loss"
        elif tp2_status and tp2_status.get("status") == "closed":
            reason = "take_profit"
        elif pos.get("tp1_done") and not requested_reason:
            reason = "take_profit"

        pos["exit_price"] = round(exit_price, 6)
        pos["pnl"] = round(realized, 6)
        pos["close_reason"] = reason
        pos["status"] = "closed"
        pos["closed_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        pos["pnl_source"] = "bybit_closed_pnl"
        pos["pnl_reconciled"] = True
        pos["closed_pnl_record_count"] = summary["records"]
        pos["closed_pnl_covered_size"] = summary["covered_size"]
        pos["accounting_status"] = "closed_pnl_confirmed"
        pos["exchange_flat"] = True
        base = pos.get("margin") or pos.get("value", 0)
        if base:
            pos["pnl_pct"] = round(realized / base * 100, 2)

        if realized > 0:
            self.wins += 1
        else:
            self.losses += 1
        self.total_pnl = round(self.total_pnl + realized, 6)
        finalize_post_trade(pos)

        for oid in (
            pos.get("sl_order_id"),
            pos.get("tp1_order_id"),
            pos.get("tp2_order_id"),
        ):
            if oid:
                try:
                    self.exchange.cancel_order(oid, symbol)
                except Exception:
                    pass

        logger.info(
            f"[LiveTrader] LIVE POSITION CLOSED #{pos['id']} | {symbol} | "
            f"Reason: {reason} | Net PnL: ${realized:.4f} [Bybit confirmed]"
        )
        self._persist_trade(pos)
        self._persist_account()
        return pos

    # ── Manual / strategy-rule closes (manual-close endpoint, time-stop) ──
    def partial_close(self, trade: dict, level: float, fraction: float = 0.5,
                      reason: str = "take_profit_1") -> float | None:
        """Places a real reduce-only market order for `fraction` of the
        position. (TP1 fills via the resting limit order are handled by
        sync_position/_handle_tp1_fill; this path is for any other
        programmatic partial-close trigger.) Returns None (trade untouched)
        if the real order fails -- same "never fabricate success" rule as
        close_position."""
        symbol = trade["symbol"]
        close_side = "sell" if trade["action"] == "buy" else "buy"
        try:
            close_qty = self.exchange.amount_to_precision(symbol, trade["size"] * fraction)
            order = self.exchange.close_market(symbol, close_side, close_qty)
        except Exception as e:
            logger.error(f"[LiveTrader] Partial close failed for #{trade['id']} {symbol}: {e}")
            self._critical_alert(
                f"Partial close FAILED for {symbol} #{trade['id']} -- position size unchanged on Bybit. {e}")
            return None
        fill_price = float(order.get("average") or order.get("price") or level)
        filled_qty = float(order.get("filled") or close_qty)
        exit_fee = float((order.get("fee") or {}).get("cost") or 0.0)

        if trade["action"] == "buy":
            gross = (fill_price - trade["entry_price"]) * filled_qty
        else:
            gross = (trade["entry_price"] - fill_price) * filled_qty
        net = round(gross - exit_fee, 4)

        trade["size"]  = round(trade["size"] - filled_qty, 8)
        trade["value"] = round(trade["size"] * trade["entry_price"], 2)
        trade["fees_paid"] = round(trade.get("fees_paid", 0) + exit_fee, 4)
        trade["realized_partial"] = round(trade.get("realized_partial", 0) + net, 4)
        trade["tp1_done"] = True
        update_excursion(trade, fill_price)

        logger.info(f"[LiveTrader] PARTIAL CLOSE #{trade['id']} | {symbol} | "
                   f"{filled_qty:.6f} @ {fill_price:.4f} | Net: ${net:.2f}")
        self._persist_trade(trade)
        return net

    def close_position(self, trade: dict, exit_level: float, reason: str) -> dict | None:
        """Full close via a real reduce-only market order. `exit_level` is
        advisory only (logging context) -- the real fill price comes from
        the order response, not the caller's price estimate.

        Returns None (and leaves `trade` completely untouched) if the real
        close order fails. Marking a position "closed" locally with a
        fabricated fill price when the exchange still shows it open would
        be exactly the same class of local/real state divergence that
        caused the ETH.USDT duplicate-entry incident, just in the opposite
        direction -- the caller must NOT remove the position from
        open_positions in that case; sync_position keeps monitoring the
        still-real position on the next cycle."""
        symbol = trade["symbol"]
        close_side = "sell" if trade["action"] == "buy" else "buy"
        try:
            order = self.exchange.close_market(symbol, close_side, trade["size"])
        except Exception as e:
            # The close order can fail because the position was ALREADY
            # closed for real (its own SL/TP fired, or it was closed
            # externally) while we weren't looking -- observed in
            # production as Bybit's "current position is zero, cannot fix
            # reduce-only order qty". Told apart from a genuine failure by
            # checking the real position right now: if it's flat, this
            # isn't a failure to alert on forever (a stalled time-stop would
            # otherwise retry and fail identically every cycle) -- it's a
            # close that already happened, so reconcile it properly with
            # real PnL instead.
            try:
                still_open = self.exchange.fetch_position(symbol)
            except Exception:
                still_open = "unknown"  # couldn't verify -- fall through to the honest failure path

            if still_open is None:
                logger.info(f"[LiveTrader] #{trade['id']} {symbol} was already closed on Bybit "
                           f"(close attempt got: {e}) -- reconciling with real data")
                return self._handle_external_close(trade)

            logger.error(f"[LiveTrader] Close order failed for #{trade['id']} {symbol}: {e}")
            self._critical_alert(
                f"Manual/forced close FAILED for {symbol} #{trade['id']} -- position still open on Bybit. {e}")
            return None

        trade["requested_close_reason"] = reason
        trade["close_order_id"] = order.get("id")
        trade["close_fill_confirmed"] = bool(
            order.get(
                "fill_confirmed",
                order.get("filled") and (order.get("average") or order.get("price")),
            )
        )
        trade["close_fee_confirmed"] = bool(
            order.get(
                "fee_confirmed",
                isinstance(order.get("fee"), dict)
                and order.get("fee", {}).get("cost") is not None,
            )
        )
        trade["accounting_status"] = "closed_pnl_reconciliation_pending"
        self._persist_trade(trade)

        try:
            still_open = self.exchange.fetch_position(symbol)
        except Exception as exc:
            logger.warning(
                f"[LiveTrader] Could not verify flat position after close "
                f"for #{trade['id']} {symbol}: {exc}"
            )
            return None
        if still_open is not None:
            logger.warning(
                f"[LiveTrader] Close order for #{trade['id']} {symbol} returned, "
                "but Bybit still reports an open position; reconciliation deferred."
            )
            return None
        return self._handle_external_close(trade)

    # ── Reconciliation entry point (called once per scan cycle by ScannerAgent) ──
    def reconcile_zero_pnl_history(self, closed_trades: list[dict]) -> int:
        """Repair legacy zero-PnL closes from Bybit before they feed stats."""
        repaired = 0
        for trade in closed_trades:
            if not trade.get("live"):
                continue
            if trade.get("pnl_reconciled"):
                continue
            if abs(float(trade.get("pnl") or 0.0)) > 1e-12:
                continue
            if not trade.get("opened_ts"):
                continue
            summary = self._fetch_closed_pnl_summary(trade)
            if not summary:
                continue
            trade["pnl"] = round(float(summary["pnl"]), 6)
            trade["exit_price"] = round(float(summary["exit_price"]), 6)
            trade["pnl_source"] = "bybit_closed_pnl_history_repair"
            trade["pnl_reconciled"] = True
            trade["closed_pnl_record_count"] = summary["records"]
            trade["closed_pnl_covered_size"] = summary["covered_size"]
            trade["accounting_status"] = "closed_pnl_confirmed"
            base = trade.get("margin") or trade.get("value", 0)
            if base:
                trade["pnl_pct"] = round(float(trade["pnl"]) / base * 100, 2)
            self._persist_trade(trade)
            repaired += 1

        if repaired:
            self.wins = sum(1 for row in closed_trades if float(row.get("pnl") or 0) > 0)
            self.losses = sum(1 for row in closed_trades if float(row.get("pnl") or 0) <= 0)
            self.total_pnl = round(
                sum(float(row.get("pnl") or 0.0) for row in closed_trades),
                6,
            )
            self._persist_account()
            logger.info(
                f"[LiveTrader] Repaired {repaired} legacy zero-PnL trade(s) "
                "from Bybit Closed PnL."
            )
        return repaired

    def reconcile_orphans(self, known_symbols: set[str]) -> None:
        """A real Bybit position with no matching local trade is alerted,
        never auto-touched -- matches the 'bot does not touch positions it
        doesn't recognize' rule from the reference live bot. One bulk fetch
        for the whole account rather than one call per symbol -- also
        catches an orphan on a symbol outside our configured universe,
        which a per-symbol loop would have missed entirely."""
        try:
            live_positions = self.exchange.fetch_all_positions()
        except Exception as e:
            logger.warning(f"[LiveTrader] reconcile_orphans fetch failed: {e}")
            return
        for symbol, live_pos in live_positions.items():
            if symbol in known_symbols:
                continue
            self._critical_alert(
                f"Unrecognized open position on {symbol} (size {live_pos.get('contracts')}) -- "
                f"not tracked by WOLF STREET. Check manually; not touched automatically.")

    def _critical_alert(self, message: str) -> None:
        if self.store:
            self.store.add_critical_alert(message)
