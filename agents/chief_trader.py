import time
from datetime import datetime, timezone

from agents.base_agent import BaseAgent
from loguru import logger
from utils import costs
from utils.post_trade import initialize_excursion, update_excursion, finalize_post_trade
from utils.ai_pipeline import market_allows_action, trade_approved
from utils.strategy_version import current_strategy_version


class ChiefTradingAgent(BaseAgent):
    """
    Execution and accounting core. Decisions come from the PlaybookEngine
    (Regime → Setup → Trigger); this agent turns an approved decision into a
    paper position and manages the money honestly:
    - Executes with full costs: taker fees, slippage, funding
    - Partial exits: TP1 closes half, the runner trails
    - Tracks net P&L (after all costs) and performance statistics
    - Persists account and trades through an attached Store
    """

    def __init__(self, risk_manager, store=None):
        super().__init__("ChiefTrader")
        self.risk_manager = risk_manager
        self.store = store
        self.balance             = 10000.0
        self.daily_start_balance = 10000.0
        self.daily_anchor_date   = None
        self.next_trade_id       = 1
        self.trade_history       = []
        self.wins                = 0
        self.losses              = 0
        self.total_pnl           = 0.0

    @property
    def win_rate(self):
        total = self.wins + self.losses
        return (self.wins / total) if total > 0 else 0.5

    # ── Persistence ──
    def restore_account(self):
        """Load the account snapshot from the store (if any)."""
        if not self.store:
            return
        snapshot = self.store.get_meta("account")
        if not snapshot:
            return
        self.balance             = snapshot.get("balance", self.balance)
        self.daily_start_balance = snapshot.get("daily_start_balance", self.balance)
        self.daily_anchor_date   = snapshot.get("daily_anchor_date")
        self.next_trade_id       = snapshot.get("next_trade_id", 1)
        self.wins                = snapshot.get("wins", 0)
        self.losses              = snapshot.get("losses", 0)
        self.total_pnl           = snapshot.get("total_pnl", 0.0)
        logger.info(f"[ChiefTrader] Account restored: balance ${self.balance:.2f}, "
                    f"{self.wins}W/{self.losses}L, next trade #{self.next_trade_id}")

    def _persist_account(self):
        if not self.store:
            return
        self.store.set_meta("account", {
            "balance": self.balance,
            "daily_start_balance": self.daily_start_balance,
            "daily_anchor_date": self.daily_anchor_date,
            "next_trade_id": self.next_trade_id,
            "wins": self.wins,
            "losses": self.losses,
            "total_pnl": self.total_pnl,
        })

    def _persist_trade(self, trade: dict):
        if self.store:
            self.store.save_trade(trade)

    # ── Daily circuit-breaker anchor ──
    def ensure_daily_anchor(self):
        """Reset the daily drawdown reference at every UTC day rollover."""
        today = datetime.now(timezone.utc).date().isoformat()
        if self.daily_anchor_date != today:
            self.daily_anchor_date = today
            self.daily_start_balance = self.balance
            self._persist_account()
            logger.info(f"[ChiefTrader] Daily anchor reset: ${self.balance:.2f} ({today} UTC)")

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
            logger.warning("[ChiefTrader] Trade denied: missing APPROVE_TRADE from AI")
            return None

        if not is_strategy_b:
            allowed, reason = market_allows_action(decision.get("market_decision"), symbol, action)
            if not allowed:
                logger.warning(f"[ChiefTrader] Trade denied by MarketDecision: {reason}")
                return None
            if (decision.get("market_decision") or {}).get("risk_level") == "HIGH":
                logger.warning("[ChiefTrader] Trade denied: MarketDecision risk is HIGH")
                return None

        if self._has_open_strategy_position(decision, open_positions):
            logger.warning("[ChiefTrader] Trade denied: strategy already has an open position")
            return None

        self.ensure_daily_anchor()

        proposal = {
            "action": action,
            "symbol": symbol,
            "price": current_price,
            "balance": self.balance,
            "atr": atr,
            "daily_start_balance": self.daily_start_balance,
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
            logger.warning(f"[ChiefTrader] Trade denied: {risk.get('reason')}")
            return None

        # Honest fill: market entry slips against us, taker fee paid immediately
        fill_price = costs.entry_fill_price(current_price, action)
        entry_fee  = costs.taker_fee(risk["position_size"] * fill_price)
        self.balance = round(self.balance - entry_fee, 4)

        trade = {
            "id": self.next_trade_id,
            "symbol": symbol,
            "strategy_version": current_strategy_version(),
            "action": action,
            "signal_price": current_price,
            "entry_price": round(fill_price, 6),
            "leverage": risk["leverage"],
            "size": risk["position_size"],
            "value": risk["position_value"],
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
            "initial_size": risk["position_size"],
            "realized_partial": 0.0,
            "high_water": round(fill_price, 6),
            "low_water": round(fill_price, 6),
            "risk_per_unit": risk["sl_distance"],
            "opened_ts": time.time(),
            "liq_price": risk["liq_price"],
            "cluster": risk.get("cluster"),
            "risk_amount": risk["risk_amount"],
            "rr_ratio": risk["rr_ratio"],
            "atr": risk["atr"],
            "status": "open",
            "pnl": 0.0,
            "pnl_pct": 0.0,
            "entry_fee": round(entry_fee, 4),
            "fees_paid": round(entry_fee, 4),
            "funding_paid": 0.0,
            "last_funding_ts": time.time(),
            "confidence": decision.get("confidence", 0),
            "scores": decision.get("scores", {}),
            "source": decision.get("source", "chief_trader"),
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
        }
        initialize_excursion(trade)
        self.next_trade_id += 1

        logger.info(
            f"[ChiefTrader] TRADE OPENED #{trade['id']} | "
            f"{action.upper()} {symbol} @ {fill_price:.4f} (signal {current_price:.4f}) | "
            f"Size: {trade['size']:.6f} | Lev: {trade['leverage']}x | "
            f"Margin: ${trade['margin']:.2f} | Fee: ${entry_fee:.2f} | "
            f"SL: {trade['sl']:.4f} | TP: {trade['tp']:.4f} | Liq: {trade['liq_price']:.4f} | "
            f"Source: {trade['source']}"
        )
        self.trade_history.append(trade)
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
        """Update an open position's unrealized net P&L (costs included)."""
        update_excursion(trade, current_price)
        if trade["action"] == "buy":
            gross = (current_price - trade["entry_price"]) * trade["size"]
        else:
            gross = (trade["entry_price"] - current_price) * trade["size"]

        net = gross - trade.get("fees_paid", 0) - trade.get("funding_paid", 0)
        trade["pnl_gross"] = round(gross, 4)
        trade["pnl"] = round(net, 4)
        trade["current_price"] = round(current_price, 6)
        base = trade.get("margin") or trade.get("value", 0)
        if base > 0:
            trade["pnl_pct"] = round(net / base * 100, 2)
        return trade

    def partial_close(self, trade: dict, level: float, fraction: float = 0.5,
                      reason: str = "take_profit_1") -> float:
        """Close a fraction of the position at the given level (TP1: half off).

        Returns the realized net for the closed part; the position stays open
        with proportionally reduced size, notional, margin and funding.
        """
        close_size = trade["size"] * fraction
        fill = costs.exit_fill_price(level, trade["action"], reason)
        if trade["action"] == "buy":
            gross = (fill - trade["entry_price"]) * close_size
        else:
            gross = (trade["entry_price"] - fill) * close_size
        exit_fee = costs.taker_fee(fill * close_size)
        funding_share = round(trade.get("funding_paid", 0) * fraction, 4)
        net = round(gross - exit_fee - funding_share, 4)

        trade["size"]          = round(trade["size"] - close_size, 8)
        trade["value"]         = round(trade["size"] * trade["entry_price"], 2)
        trade["margin"]        = round(trade["margin"] * (1 - fraction), 4)
        trade["funding_paid"]  = round(trade.get("funding_paid", 0) - funding_share, 4)
        trade["fees_paid"]     = round(trade.get("fees_paid", 0) + exit_fee, 4)
        trade["realized_partial"] = round(trade.get("realized_partial", 0) + net, 4)
        trade["tp1_done"]      = True
        update_excursion(trade, fill)

        self.balance = round(self.balance + net, 4)

        logger.info(
            f"[ChiefTrader] TP1 PARTIAL #{trade['id']} | {trade['symbol']} | "
            f"{fraction*100:.0f}% off @ {fill:.4f} | Net: ${net:.2f} | "
            f"Runner size: {trade['size']:.6f} | Balance: ${self.balance:.2f}"
        )
        self._persist_trade(trade)
        self._persist_account()
        return net

    def close_position(self, trade: dict, exit_level: float, reason: str) -> dict:
        """Close a position at the given level with honest costs.

        exit_level is the SL/TP/liquidation level (or current market price
        for manual closes); slippage and taker fee are applied on top.
        """
        action = trade["action"]

        if reason == "liquidation":
            # Isolated margin: the position's entire margin is lost
            fill = costs.exit_fill_price(exit_level, action, reason)
            net = -round(trade.get("margin", 0), 4)
            exit_fee = 0.0
        else:
            fill = costs.exit_fill_price(exit_level, action, reason)
            if action == "buy":
                gross = (fill - trade["entry_price"]) * trade["size"]
            else:
                gross = (trade["entry_price"] - fill) * trade["size"]
            exit_fee = costs.taker_fee(fill * trade["size"])
            # Entry fee was already deducted from balance at open
            net = gross - exit_fee - trade.get("funding_paid", 0)

        # net is the balance delta at close (entry fee already left the balance
        # at open, partial exits were credited as they happened); realized is
        # the trade's full result including the entry fee and all partials.
        realized = net - trade.get("entry_fee", 0) + trade.get("realized_partial", 0)

        trade["exit_price"]   = round(fill, 6)
        trade["exit_fee"]     = round(exit_fee, 4)
        trade["fees_paid"]    = round(trade.get("fees_paid", 0) + exit_fee, 4)
        trade["pnl"]          = round(realized, 4)
        trade["close_reason"] = reason
        trade["status"]       = "closed"
        # Stamped before _persist_trade below: PositionManager stamps it too,
        # but only after persistence — the DB copy used to keep closed_at=None
        # and the per-symbol cooldown silently died on every restart.
        trade["closed_at"]    = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        base = trade.get("margin") or trade.get("value", 0)
        if base > 0:
            trade["pnl_pct"] = round(realized / base * 100, 2)
        finalize_post_trade(trade)

        self.balance   = round(self.balance + net, 4)
        self.total_pnl = round(self.total_pnl + realized, 4)

        if realized > 0:
            self.wins += 1
        else:
            self.losses += 1

        logger.info(
            f"[ChiefTrader] POSITION CLOSED #{trade['id']} | "
            f"{trade['symbol']} | Reason: {reason} | Fill: {fill:.4f} | "
            f"Net PnL: ${realized:.2f} (fees ${trade['fees_paid']:.2f}, "
            f"funding ${trade.get('funding_paid', 0):.2f}) | "
            f"New Balance: ${self.balance:.2f}"
        )

        self._persist_trade(trade)
        self._persist_account()
        return trade
