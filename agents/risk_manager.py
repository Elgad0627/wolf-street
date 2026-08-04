from agents.base_agent import BaseAgent
import os
from loguru import logger
from utils import costs


def _env_percent(name: str, default_pct: float, max_pct: float) -> float:
    try:
        value = float(os.getenv(name, str(default_pct)))
    except (TypeError, ValueError):
        value = default_pct
    return max(0.0, min(value, max_pct)) / 100.0


def _env_float(name: str, default: float, minimum: float, maximum: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        value = default
    return max(minimum, min(value, maximum))


class RiskManagerAgent(BaseAgent):
    """
    Professional risk management with a real margin model:
    - ATR-based Stop Loss and Take Profit (1.5×ATR SL, 3×ATR TP → 1:2 R:R)
    - Fixed-fractional sizing: configurable account risk per trade (1% default)
    - Leverage defines margin requirement (default 3x, hard cap 10x)
    - Free-margin guard: a position must fit into unreserved balance
    - Liquidation price computed for every position (isolated margin)
    - Daily drawdown circuit breaker
    """
    MAX_LEVERAGE       = 10.0
    VOL_LEVERAGE_BUDGET = 0.08    # auto-leverage: 1% ATR → 8x, 2% → 4x, 4% → 2x
    RISK_PER_TRADE     = _env_percent("RISK_PER_TRADE_PCT", 1.0, 10.0)
    MARGIN_PER_TRADE   = _env_percent("MARGIN_PER_TRADE_PCT", 0.0, 95.0)
    ATR_SL_MULTIPLIER  = 1.5
    ATR_TP_MULTIPLIER  = 3.0      # 1:2 R:R
    MIN_ATR_RATIO      = 0.003    # ATR must be at least 0.3% of price
    MAX_DAILY_DRAWDOWN = 0.03     # Stop trading if down 3% today
    MARGIN_BUFFER      = 0.95     # never use the last 5% of free margin

    # Portfolio limits: 12 correlated crypto symbols are NOT 12 independent bets
    MAX_OPEN_POSITIONS = 3
    MAX_SAME_DIRECTION = 2
    MAX_CLUSTER_RISK   = _env_percent("MAX_CLUSTER_RISK_PCT", 2.0, 10.0)
    MAX_TOTAL_NOTIONAL = _env_float(
        "MAX_TOTAL_NOTIONAL_MULTIPLIER", 3.0, 1.0, 10.0
    )
    MAJORS             = {"BTC/USDT", "ETH/USDT"}
    TP1_R              = 1.0      # first target: 1R (close half, protect the rest)
    TP2_R              = 1.5      # runner target: live MFE showed price reaches
                                  # 1.9-2.2R but never 2.2R itself (0/22 fills) —
                                  # 1.5R is inside the observed excursion range
    ATR_STOP_FLOOR     = 0.8      # structural stop may not sit closer than 0.8×ATR
    MAX_COST_FRACTION_OF_R = 0.15 # round-trip fees+slippage must stay ≤15% of risk

    @classmethod
    def cluster_of(cls, symbol: str) -> str:
        return "majors" if symbol in cls.MAJORS else "alts"

    def __init__(self):
        super().__init__("RiskManager")

    def analyze(self, trade_proposal: dict) -> dict:
        """
        trade_proposal keys:
            action, symbol, price, balance, atr,
            daily_start_balance (optional), open_positions (optional list),
            requested_leverage / stop_loss_pct / take_profit_pct (optional)
        """
        action  = trade_proposal.get("action", "hold")
        symbol  = trade_proposal.get("symbol", "?/USDT")
        price   = trade_proposal.get("price", 0)
        balance = trade_proposal.get("balance", 10000)
        atr     = trade_proposal.get("atr", 0)
        daily_start = trade_proposal.get("daily_start_balance", balance)
        open_positions = trade_proposal.get("open_positions", [])
        requested_leverage = self._positive_number(trade_proposal.get("requested_leverage"))
        stop_loss_pct = self._positive_number(trade_proposal.get("stop_loss_pct"))
        take_profit_pct = self._positive_number(trade_proposal.get("take_profit_pct"))
        stop_price = self._positive_number(trade_proposal.get("stop_price"))
        exit_model = trade_proposal.get("exit_model")
        fixed_grid = self._normalize_fixed_grid(trade_proposal.get("tp_grid"))
        risk_multiplier = self._positive_number(trade_proposal.get("risk_multiplier")) or 1.0
        if os.getenv("PLAYBOOK_SIZE_MULTIPLIER_ENABLED", "1") != "1":
            risk_multiplier = 1.0
        risk_multiplier = max(0.0, min(risk_multiplier, 1.0))
        has_fixed_grid = exit_model == "fixed_grid"
        if has_fixed_grid and (not stop_price or not fixed_grid):
            return self._deny("fixed_grid requires stop_price and tp_grid")
        has_custom_exits = bool(stop_loss_pct or take_profit_pct or stop_price or has_fixed_grid)

        # --- Guard: no price ---
        if not price or price <= 0:
            return self._deny("No valid price provided")

        # --- Guard: already has open position on this symbol ---
        open_syms = [p.get("symbol") for p in open_positions]
        if symbol in open_syms:
            return self._deny(f"Already holding position on {symbol}")

        # --- Portfolio guards: position count, direction crowding, cluster risk ---
        if len(open_positions) >= self.MAX_OPEN_POSITIONS:
            return self._deny(f"Max {self.MAX_OPEN_POSITIONS} open positions reached")

        same_direction = sum(1 for p in open_positions if p.get("action") == action)
        if same_direction >= self.MAX_SAME_DIRECTION:
            return self._deny(f"Already {same_direction} positions in the same direction "
                              f"— correlated crypto is one big bet")

        cluster = self.cluster_of(symbol)
        cluster_risk = sum(p.get("risk_amount", 0) for p in open_positions
                           if self.cluster_of(p.get("symbol", "")) == cluster)
        if not self.MARGIN_PER_TRADE:
            target_risk_check = balance * self.RISK_PER_TRADE * risk_multiplier
            if cluster_risk + target_risk_check > balance * self.MAX_CLUSTER_RISK:
                return self._deny(f"Cluster '{cluster}' risk cap: ${cluster_risk:.0f} already at "
                                  f"risk, adding ${target_risk_check:.0f} exceeds "
                                  f"{self.MAX_CLUSTER_RISK*100:.0f}% of balance")

        # --- Guard: daily drawdown limit ---
        daily_pnl_pct = (balance - daily_start) / daily_start if daily_start > 0 else 0
        if daily_pnl_pct < -self.MAX_DAILY_DRAWDOWN:
            return self._deny(f"Daily drawdown limit hit ({daily_pnl_pct*100:.1f}%). No new trades today.")

        # --- Guard: ATR sanity ---
        if not atr or atr <= 0:
            # Estimate 1% ATR if missing
            atr = price * 0.01
        atr_ratio = atr / price
        if atr_ratio < self.MIN_ATR_RATIO and not has_custom_exits:
            return self._deny(f"ATR too small ({atr_ratio*100:.3f}%) — market not moving")

        # --- SL / TP calculation ---
        tp1 = None
        tp2 = None
        tp3 = None
        tp_grid = None
        if has_fixed_grid:
            fixed_error = self._validate_fixed_grid(action, price, stop_price, fixed_grid)
            if fixed_error:
                return self._deny(fixed_error)
            sl_distance = abs(price - stop_price)
            stop_loss = round(stop_price, 6)
            tp_grid = fixed_grid
            take_profit = fixed_grid[-1]["price"]
            tp1 = fixed_grid[0]["price"]
            tp2 = fixed_grid[1]["price"]
            tp3 = fixed_grid[2]["price"] if len(fixed_grid) > 2 else None
            tp_distance = abs(take_profit - price)
        elif stop_price:
            # Structural stop from the playbook engine: exits are R-based —
            # TP1 at 1R (half off, stop to breakeven), TP2 at 2.2R for the runner
            if action == "buy" and stop_price >= price:
                return self._deny(f"Structural stop {stop_price:.4f} is above entry {price:.4f}")
            if action == "sell" and stop_price <= price:
                return self._deny(f"Structural stop {stop_price:.4f} is below entry {price:.4f}")
            sl_distance = abs(price - stop_price)
            # Noise floor: a structural stop tighter than 0.8×ATR sits inside
            # ordinary candle noise (5 of 9 live losses had stop < 0.85×ATR) —
            # keep the setup but push the stop out to the floor; sizing below
            # keeps risk at 1% so the position simply gets smaller.
            atr_floor = self.ATR_STOP_FLOOR * atr
            if sl_distance < atr_floor:
                logger.info(f"[RiskManager] Widening structural stop for {symbol}: "
                            f"{sl_distance:.6f} < {self.ATR_STOP_FLOOR}×ATR ({atr_floor:.6f})")
                sl_distance = atr_floor
                stop_price = price - sl_distance if action == "buy" else price + sl_distance
            tp_distance = self.TP2_R * sl_distance
            stop_loss = round(stop_price, 6)
            if action == "buy":
                tp1 = round(price + self.TP1_R * sl_distance, 6)
                tp2 = round(price + tp_distance, 6)
                take_profit = tp2
            else:
                tp1 = round(price - self.TP1_R * sl_distance, 6)
                tp2 = round(price - tp_distance, 6)
                take_profit = tp2
        else:
            sl_distance = price * stop_loss_pct / 100 if stop_loss_pct else atr * self.ATR_SL_MULTIPLIER
            tp_distance = price * take_profit_pct / 100 if take_profit_pct else atr * self.ATR_TP_MULTIPLIER
            if sl_distance <= 0 or tp_distance <= 0:
                return self._deny("Invalid stop-loss or take-profit distance")

            if action == "buy":
                stop_loss   = round(price - sl_distance, 6)
                take_profit = round(price + tp_distance, 6)
            else:  # sell
                stop_loss   = round(price + sl_distance, 6)
                take_profit = round(price - tp_distance, 6)

        # --- R:R check ---
        rr_ratio = tp_distance / sl_distance
        if rr_ratio < 1.5 and not has_fixed_grid:
            return self._deny(f"Risk:Reward ratio too low ({rr_ratio:.2f}). Minimum 1.5 required.")

        # --- Cost guard: fees must not eat the edge ---
        # Round-trip taker fees + entry slippage as a fraction of one R.
        # A 0.36% stop pays ~30% of its risk unit in costs before the market
        # even moves — live audit showed tight-stop trades were net losers
        # (45% WR vs 73% for wide-stop ones). Deny anything above 15%.
        cost_pct = 2 * costs.TAKER_FEE + costs.SLIPPAGE_ENTRY
        cost_fraction = cost_pct * price / sl_distance
        if cost_fraction > self.MAX_COST_FRACTION_OF_R:
            return self._deny(
                f"Costs would eat {cost_fraction*100:.0f}% of risk (max "
                f"{self.MAX_COST_FRACTION_OF_R*100:.0f}%) — stop too tight at "
                f"{sl_distance/price*100:.2f}% of price")

        # --- Leverage: user-requested (capped) or picked by the desk itself ---
        if requested_leverage:
            leverage = max(1.0, min(requested_leverage, self.MAX_LEVERAGE))
            leverage_mode = "requested"
        else:
            leverage = self._auto_leverage(price, sl_distance, atr_ratio)
            leverage_mode = "auto"

        # --- Position sizing ---
        # In margin mode the percentage changes quantity only. Entry quality,
        # leverage and every SL/TP level remain exactly as calculated above.
        if self.MARGIN_PER_TRADE:
            target_margin = balance * self.MARGIN_PER_TRADE
            position_value = target_margin * leverage
            position_size = position_value / price
            sizing_mode = "margin"
        else:
            target_risk = balance * self.RISK_PER_TRADE * risk_multiplier
            position_size = target_risk / sl_distance
            position_value = position_size * price
            sizing_mode = "risk"

        # --- Free-margin guard: margin + entry fee must fit unreserved balance ---
        used_margin = sum(p.get("margin", 0) for p in open_positions)
        free_margin = balance - used_margin
        if free_margin <= 0:
            return self._deny("No free margin — all balance is reserved by open positions")

        margin = position_value / leverage
        entry_fee = costs.taker_fee(position_value)
        budget = free_margin * self.MARGIN_BUFFER
        if margin + entry_fee > budget:
            # Scale the position down to what free margin allows
            scale = budget / (margin + entry_fee)
            if scale < 0.25:
                return self._deny(
                    f"Insufficient free margin (${free_margin:.2f}) for a meaningful position")
            position_size  *= scale
            position_value *= scale
            margin         *= scale
            entry_fee       = costs.taker_fee(position_value)

        # --- Total notional cap across the whole book ---
        total_notional = sum(p.get("value", 0) for p in open_positions)
        if total_notional + position_value > self.MAX_TOTAL_NOTIONAL * balance:
            return self._deny(f"Total notional cap: ${total_notional:.0f} open + "
                              f"${position_value:.0f} new > {self.MAX_TOTAL_NOTIONAL:.0f}× balance")

        actual_risk = position_size * sl_distance
        cluster_risk_cap = balance * self.MAX_CLUSTER_RISK
        if self.MARGIN_PER_TRADE and (
            cluster_risk + actual_risk > cluster_risk_cap + 1e-9
        ):
            return self._deny(f"Cluster '{cluster}' risk cap: ${cluster_risk:.2f} already at "
                              f"risk, adding ${actual_risk:.2f} exceeds "
                              f"{self.MAX_CLUSTER_RISK*100:.0f}% of balance")

        # Liquidation must sit strictly beyond the stop, otherwise the stop is fiction
        liq_price = costs.liquidation_price(price, leverage, action)
        if action == "buy" and liq_price >= stop_loss:
            return self._deny(
                f"Liquidation ({liq_price:.4f}) would hit before stop ({stop_loss:.4f}) — lower leverage")
        if action == "sell" and liq_price <= stop_loss:
            return self._deny(
                f"Liquidation ({liq_price:.4f}) would hit before stop ({stop_loss:.4f}) — lower leverage")

        logger.info(
            f"[RiskManager] {action.upper()} {symbol} | Entry: {price:.4f} | "
            f"SL: {stop_loss:.4f} | TP: {take_profit:.4f} | Liq: {liq_price:.4f} | "
            f"Lev: {leverage:.1f}x | Margin: ${margin:.2f} | Size: {position_size:.6f} | "
            f"Risk: ${actual_risk:.2f} | R:R 1:{rr_ratio:.1f}"
        )

        return {
            "status": "approved",
            "leverage": round(leverage, 2),
            "position_size": round(position_size, 6),
            "position_value": round(position_value, 2),
            "margin": round(margin, 2),
            "free_margin_after": round(free_margin - margin, 2),
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "tp1": tp1,
            "tp2": tp2,
            "tp3": tp3,
            "tp_grid": tp_grid,
            "cluster": self.cluster_of(symbol),
            "liq_price": round(liq_price, 6),
            "risk_amount": round(actual_risk, 2),
            "risk_multiplier": round(risk_multiplier, 2),
            "rr_ratio": round(rr_ratio, 2),
            "atr": round(atr, 6),
            "sl_distance": round(sl_distance, 6),
            "tp_distance": round(tp_distance, 6),
            "entry_fee": round(entry_fee, 4),
            "sizing_mode": sizing_mode,
            "target_margin_pct": round(self.MARGIN_PER_TRADE * 100, 2),
            "leverage_mode": leverage_mode,
            "requested_leverage": requested_leverage,
            "exit_model": "fixed_grid" if has_fixed_grid else (
                "strategy_pct" if has_custom_exits else "atr"
            ),
        }

    def _auto_leverage(self, price: float, sl_distance: float, atr_ratio: float) -> float:
        """The desk picks its own leverage:
        - liquidation must sit at least 2 stop-distances beyond entry, so the
          stop always fires long before liquidation;
        - volatile markets get less leverage (vol budget / ATR ratio);
        - hard cap MAX_LEVERAGE, floor 1x."""
        liq_safe = 1.0 / (2.0 * sl_distance / price + costs.MAINT_MARGIN_RATE)
        vol_cap = self.VOL_LEVERAGE_BUDGET / max(atr_ratio, 1e-9)
        return max(1.0, round(min(self.MAX_LEVERAGE, liq_safe, vol_cap), 1))

    def _deny(self, reason: str) -> dict:
        logger.warning(f"[RiskManager] DENIED: {reason}")
        return {"status": "denied", "reason": reason}

    def _positive_number(self, value):
        try:
            value = float(value)
        except (TypeError, ValueError):
            return None
        return value if value > 0 else None

    def _normalize_fixed_grid(self, value):
        if not isinstance(value, list):
            return None
        grid = []
        for row in value:
            if not isinstance(row, dict):
                return None
            price = self._positive_number(row.get("price"))
            fraction = self._positive_number(row.get("fraction"))
            if not price or not fraction:
                return None
            grid.append({"price": round(price, 6), "fraction": fraction})
        return grid or None

    def _validate_fixed_grid(self, action: str, price: float, stop_price: float,
                             grid: list[dict]) -> str | None:
        if action not in ("buy", "sell"):
            return "fixed_grid action must be buy or sell"
        if len(grid) not in (2, 3):
            return "fixed_grid requires 2 or 3 take-profit levels"
        total_fraction = sum(g["fraction"] for g in grid)
        if abs(total_fraction - 1.0) > 1e-6:
            return "fixed_grid fractions must sum to 1.0"
        prices = [g["price"] for g in grid]
        if action == "buy":
            if stop_price >= price:
                return f"Structural stop {stop_price:.4f} is above entry {price:.4f}"
            if any(tp <= price for tp in prices):
                return "fixed_grid buy targets must be above entry"
            if prices != sorted(prices):
                return "fixed_grid buy targets must be ascending"
        else:
            if stop_price <= price:
                return f"Structural stop {stop_price:.4f} is below entry {price:.4f}"
            if any(tp >= price for tp in prices):
                return "fixed_grid sell targets must be below entry"
            if prices != sorted(prices, reverse=True):
                return "fixed_grid sell targets must be descending"
        return None
