"""
Cost model for honest paper execution on USDT perpetuals.
All entries/exits are treated as taker orders. Parameters follow the
project's verified backtesting conventions: commissions and slippage
are always applied, funding accrues every 8 hours.
"""

TAKER_FEE          = 0.00055   # 0.055% per side
SLIPPAGE_ENTRY     = 0.0005    # 0.05% market entry
SLIPPAGE_STOP      = 0.0010    # 0.10% stop fill (fills against the trader)
SLIPPAGE_TP        = 0.0002    # 0.02% take-profit fill
FUNDING_RATE_8H    = 0.0001    # 0.01% per 8h; longs pay, shorts receive
FUNDING_PERIOD_SEC = 8 * 3600
MAINT_MARGIN_RATE  = 0.005     # 0.5% maintenance margin (isolated)

_EXIT_SLIPPAGE = {
    "stop_loss":       SLIPPAGE_STOP,
    "protective_stop": SLIPPAGE_STOP,   # breakeven stop after TP1
    "trail_stop":      SLIPPAGE_STOP,
    "take_profit":     SLIPPAGE_TP,
    "take_profit_1":   SLIPPAGE_TP,
    "time_stop":       SLIPPAGE_ENTRY,  # market close, entry-grade slippage
    "manual_close":    SLIPPAGE_ENTRY,
    "liquidation":     SLIPPAGE_STOP,
}


def entry_fill_price(price: float, action: str) -> float:
    """Market entry fills slightly against the trader."""
    return price * (1 + SLIPPAGE_ENTRY) if action == "buy" else price * (1 - SLIPPAGE_ENTRY)


def exit_fill_price(level: float, action: str, reason: str) -> float:
    """Exit fill at the given level with reason-specific slippage.

    For a long every exit is a sell (slippage pushes the fill down);
    for a short every exit is a buy (slippage pushes the fill up).
    A take-profit never fills better than its level.
    """
    slip = _EXIT_SLIPPAGE.get(reason, SLIPPAGE_ENTRY)
    return level * (1 - slip) if action == "buy" else level * (1 + slip)


def taker_fee(notional: float) -> float:
    return abs(notional) * TAKER_FEE


def liquidation_price(entry: float, leverage: float, action: str) -> float:
    """Isolated-margin approximation: initial margin is lost when the
    adverse move eats it down to maintenance margin."""
    move = max(1.0 / max(leverage, 1.0) - MAINT_MARGIN_RATE, MAINT_MARGIN_RATE)
    return entry * (1 - move) if action == "buy" else entry * (1 + move)
