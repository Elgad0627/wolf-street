import pytest

from agents.live_trader import LiveTradingAgent
from agents.risk_manager import RiskManagerAgent
from utils import strategy_b
from utils.store import Store
from utils.ai_pipeline import fallback_market_decision


class FakeBybitExecutor:
    """Stands in for BybitExecutor -- canned responses, no network. Mirrors
    only the methods LiveTradingAgent actually calls."""

    def __init__(self):
        self.equity = 1000.0
        self.min_qty = None
        self.min_notional = None
        self.orders: dict[str, dict] = {}
        self._next_id = 1
        self.leverage_calls = []
        self.cancelled = []
        self.market_entry_calls = 0
        self.fail_stop_market = False
        self.fail_reduce_only_limit = False
        self.fail_close_market = False
        self.position = None
        self.all_positions: dict = {}
        self.closed_pnl_records = []
        self.closed_pnl_calls = 0

    def _new_id(self) -> str:
        oid = f"o{self._next_id}"
        self._next_id += 1
        return oid

    def fetch_equity(self):
        return self.equity

    def get_market_limits(self, symbol):
        return {"min_qty": self.min_qty, "min_notional": self.min_notional, "max_leverage": 100}

    def amount_to_precision(self, symbol, qty):
        if self.min_qty and qty < self.min_qty:
            # Mirrors real ccxt/Bybit behavior: amount_to_precision RAISES
            # (does not silently round) when the amount is below the
            # exchange's minimum step.
            raise ValueError(f"amount of {symbol} must be greater than minimum "
                            f"amount precision of {self.min_qty}")
        return round(qty, 6)

    def price_to_precision(self, symbol, price):
        return round(price, 6)

    def set_leverage(self, symbol, leverage):
        self.leverage_calls.append((symbol, leverage))
        return True

    def market_entry(self, symbol, side, qty):
        self.market_entry_calls += 1
        return {"id": self._new_id(), "average": 100.0, "filled": qty, "fee": {"cost": 0.05}}

    def place_stop_market(self, symbol, side, qty, trigger_price):
        if self.fail_stop_market:
            raise RuntimeError("SL placement failed")
        oid = self._new_id()
        self.orders[oid] = {"id": oid, "status": "open"}
        return {"id": oid}

    def place_reduce_only_limit(self, symbol, side, qty, price):
        if self.fail_reduce_only_limit:
            raise RuntimeError("TP placement failed")
        oid = self._new_id()
        self.orders[oid] = {"id": oid, "status": "open", "filled": qty, "average": price,
                            "fee": {"cost": 0.02}}
        return {"id": oid}

    def close_market(self, symbol, side, qty):
        if self.fail_close_market:
            raise RuntimeError("close order failed")
        return {"id": self._new_id(), "average": 100.0, "filled": qty, "fee": {"cost": 0.03}}

    def cancel_order(self, order_id, symbol):
        self.cancelled.append(order_id)

    def fetch_order(self, order_id, symbol):
        return self.orders.get(order_id)

    def fetch_position(self, symbol):
        return self.position

    def fetch_all_positions(self):
        return self.all_positions

    def fetch_closed_pnl(self, symbol, since_ms=None):
        self.closed_pnl_calls += 1
        return self.closed_pnl_records


def make_live_trader():
    store = Store(":memory:")
    fake = FakeBybitExecutor()
    risk_manager = RiskManagerAgent()
    return LiveTradingAgent(risk_manager, store=store, bybit_executor=fake), fake, store


def buy_decision(**overrides):
    """A real PlaybookEngine decision always carries a structural stop_price
    -- without it RiskManagerAgent falls back to the plain ATR SL/TP path,
    which never sets tp1/tp2 (see agents/risk_manager.py), so tests that
    exercise the TP1 leg need this shape."""
    symbol = overrides.get("symbol", "BTC/USDT")
    decision = {
        "action": "buy",
        "symbol": symbol,
        "stop_price": 98.5,
        "ai_validation": {"decision": "APPROVE_TRADE", "reason": "test"},
        "market_decision": fallback_market_decision("test", [symbol], "ONLY_LONG"),
    }
    decision.update(overrides)
    return decision


def flash_decision(**overrides):
    """A Flash user-strategy decision has no structural stop_price -- only
    a flat stop_loss_pct/take_profit_pct. RiskManagerAgent's ATR/pct path
    never sets tp1/tp2 for this shape (see agents/risk_manager.py), which is
    exactly the case that must still get a real, full-size take-profit
    order rather than silently getting none at all."""
    symbol = overrides.get("symbol", "BTC/USDT")
    decision = {
        "action": "buy",
        "symbol": symbol,
        "source": "flash_strategy",
        "stop_loss_pct": 1.5,
        "take_profit_pct": 3.0,
        "ai_validation": {"decision": "APPROVE_TRADE", "reason": "test"},
        "market_decision": fallback_market_decision("test", [symbol], "ONLY_LONG"),
    }
    decision.update(overrides)
    return decision


# ── execute_trade ──
def test_execute_trade_happy_path_matches_paper_trade_shape():
    live, fake, store = make_live_trader()
    decision = buy_decision(confidence=0.8)
    trade = live.execute_trade(decision, current_price=100.0, atr=1.0, open_positions=[])

    assert trade is not None
    assert trade["symbol"] == "BTC/USDT"
    assert trade["action"] == "buy"
    assert trade["entry_price"] == 100.0          # real fill from the fake order response
    assert trade["size"] > 0
    assert trade["live"] is True
    assert trade["status"] == "open"
    assert trade["sl_order_id"] is not None       # real SL placed immediately
    assert trade["tp1_order_id"] is not None       # real TP1 placed immediately
    assert trade["tp2_order_id"] is not None       # real TP2 (runner target) placed immediately
    assert fake.leverage_calls and fake.leverage_calls[0][0] == "BTC/USDT"
    assert fake.market_entry_calls == 1


def test_execute_trade_flash_strategy_still_gets_a_real_take_profit():
    """Regression test: a decision without a structural stop_price (no
    tp1/tp2 split) must still place ONE full-size take-profit order on
    tp2_order_id -- a position must never end up with only a stop-loss."""
    live, fake, store = make_live_trader()
    decision = flash_decision()
    trade = live.execute_trade(decision, current_price=100.0, atr=1.0, open_positions=[])

    assert trade is not None
    assert trade["sl_order_id"] is not None
    assert trade["tp1_order_id"] is None    # no split -- there is no separate TP1 leg
    assert trade["tp2_order_id"] is not None  # but a full-size take-profit order still exists
    # the take-profit order covers the FULL entry size, not half
    tp_order = fake.orders[trade["tp2_order_id"]]
    assert tp_order["filled"] == trade["size"]


def test_execute_trade_survives_tp1_split_precision_crash():
    """Regression test for a real production incident: on a small account,
    HALF the entry size can round below the exchange's minimum step even
    though the FULL size clears it. amount_to_precision raises in that case
    -- and that exception must never escape execute_trade once the entry
    has already filled. It previously did: the crash meant execute_trade
    returned nothing, the real Bybit fill was never recorded in
    position_manager, and the very next scan cycle saw no open position and
    opened ANOTHER real one on the same symbol, compounding without limit."""
    live, fake, store = make_live_trader()
    decision = buy_decision()  # produces size ~6.667 at these inputs
    fake.min_qty = 5.0         # full size (6.667) clears it, half (~3.33) does not
    trade = live.execute_trade(decision, current_price=100.0, atr=1.0, open_positions=[])

    assert trade is not None                    # must return a trade, never crash
    assert trade["sl_order_id"] is not None
    assert trade["tp1_order_id"] is None         # split was skipped -- would have gone below min_qty
    assert trade["tp2_order_id"] is not None     # single full-size take-profit placed instead
    tp_order = fake.orders[trade["tp2_order_id"]]
    assert tp_order["filled"] == trade["size"]   # covers the FULL size, not a half that never existed


def test_fixed_grid_precision_fallback_uses_full_tp2_order():
    live, fake, _ = make_live_trader()
    fake.min_qty = 5.0
    decision = buy_decision(
        source="strategy_b", playbook="strategy_b", exit_model="fixed_grid",
        tp_grid=[{"price": 101.5, "fraction": 0.40},
                 {"price": 104.08, "fraction": 0.60}],
    )

    trade = live.execute_trade(decision, current_price=100.0, atr=1.0, open_positions=[])

    assert trade is not None
    assert trade["tp1_order_id"] is None
    assert trade["tp2_order_id"] is not None
    assert trade["tp3_order_id"] is None
    assert fake.orders[trade["tp2_order_id"]]["filled"] == trade["size"]


def test_execute_trade_denies_below_exchange_min_notional():
    live, fake, store = make_live_trader()
    fake.min_notional = 1_000_000  # no balance could ever clear this
    decision = buy_decision()
    trade = live.execute_trade(decision, current_price=100.0, atr=1.0, open_positions=[])
    assert trade is None
    assert fake.market_entry_calls == 0  # denied before any order was placed


def test_execute_trade_denied_while_kill_switch_paused():
    live, fake, store = make_live_trader()
    store.set_meta("live_trading_paused", True)
    decision = buy_decision()
    trade = live.execute_trade(decision, current_price=100.0, atr=1.0, open_positions=[])
    assert trade is None
    assert fake.market_entry_calls == 0


def test_sl_placement_failure_leaves_position_open_and_alerts():
    live, fake, store = make_live_trader()
    fake.fail_stop_market = True
    decision = buy_decision()
    trade = live.execute_trade(decision, current_price=100.0, atr=1.0, open_positions=[])

    assert trade is not None            # entry still succeeded
    assert trade["sl_order_id"] is None  # but it is unprotected
    alerts = store.load_critical_alerts()
    assert len(alerts) == 1
    assert "UNPROTECTED" in alerts[0]["message"]


# ── sync_position ──
def test_sync_position_recovers_missing_take_profit():
    """If the TP order failed at open time (or was somehow lost), the next
    sync cycle must notice tp2_order_id is empty and place one -- a live
    position should never sit indefinitely with only a stop-loss."""
    live, fake, store = make_live_trader()
    fake.fail_reduce_only_limit = True
    decision = buy_decision()
    trade = live.execute_trade(decision, current_price=100.0, atr=1.0, open_positions=[])
    assert trade["tp1_order_id"] is None
    assert trade["tp2_order_id"] is None  # placement failed at open

    fake.fail_reduce_only_limit = False  # exchange recovers
    fake.position = {"contracts": trade["size"], "unrealizedPnl": 1.0}
    result = live.sync_position(trade, current_price=100.5)

    assert result is None
    assert trade["tp2_order_id"] is not None  # recovered on the next cycle


def test_sync_position_tp1_fill_tightens_runner_stop():
    live, fake, store = make_live_trader()
    decision = buy_decision()
    trade = live.execute_trade(decision, current_price=100.0, atr=1.0, open_positions=[])
    old_sl_id = trade["sl_order_id"]
    tp1_id = trade["tp1_order_id"]

    # TP1's resting limit order filled on the exchange
    fake.orders[tp1_id]["status"] = "closed"
    fake.position = {"contracts": trade["size"] / 2, "unrealizedPnl": 3.0}

    result = live.sync_position(trade, current_price=101.0)

    assert result is None                       # still open -- runner remains
    assert trade["tp1_done"] is True
    assert trade["be_moved"] is True
    # Stop tightens to entry − 0.25R, NOT exact breakeven (audit 07.07:
    # BE-scratches were killing runners). entry=100, R=1.5 → 99.625.
    expected_sl = trade["entry_price"] - 0.25 * trade["risk_per_unit"]
    assert abs(trade["sl"] - expected_sl) < 1e-9
    assert trade["sl"] < trade["entry_price"]
    assert trade["sl_order_id"] != old_sl_id      # new SL placed
    assert old_sl_id in fake.cancelled             # old SL cancelled after the new one was live


def test_fixed_grid_tp1_fill_moves_stop_to_fee_aware_breakeven():
    """After TP1 the old +0.05% stop was below round-trip taker fees (~0.11%),
    so a supposed breakeven exit guaranteed a loss. The offset now includes
    actual entry fee, taker exit fee, and a buffer."""
    live, fake, store = make_live_trader()
    decision = buy_decision(
        source="strategy_b", playbook="strategy_b", exit_model="fixed_grid",
        tp_grid=[{"price": 101.0, "fraction": 0.40},
                 {"price": 102.72, "fraction": 0.35},
                 {"price": 104.48, "fraction": 0.25}],
    )
    trade = live.execute_trade(decision, current_price=100.0, atr=1.0, open_positions=[])
    assert trade["exit_model"] == "fixed_grid"
    tp1_id = trade["tp1_order_id"]
    old_sl_id = trade["sl_order_id"]

    fake.orders[tp1_id]["status"] = "closed"
    fake.position = {"contracts": trade["size"], "unrealizedPnl": 1.0}
    result = live.sync_position(trade, current_price=101.0)

    assert result is None
    assert trade["tp1_done"] is True
    entry_fee_pct = trade["entry_fee"] / (trade["initial_size"] * trade["entry_price"]) * 100
    expected_offset = strategy_b.breakeven_offset_pct(entry_fee_pct)
    fee_stop = trade["entry_price"] * (1 + expected_offset / 100)
    profit_stop = trade["entry_price"] + 0.20 * trade["risk_per_unit"]
    expected_sl = round(max(fee_stop, profit_stop), 6)
    assert trade["sl"] == pytest.approx(expected_sl)
    # Covers real entry fee, taker exit fee, and buffer—not a bare 0.05%.
    assert trade["sl"] >= trade["entry_price"] * (
        1 + (entry_fee_pct + strategy_b.TAKER_FEE_PCT) / 100)
    assert expected_offset > 0.05
    assert trade["sl_order_id"] != old_sl_id
    assert old_sl_id in fake.cancelled


def test_fixed_grid_profit_lock_arms_before_tp1():
    live, fake, _ = make_live_trader()
    decision = buy_decision(
        source="strategy_b", playbook="strategy_b", exit_model="fixed_grid",
        tp_grid=[{"price": 101.5, "fraction": 0.40},
                 {"price": 104.08, "fraction": 0.60}],
    )
    trade = live.execute_trade(decision, current_price=100.0, atr=1.0, open_positions=[])
    old_sl_id = trade["sl_order_id"]
    fake.position = {"contracts": trade["size"], "unrealizedPnl": 1.2}

    live.sync_position(trade, current_price=101.2)  # 0.8R MFE

    assert trade["tp1_done"] is False
    assert trade["profit_lock_r"] == 0.20
    assert trade["sl"] == pytest.approx(100.3)
    assert trade["sl_order_id"] != old_sl_id
    assert old_sl_id in fake.cancelled


def test_fixed_grid_tp2_closes_all_remaining_size():
    live, fake, _ = make_live_trader()
    decision = buy_decision(
        source="strategy_b", playbook="strategy_b", exit_model="fixed_grid",
        tp_grid=[{"price": 101.5, "fraction": 0.40},
                 {"price": 104.08, "fraction": 0.60}],
    )
    trade = live.execute_trade(decision, current_price=100.0, atr=1.0, open_positions=[])
    fake.position = {"contracts": trade["size"], "unrealizedPnl": 1.5}
    fake.orders[trade["tp1_order_id"]]["status"] = "closed"
    live.sync_position(trade, current_price=101.5)
    sl_after_tp1 = trade["sl_order_id"]

    fake.orders[trade["tp2_order_id"]]["status"] = "closed"
    fake.position = {"contracts": 0, "unrealizedPnl": 0.0}
    live.sync_position(trade, current_price=104.08)

    assert trade["tp2_done"] is True
    assert trade["size"] == 0
    assert trade["sl_order_id"] is None
    assert sl_after_tp1 in fake.cancelled


def test_sync_position_full_close_uses_real_pnl_and_reason():
    live, fake, store = make_live_trader()
    decision = buy_decision()
    trade = live.execute_trade(decision, current_price=100.0, atr=1.0, open_positions=[])
    sl_id = trade["sl_order_id"]

    fake.position = None  # exchange shows the position is flat
    fake.orders[sl_id]["status"] = "closed"  # the SL is what filled
    # Two records: a TP1 partial and the final close -- both must be summed.
    # Bybit's closedPnl already includes entry+exit fees, so nothing is
    # subtracted on top (the old records[-1]+realized_partial-entry_fee math
    # double-counted TP1 and dropped the runner -- audit 07.07).
    fake.closed_pnl_records = [
        {"info": {"closedPnl": "4.5", "avgExitPrice": "101.5"}},
        {"info": {"closedPnl": "8.0", "avgExitPrice": "97.0"}},
    ]

    closed = live.sync_position(trade, current_price=97.0)

    assert closed is not None
    assert closed["status"] == "closed"
    assert closed["close_reason"] == "stop_loss"
    assert closed["pnl"] == 12.5                # 4.5 + 8.0, no double-counting
    assert closed["exit_price"] == 97.0         # from the LAST record


# ── close_position / partial_close: never fabricate success ──
def test_close_position_success_returns_closed_trade():
    live, fake, store = make_live_trader()
    decision = buy_decision()
    trade = live.execute_trade(decision, current_price=100.0, atr=1.0, open_positions=[])
    fake.closed_pnl_records = [
        {"info": {"closedPnl": "-0.08", "avgExitPrice": "100.0"}}
    ]

    closed = live.close_position(trade, exit_level=105.0, reason="manual_close")

    assert closed is not None
    assert closed["status"] == "closed"
    assert closed["close_reason"] == "manual_close"
    assert closed["exit_price"] == 100.0  # real fill from the fake close_market response
    assert closed["pnl_source"] == "bybit_closed_pnl"


def test_flat_position_waits_for_closed_pnl_instead_of_recording_zero():
    live, fake, store = make_live_trader()
    trade = live.execute_trade(
        buy_decision(), current_price=100.0, atr=1.0, open_positions=[]
    )
    fake.position = None
    fake.closed_pnl_records = []

    pending = live.sync_position(trade, current_price=99.0)

    assert pending is None
    assert trade["status"] == "open"
    assert trade["accounting_status"] == "closed_pnl_reconciliation_pending"
    assert trade["closed_pnl_reconcile_attempts"] == 1
    assert "close_reason" not in trade
    assert fake.closed_pnl_calls == len(live.CLOSED_PNL_RETRY_DELAYS)

    fake.closed_pnl_records = [
        {"info": {"closedPnl": "-1.25", "avgExitPrice": "98.5"}}
    ]
    closed = live.sync_position(trade, current_price=98.5)

    assert closed is trade
    assert closed["status"] == "closed"
    assert closed["pnl"] == -1.25
    assert closed["pnl_source"] == "bybit_closed_pnl"
    assert closed["accounting_status"] == "closed_pnl_confirmed"


def test_closed_pnl_history_does_not_mix_a_later_trade_on_same_symbol():
    live, _, _ = make_live_trader()
    position = {
        "symbol": "BTC/USDT",
        "entry_price": 100.0,
        "initial_size": 1.0,
        "opened_ts": 1_000.0,
        "closed_ts": 1_010.0,
    }
    records = [
        {
            "timestamp": 1_005_000,
            "contracts": 1.0,
            "info": {"closedPnl": "2.5", "avgExitPrice": "102.5"},
        },
        {
            "timestamp": 1_020_000,
            "contracts": 1.0,
            "info": {"closedPnl": "-9.0", "avgExitPrice": "91.0"},
        },
    ]

    summary = live._summarize_closed_pnl(position, records)

    assert summary["pnl"] == 2.5
    assert summary["records"] == 1
    assert summary["exit_price"] == 102.5


def test_closed_pnl_summary_parses_raw_bybit_v5_record():
    live, _, _ = make_live_trader()
    position = {
        "symbol": "BTC/USDT",
        "entry_price": 100.0,
        "initial_size": 0.02,
        "opened_ts": 1_000.0,
    }
    records = [{
        "orderId": "close-1",
        "closedPnl": "-1.25",
        "qty": "0.02",
        "closedSize": "0.02",
        "avgExitPrice": "98.75",
        "createdTime": "1000000",
        "updatedTime": "1005000",
    }]

    summary = live._summarize_closed_pnl(position, records)

    assert summary == {
        "pnl": -1.25,
        "exit_price": 98.75,
        "records": 1,
        "covered_size": 0.02,
    }


def test_close_position_returns_none_and_leaves_trade_open_on_exchange_failure():
    """Regression guard: a failed real close order must NEVER be reported
    as a successful close -- that would desync local bookkeeping from the
    exchange in the same way the ETH.USDT incident did, just backwards
    (believing something is closed when Bybit still shows it open)."""
    live, fake, store = make_live_trader()
    decision = buy_decision()
    trade = live.execute_trade(decision, current_price=100.0, atr=1.0, open_positions=[])

    fake.fail_close_market = True
    fake.position = {"contracts": trade["size"]}  # Bybit confirms it's genuinely still open
    result = live.close_position(trade, exit_level=105.0, reason="manual_close")

    assert result is None
    assert trade["status"] == "open"           # completely untouched
    assert "close_reason" not in trade
    alerts = store.load_critical_alerts()
    assert any("close FAILED" in a["message"] for a in alerts)


def test_close_position_reconciles_when_already_closed_on_exchange():
    """Regression test for a real production incident: a stalled time-stop
    tried to force-close a position whose own SL had already fired for real
    while the machine was asleep. Bybit rejected the close order with
    "current position is zero" -- that must be treated as an already-closed
    position to reconcile (with real PnL), not as a failure to keep
    re-alerting on every cycle forever."""
    live, fake, store = make_live_trader()
    decision = buy_decision()
    trade = live.execute_trade(decision, current_price=100.0, atr=1.0, open_positions=[])

    fake.fail_close_market = True
    fake.position = None  # Bybit shows it's already flat
    fake.closed_pnl_records = [{"info": {"closedPnl": "5.0", "avgExitPrice": "98.5"}}]

    result = live.close_position(trade, exit_level=105.0, reason="time_stop")

    assert result is not None
    assert result["status"] == "closed"
    assert result["pnl"] == 5.0   # Bybit closedPnl is already net of all fees
    # no misleading "close FAILED, still open" alert -- it wasn't a failure
    alerts = store.load_critical_alerts()
    assert not any("close FAILED" in a["message"] for a in alerts)


def test_partial_close_returns_none_on_exchange_failure():
    live, fake, store = make_live_trader()
    decision = buy_decision()
    trade = live.execute_trade(decision, current_price=100.0, atr=1.0, open_positions=[])
    original_size = trade["size"]

    fake.fail_close_market = True
    result = live.partial_close(trade, level=101.0)

    assert result is None
    assert trade["size"] == original_size      # untouched, no phantom partial fill recorded


# ── reconcile_orphans ──
def test_reconcile_orphans_alerts_on_unrecognized_position():
    live, fake, store = make_live_trader()
    fake.all_positions = {"ETH/USDT": {"contracts": 0.05}}

    live.reconcile_orphans(known_symbols=set())

    alerts = store.load_critical_alerts()
    assert any("ETH/USDT" in a["message"] and "Unrecognized" in a["message"] for a in alerts)


def test_reconcile_orphans_skips_known_symbols():
    live, fake, store = make_live_trader()
    fake.all_positions = {"BTC/USDT": {"contracts": 0.01}}

    live.reconcile_orphans(known_symbols={"BTC/USDT"})

    assert store.load_critical_alerts() == []


# ── _update_trailing_stop ──
def test_trailing_stop_noop_before_tp1_done():
    live, fake, store = make_live_trader()
    pos = {"id": 1, "symbol": "BTC/USDT", "action": "buy", "size": 1.0,
          "sl": 95.0, "atr": 1.0, "tp1_done": False, "sl_order_id": "old"}
    live._update_trailing_stop(pos, current_price=110.0)
    assert pos["sl"] == 95.0
    assert pos["sl_order_id"] == "old"


def test_trailing_stop_not_armed_below_1_3R():
    """Before the runner reaches +1.3R the stop must NOT move -- the post-TP1
    stop (entry − 0.25R) stays put so the runner can breathe on the way to
    TP2 (audit 07.07: premature tightening was scratching runners)."""
    live, fake, store = make_live_trader()
    pos = {"id": 1, "symbol": "BTC/USDT", "action": "buy", "size": 1.0,
          "entry_price": 100.0, "risk_per_unit": 2.0,
          "sl": 99.5, "atr": 0.1, "tp1_done": True, "sl_order_id": "old",
          "high_water": 100.0}
    live._update_trailing_stop(pos, current_price=102.0)  # +1.0R < arm level (+1.3R = 102.6)
    assert pos["sl"] == 99.5
    assert pos["sl_order_id"] == "old"
    assert fake.cancelled == []


def test_trailing_stop_tightens_for_long_as_price_extends():
    live, fake, store = make_live_trader()
    pos = {"id": 1, "symbol": "BTC/USDT", "action": "buy", "size": 1.0,
          "entry_price": 100.0, "risk_per_unit": 2.0,
          "sl": 99.5, "atr": 1.0, "tp1_done": True, "sl_order_id": "old",
          "high_water": 100.0}
    live._update_trailing_stop(pos, current_price=110.0)  # +5R -- armed (>= +1.3R)
    # trail = max(entry(100), high_water(110) - 3*atr(1)) = 107 > old sl(99.5)
    assert pos["sl"] == 107.0
    assert pos["sl_order_id"] != "old"
    assert "old" in fake.cancelled


def test_trailing_stop_tightens_for_short_as_price_extends():
    live, fake, store = make_live_trader()
    pos = {"id": 1, "symbol": "BTC/USDT", "action": "sell", "size": 1.0,
          "entry_price": 100.0, "risk_per_unit": 2.0,
          "sl": 100.5, "atr": 1.0, "tp1_done": True, "sl_order_id": "old",
          "low_water": 100.0}
    live._update_trailing_stop(pos, current_price=90.0)  # -5R -- armed
    # trail = min(entry(100), low_water(90) + 3*atr(1)) = 93 < old sl(100.5)
    assert pos["sl"] == 93.0
    assert pos["sl_order_id"] != "old"
    assert "old" in fake.cancelled


def test_trailing_stop_floors_at_breakeven_once_armed():
    """Once armed, the stop can never sit below entry even when the 3×ATR
    chandelier would put it there -- from +1.3R on, a runner loss is no
    longer possible."""
    live, fake, store = make_live_trader()
    pos = {"id": 1, "symbol": "BTC/USDT", "action": "buy", "size": 1.0,
          "entry_price": 100.0, "risk_per_unit": 2.0,
          "sl": 99.5, "atr": 2.0, "tp1_done": True, "sl_order_id": "old",
          "high_water": 100.0}
    live._update_trailing_stop(pos, current_price=103.0)  # +1.5R -- armed
    # chandelier = 103 - 6 = 97 (below entry) -> floored at entry (100)
    assert pos["sl"] == 100.0
    assert pos["sl_order_id"] != "old"


def test_trailing_stop_does_nothing_on_retrace():
    live, fake, store = make_live_trader()
    pos = {"id": 1, "symbol": "BTC/USDT", "action": "buy", "size": 1.0,
          "entry_price": 100.0, "risk_per_unit": 2.0,
          "sl": 107.0, "atr": 1.0, "tp1_done": True, "sl_order_id": "old",
          "high_water": 110.0}
    live._update_trailing_stop(pos, current_price=105.0)  # pulled back from the high
    assert pos["sl"] == 107.0
    assert pos["sl_order_id"] == "old"
    assert fake.cancelled == []


def test_trailing_stop_failure_leaves_old_sl_in_place():
    live, fake, store = make_live_trader()
    fake.fail_stop_market = True
    pos = {"id": 1, "symbol": "BTC/USDT", "action": "buy", "size": 1.0,
          "entry_price": 100.0, "risk_per_unit": 2.0,
          "sl": 99.5, "atr": 1.0, "tp1_done": True, "sl_order_id": "old",
          "high_water": 100.0}
    live._update_trailing_stop(pos, current_price=110.0)  # would have tightened, but placement fails
    assert pos["sl"] == 99.5
    assert pos["sl_order_id"] == "old"
    assert fake.cancelled == []
