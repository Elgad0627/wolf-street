import asyncio
import json
from unittest.mock import AsyncMock, patch

from agents.raven import RavenAgent
from utils.llm_client import OpenRouterClient
from utils.store import Store


def run(coro):
    return asyncio.run(coro)


def make_raven():
    store = Store(":memory:")
    llm = OpenRouterClient(store=store, api_key=None)  # disabled, no network
    return RavenAgent(store=store, backtester=None, llm_client=llm), store


def losing_trade(symbol, playbook, i):
    from utils.strategy_version import current_strategy_version
    return {"id": i, "symbol": symbol, "playbook": playbook, "regime": "range",
           "close_reason": "stop_loss", "pnl": -5.0, "source": "playbook_engine",
           "strategy_version": current_strategy_version()}


def test_daily_cycle_runs_without_llm():
    raven, store = make_raven()
    state = {"closed_trades": [], "market_data": {}, "strategy": {}}
    run(raven.daily_cycle(state))
    assert raven.last_run_summary["exclusion_candidates"] == []
    assert raven.last_run_summary["mistake_patterns"] == []


def test_daily_cycle_proposes_exclusion_over_threshold():
    raven, store = make_raven()
    trades = [losing_trade("AVAX/USDT", "range_fade", i) for i in range(20)]
    state = {"closed_trades": trades, "market_data": {}, "strategy": {}}
    run(raven.daily_cycle(state))

    proposals = store.load_raven_proposals()
    assert len(proposals) == 1
    p = proposals[0]
    assert p["kind"] == "symbol_exclusion"
    assert p["symbol"] == "AVAX/USDT" and p["playbook"] == "range_fade"
    assert p["status"] == "pending"


def test_daily_cycle_does_not_duplicate_pending_proposal():
    raven, store = make_raven()
    trades = [losing_trade("AVAX/USDT", "range_fade", i) for i in range(20)]
    state = {"closed_trades": trades, "market_data": {}, "strategy": {}}
    run(raven.daily_cycle(state))
    run(raven.daily_cycle(state))  # second run, same evidence
    assert len(store.load_raven_proposals()) == 1


def test_last_run_summary_coin_playbook_stats_is_json_safe():
    """Regression: coin_playbook_stats() is keyed by (symbol, playbook) tuples
    internally, which FastAPI/jsonable_encoder cannot serialize as dict keys
    (caught live: TypeError: cannot use 'list' as a dict key). The summary
    must flatten it to a list of records instead."""
    raven, store = make_raven()
    trades = [losing_trade("AVAX/USDT", "range_fade", i) for i in range(3)]
    state = {"closed_trades": trades, "market_data": {}, "strategy": {}}
    run(raven.daily_cycle(state))

    stats = raven.last_run_summary["coin_playbook_stats"]
    assert isinstance(stats, list)
    assert stats[0]["symbol"] == "AVAX/USDT"
    assert stats[0]["playbook"] == "range_fade"
    assert stats[0]["trades"] == 3
    json.dumps(raven.last_run_summary)   # must not raise


def test_snapshot_regimes_reads_market_data():
    raven, store = make_raven()
    state = {"closed_trades": [], "market_data": {"BTC/USDT": {"regime": "trend_up"}}, "strategy": {}}
    run(raven.daily_cycle(state))
    snaps = store.load_regime_snapshots("BTC/USDT")
    assert len(snaps) == 1 and snaps[0]["regime"] == "trend_up"


def test_maybe_run_daily_only_runs_once_per_utc_day():
    raven, store = make_raven()
    state = {"closed_trades": [], "market_data": {}, "strategy": {}}
    run(raven.maybe_run_daily(state))
    first_summary = raven.last_run_summary
    run(raven.maybe_run_daily(state))  # same day -> no-op
    assert raven.last_run_summary is first_summary  # untouched, cycle didn't rerun


def test_maybe_run_daily_force_reruns():
    raven, store = make_raven()
    state = {"closed_trades": [], "market_data": {}, "strategy": {}}
    run(raven.maybe_run_daily(state))
    first_summary = raven.last_run_summary
    run(raven.maybe_run_daily(state, force=True))
    assert raven.last_run_summary is not first_summary  # rebuilt


def test_snapshot_shape():
    raven, store = make_raven()
    snap = raven.snapshot()
    assert "last_run" in snap and "proposals" in snap and "llm" in snap
    assert snap["llm"]["enabled"] is False


def test_decide_proposal_approve_writes_symbol_exclusion():
    raven, store = make_raven()
    trades = [losing_trade("AVAX/USDT", "range_fade", i) for i in range(20)]
    state = {"closed_trades": trades, "market_data": {}, "strategy": {}}
    run(raven.daily_cycle(state))
    proposal_id = store.load_raven_proposals()[0]["id"]

    result = run(raven.decide_proposal(proposal_id, "approve"))
    assert result["status"] == "approved"
    assert store.load_symbol_exclusions() == [["AVAX/USDT", "range_fade"]]


def test_decide_proposal_reject_does_not_write_exclusion():
    raven, store = make_raven()
    trades = [losing_trade("AVAX/USDT", "range_fade", i) for i in range(20)]
    state = {"closed_trades": trades, "market_data": {}, "strategy": {}}
    run(raven.daily_cycle(state))
    proposal_id = store.load_raven_proposals()[0]["id"]

    result = run(raven.decide_proposal(proposal_id, "reject"))
    assert result["status"] == "rejected"
    assert store.load_symbol_exclusions() == []


def test_decide_proposal_invalid_action_returns_none():
    raven, _store = make_raven()
    assert run(raven.decide_proposal(1, "explode")) is None


def test_decide_proposal_unknown_id_returns_none():
    raven, _store = make_raven()
    assert run(raven.decide_proposal(999, "approve")) is None


# ── check_recent_performance (review_flag) ──
def test_check_recent_performance_raises_review_flag_at_threshold():
    raven, store = make_raven()
    trades = [losing_trade("ATOM/USDT", "trend_pullback", i) for i in range(2)]
    raven.check_recent_performance({"closed_trades": trades})

    proposals = store.load_raven_proposals()
    assert len(proposals) == 1
    p = proposals[0]
    assert p["kind"] == "review_flag"
    assert p["symbol"] == "ATOM/USDT" and p["playbook"] == "trend_pullback"
    assert p["evidence"]["consecutive_losses"] == 2


def test_check_recent_performance_below_threshold_raises_nothing():
    raven, store = make_raven()
    trades = [losing_trade("ATOM/USDT", "trend_pullback", 1)]
    raven.check_recent_performance({"closed_trades": trades})
    assert store.load_raven_proposals() == []


def test_check_recent_performance_does_not_duplicate_pending_flag():
    raven, store = make_raven()
    trades = [losing_trade("ATOM/USDT", "trend_pullback", i) for i in range(2)]
    raven.check_recent_performance({"closed_trades": trades})
    raven.check_recent_performance({"closed_trades": trades})  # same evidence again
    assert len(store.load_raven_proposals()) == 1


def test_check_recent_performance_runs_far_below_exclusion_threshold():
    """The whole point of review_flag: it must fire well under Raven's
    15-trade symbol_exclusion bar."""
    raven, store = make_raven()
    trades = [losing_trade("ATOM/USDT", "trend_pullback", i) for i in range(2)]
    raven.check_recent_performance({"closed_trades": trades})
    assert len(trades) < raven.EXCLUSION_MIN_TRADES
    assert len(store.load_raven_proposals()) == 1


def test_check_recent_performance_activates_desk_guard_after_four_stop_losses():
    raven, store = make_raven()
    trades = [losing_trade("ATOM/USDT", "trend_pullback", i) for i in range(1, 5)]
    raven.check_recent_performance({"closed_trades": trades})

    guard = store.get_meta("desk_loss_guard")
    assert guard["active"] is True
    assert guard["mode"] == "pause_new_entries"
    assert guard["evidence_trade_ids"] == [1, 2, 3, 4]
    assert store.get_meta("live_trading_paused") is True
    assert store.load_critical_alerts()
    proposals = [p for p in store.load_raven_proposals() if p["kind"] == "desk_pause_review"]
    assert len(proposals) == 1
    assert proposals[0]["status"] == "auto_approved"


def test_check_recent_performance_dedups_same_desk_guard_evidence():
    raven, store = make_raven()
    trades = [losing_trade("ATOM/USDT", "trend_pullback", i) for i in range(1, 5)]
    raven.check_recent_performance({"closed_trades": trades})
    raven.check_recent_performance({"closed_trades": trades})

    proposals = [p for p in store.load_raven_proposals() if p["kind"] == "desk_pause_review"]
    assert len(proposals) == 1
    assert len(store.load_critical_alerts()) == 1


def test_check_recent_performance_does_not_reactivate_after_manual_resume():
    """Regression: manually resuming (active -> False) must stick until a
    genuinely NEW trade closes. Before the fix, the very next call with the
    SAME closed_trades (nothing new happened) would re-pause immediately,
    making the resume endpoint effectively a no-op."""
    raven, store = make_raven()
    trades = [losing_trade("ATOM/USDT", "trend_pullback", i) for i in range(1, 5)]
    raven.check_recent_performance({"closed_trades": trades})
    assert store.get_meta("desk_loss_guard")["active"] is True

    # Simulate POST /api/loss-guard/resume
    guard = store.get_meta("desk_loss_guard")
    guard["active"] = False
    guard["resolved_at"] = "2026-07-07 20:00:00"
    store.set_meta("desk_loss_guard", guard)
    store.set_meta("live_trading_paused", False)

    raven.check_recent_performance({"closed_trades": trades})  # same evidence, nothing new
    assert store.get_meta("desk_loss_guard")["active"] is False
    assert store.get_meta("live_trading_paused") is False


def test_check_recent_performance_reactivates_on_a_genuinely_new_streak():
    raven, store = make_raven()
    trades = [losing_trade("ATOM/USDT", "trend_pullback", i) for i in range(1, 5)]
    raven.check_recent_performance({"closed_trades": trades})

    guard = store.get_meta("desk_loss_guard")
    guard["active"] = False
    guard["resolved_at"] = "2026-07-07 20:00:00"
    store.set_meta("desk_loss_guard", guard)
    store.set_meta("live_trading_paused", False)

    # A brand new 5th loss closes -- evidence_trade_ids changes -> must re-arm
    new_trades = trades + [losing_trade("ATOM/USDT", "trend_pullback", 5)]
    raven.check_recent_performance({"closed_trades": new_trades})
    guard_after = store.get_meta("desk_loss_guard")
    assert guard_after["active"] is True
    assert guard_after["evidence_trade_ids"] == [1, 2, 3, 4, 5]


def test_flag_ai_validation_streak_raises_review_flag():
    raven, store = make_raven()
    raven.flag_ai_validation_streak("APE/USDT", "trend_pullback", 3, "equal_low_zone_stop_hunt")

    proposals = store.load_raven_proposals()
    assert len(proposals) == 1
    p = proposals[0]
    assert p["kind"] == "review_flag"
    assert p["symbol"] == "APE/USDT" and p["playbook"] == "trend_pullback"
    assert p["evidence"]["ai_committee_reject_streak"] == 3
    assert p["status"] == "pending"


def test_flag_ai_validation_streak_dedups_pending_flag():
    raven, store = make_raven()
    raven.flag_ai_validation_streak("APE/USDT", "trend_pullback", 3, "x")
    raven.flag_ai_validation_streak("APE/USDT", "trend_pullback", 4, "x")  # same pair, still pending
    assert len(store.load_raven_proposals()) == 1


def test_flag_ai_validation_streak_pauses_the_pair_via_pending_review():
    """The whole point: reusing review_flag means playbook_engine's existing
    pending_review gate stops the deterministic engine from even proposing
    this setup again -- not just the AI committee refusing it."""
    raven, store = make_raven()
    raven.flag_ai_validation_streak("APE/USDT", "trend_pullback", 3, "x")

    pending = {
        (p.get("symbol"), p.get("playbook"))
        for p in store.load_raven_proposals()
        if p.get("kind") == "review_flag" and p.get("status") == "pending"
    }
    assert ("APE/USDT", "trend_pullback") in pending


def test_decide_proposal_approve_review_flag_writes_symbol_exclusion():
    raven, store = make_raven()
    trades = [losing_trade("ATOM/USDT", "trend_pullback", i) for i in range(2)]
    raven.check_recent_performance({"closed_trades": trades})
    proposal_id = store.load_raven_proposals()[0]["id"]

    result = run(raven.decide_proposal(proposal_id, "approve"))
    assert result["status"] == "approved"
    assert store.load_symbol_exclusions() == [["ATOM/USDT", "trend_pullback"]]


# ── Shadow-tracking excluded pairs -- automatic reinclusion ──
class FakeDataManager:
    def __init__(self, prices: dict):
        self.prices = prices

    def fetch_ticker(self, symbol):
        price = self.prices.get(symbol)
        return {"last": price} if price is not None else None


def excluded_decision(playbook="trend_pullback", direction="buy", stop=95.0, atr=1.0):
    return {"setup": {"playbook": playbook, "direction": direction},
           "would_be_stop": stop, "would_be_atr": atr}


def test_track_shadow_entry_creates_one_position():
    raven, store = make_raven()
    raven.track_shadow_entry("LTC/USDT", excluded_decision(), 100.0)
    shadows = store.get_meta("shadow_positions", [])
    assert len(shadows) == 1
    s = shadows[0]
    assert s["symbol"] == "LTC/USDT" and s["playbook"] == "trend_pullback"
    assert s["tp1"] > s["entry_price"] > s["sl"]  # buy: stop below, target above
    assert s["tp2"] > s["tp1"]


def test_track_shadow_entry_does_not_duplicate_same_pair():
    raven, store = make_raven()
    raven.track_shadow_entry("LTC/USDT", excluded_decision(), 100.0)
    raven.track_shadow_entry("LTC/USDT", excluded_decision(), 101.0)
    assert len(store.get_meta("shadow_positions", [])) == 1


def test_update_shadow_positions_resolves_stop_loss():
    raven, store = make_raven()
    raven.track_shadow_entry("LTC/USDT", excluded_decision(stop=95.0, atr=1.0), 100.0)
    sl = store.get_meta("shadow_positions", [])[0]["sl"]

    raven.update_shadow_positions(FakeDataManager({"LTC/USDT": sl - 0.01}))

    assert store.get_meta("shadow_positions", []) == []
    results = store.get_meta("shadow_results", [])
    assert len(results) == 1
    assert results[0]["reason"] == "stop_loss"
    assert results[0]["r_multiple"] < 0


def test_update_shadow_positions_resolves_take_profit_after_tp1():
    raven, store = make_raven()
    raven.track_shadow_entry("LTC/USDT", excluded_decision(stop=95.0, atr=1.0), 100.0)
    pos = store.get_meta("shadow_positions", [])[0]

    # First cycle: price reaches TP1 -- still open (moved to breakeven)
    raven.update_shadow_positions(FakeDataManager({"LTC/USDT": pos["tp1"] + 0.01}))
    still_open = store.get_meta("shadow_positions", [])
    assert len(still_open) == 1
    assert still_open[0]["tp1_done"] is True

    # Second cycle: price reaches TP2 -- resolved as a win
    raven.update_shadow_positions(FakeDataManager({"LTC/USDT": pos["tp2"] + 0.01}))
    assert store.get_meta("shadow_positions", []) == []
    results = store.get_meta("shadow_results", [])
    assert results[-1]["reason"] == "take_profit"
    assert results[-1]["r_multiple"] > 0


def test_update_shadow_positions_time_stop_without_progress():
    raven, store = make_raven()
    stale = "2020-01-01 00:00:00"  # far enough in the past to trip the 4h time-stop
    store.set_meta("shadow_positions", [{
        "symbol": "LTC/USDT", "playbook": "trend_pullback", "action": "buy",
        "entry_price": 100.0, "sl": 95.0, "tp1": 105.0, "tp2": 111.0,
        "sl_distance": 5.0, "atr": 1.0, "tp1_done": False,
        "high_water": 100.0, "low_water": 100.0, "opened_at": stale,
    }])
    raven.update_shadow_positions(FakeDataManager({"LTC/USDT": 100.2}))  # barely moved
    assert store.get_meta("shadow_positions", []) == []
    results = store.get_meta("shadow_results", [])
    assert results[0]["reason"] == "time_stop"


def test_maybe_reinclude_fires_at_threshold_with_positive_pf():
    raven, store = make_raven()
    store.add_symbol_exclusion("LTC/USDT", "trend_pullback")
    results = ([{"symbol": "LTC/USDT", "playbook": "trend_pullback", "r_multiple": 1.5}] * 6
              + [{"symbol": "LTC/USDT", "playbook": "trend_pullback", "r_multiple": -1.0}] * 4)

    raven._maybe_reinclude(results)

    assert store.load_symbol_exclusions() == []
    proposals = store.load_raven_proposals()
    assert len(proposals) == 1
    assert proposals[0]["kind"] == "reinclusion"
    assert proposals[0]["status"] == "auto_approved"


def test_maybe_reinclude_does_not_fire_below_trade_threshold():
    raven, store = make_raven()
    store.add_symbol_exclusion("LTC/USDT", "trend_pullback")
    results = [{"symbol": "LTC/USDT", "playbook": "trend_pullback", "r_multiple": 1.5}] * 9  # one short

    raven._maybe_reinclude(results)

    assert store.load_symbol_exclusions() == [["LTC/USDT", "trend_pullback"]]
    assert store.load_raven_proposals() == []


def test_maybe_reinclude_does_not_fire_below_pf_threshold():
    raven, store = make_raven()
    store.add_symbol_exclusion("LTC/USDT", "trend_pullback")
    results = ([{"symbol": "LTC/USDT", "playbook": "trend_pullback", "r_multiple": 1.0}] * 5
              + [{"symbol": "LTC/USDT", "playbook": "trend_pullback", "r_multiple": -1.0}] * 5)  # PF == 1.0, not > 1.0

    raven._maybe_reinclude(results)

    assert store.load_symbol_exclusions() == [["LTC/USDT", "trend_pullback"]]
    assert store.load_raven_proposals() == []


def test_search_hypotheses_uses_injected_symbols_not_paper_default():
    from utils.data_manager import SYMBOLS as PAPER_SYMBOLS
    store = Store(":memory:")
    llm = OpenRouterClient(store=store, api_key=None)
    custom_symbols = ["ONLYTHIS/USDT"]
    raven = RavenAgent(store=store, backtester=None, llm_client=llm, symbols=custom_symbols)
    assert raven.symbols == custom_symbols
    assert raven.symbols != PAPER_SYMBOLS


# ── Strategy rotation: strategy_switch proposal ──
def fake_hypothesis(text, pf, expectancy, train_pf=1.2, trades=12):
    return {
        "strategy_text": text,
        "strategy": {"action": "buy", "conditions": [], "raw": text},
        "walk_forward": {
            "test": {"profit_factor": pf, "expectancy_r": expectancy, "trades": trades},
            "train": {"profit_factor": train_pf},
        },
        "source": "random",
    }


def test_propose_strategy_switch_picks_best_expectancy_candidate():
    raven, store = make_raven()
    divergence = {"strategy_name": "old strat", "live_expectancy_r": -0.2,
                 "backtest_expectancy_r": 0.5, "diverging": True}
    weaker = fake_hypothesis("A", pf=1.5, expectancy=0.3)
    stronger = fake_hypothesis("B", pf=2.0, expectancy=0.6)

    raven._propose_strategy_switch(divergence, [weaker, stronger])

    proposals = store.load_raven_proposals()
    assert len(proposals) == 1
    p = proposals[0]
    assert p["kind"] == "strategy_switch"
    assert p["strategy_text"] == "B"
    assert p["replaces"] == "old strat"
    assert p["status"] == "pending"


def test_propose_strategy_switch_dedups_while_pending():
    raven, store = make_raven()
    divergence = {"strategy_name": "old", "live_expectancy_r": -0.1, "backtest_expectancy_r": 0.4}
    hyp = fake_hypothesis("A", pf=1.5, expectancy=0.3)

    raven._propose_strategy_switch(divergence, [hyp])
    raven._propose_strategy_switch(divergence, [hyp])

    assert len(store.load_raven_proposals()) == 1


def test_daily_cycle_proposes_switch_when_diverging_with_fresh_hypotheses():
    import agents.raven as raven_module
    raven, store = make_raven()
    trades = [losing_trade("ATOM/USDT", "trend_pullback", i) for i in range(3)]
    state = {"closed_trades": trades, "market_data": {}, "strategy": {"raw": "old strat"}}

    fake_divergence = {"strategy_name": "old strat", "live_expectancy_r": -0.3,
                       "backtest_expectancy_r": 0.5, "diverging": True}
    hyp = fake_hypothesis("new strategy", pf=1.8, expectancy=0.4)

    with patch.object(raven_module, "live_vs_backtest_divergence", return_value=fake_divergence), \
         patch.object(raven, "_search_hypotheses", new=AsyncMock(return_value=[hyp])):
        run(raven.daily_cycle(state))

    proposals = [p for p in store.load_raven_proposals() if p.get("kind") == "strategy_switch"]
    assert len(proposals) == 1
    assert proposals[0]["replaces"] == "old strat"


class FakeOrderflowSource:
    def __init__(self, bid_qty=100.0, ask_qty=100.0,
                 buy_trades=8, sell_trades=2, trade_amount=10.0,
                 mid_step=0.0):
        self.bid_qty = bid_qty
        self.ask_qty = ask_qty
        self.buy_trades = buy_trades
        self.sell_trades = sell_trades
        self.trade_amount = trade_amount
        self.mid_step = mid_step
        self.book_calls = 0

    def fetch_order_book(self, symbol, limit=50):
        mid = 100.0 + self.book_calls * self.mid_step
        self.book_calls += 1
        return {
            "bids": [[mid - 0.01, self.bid_qty], [mid - 0.05, self.bid_qty]],
            "asks": [[mid + 0.01, self.ask_qty], [mid + 0.05, self.ask_qty]],
        }

    def fetch_recent_trades(self, symbol, limit=100):
        sides = ["buy"] * self.buy_trades + ["sell"] * self.sell_trades
        return [
            {
                "side": side,
                "price": 100.0,
                "amount": self.trade_amount,
                "timestamp": index * 1_000,
            }
            for index, side in enumerate(sides)
        ]


def make_orderflow_raven(source):
    store = Store(":memory:")
    raven = RavenAgent(
        store=store,
        backtester=None,
        llm_client=None,
        orderflow_source=source,
    )
    return raven, store


def test_orderflow_gate_allows_liquid_directional_tape(monkeypatch):
    monkeypatch.setenv("ORDERFLOW_SAMPLES", "2")
    monkeypatch.setenv("ORDERFLOW_SAMPLE_INTERVAL_SEC", "0")
    raven, store = make_orderflow_raven(FakeOrderflowSource())

    result = raven.assess_order_flow(
        "BTC/USDT", {"action": "buy"}, price=100.0
    )

    assert result["trade_allowed"] is True
    assert result["reason"] == "orderflow_confirmed"
    assert result["score"] > 0
    assert result["metrics"]["recent_notional_usdt"] >= 1_000
    assert store.get_meta("raven_last_orderflow")["symbol"] == "BTC/USDT"


def test_orderflow_gate_blocks_thin_book(monkeypatch):
    monkeypatch.setenv("ORDERFLOW_SAMPLES", "2")
    monkeypatch.setenv("ORDERFLOW_SAMPLE_INTERVAL_SEC", "0")
    raven, _ = make_orderflow_raven(
        FakeOrderflowSource(bid_qty=5.0, ask_qty=5.0)
    )

    result = raven.assess_order_flow(
        "BTC/USDT", {"action": "buy"}, price=100.0
    )

    assert result["trade_allowed"] is False
    assert result["reason"] == "orderflow_depth_too_thin"


def test_orderflow_gate_blocks_inactive_tape(monkeypatch):
    monkeypatch.setenv("ORDERFLOW_SAMPLES", "2")
    monkeypatch.setenv("ORDERFLOW_SAMPLE_INTERVAL_SEC", "0")
    raven, _ = make_orderflow_raven(
        FakeOrderflowSource(buy_trades=2, sell_trades=2, trade_amount=0.5)
    )

    result = raven.assess_order_flow(
        "BTC/USDT", {"action": "buy"}, price=100.0
    )

    assert result["trade_allowed"] is False
    assert result["reason"] == "orderflow_tape_inactive"


def test_orderflow_gate_blocks_executed_flow_against_entry(monkeypatch):
    monkeypatch.setenv("ORDERFLOW_SAMPLES", "2")
    monkeypatch.setenv("ORDERFLOW_SAMPLE_INTERVAL_SEC", "0")
    raven, _ = make_orderflow_raven(
        FakeOrderflowSource(buy_trades=1, sell_trades=9)
    )

    result = raven.assess_order_flow(
        "BTC/USDT", {"action": "buy"}, price=100.0
    )

    assert result["trade_allowed"] is False
    assert result["reason"] == "orderflow_strongly_against_trade"
    assert result["score"] < 0


def test_orderflow_gate_allows_counterflow_absorbed_by_bid_wall(monkeypatch):
    monkeypatch.setenv("ORDERFLOW_SAMPLES", "2")
    monkeypatch.setenv("ORDERFLOW_SAMPLE_INTERVAL_SEC", "0")
    raven, _ = make_orderflow_raven(
        FakeOrderflowSource(
            bid_qty=300.0,
            ask_qty=100.0,
            buy_trades=1,
            sell_trades=9,
            trade_amount=50.0,
        )
    )

    result = raven.assess_order_flow(
        "XRP/USDT", {"action": "buy"}, price=100.0
    )

    assert result["trade_allowed"] is True
    assert result["reason"] == "orderflow_counterflow_absorbed_by_persistent_wall"
    assert result["metrics"]["counterflow_absorbed"] is True
    assert result["metrics"]["book_support_stability"] == 1.0


def test_orderflow_gate_allows_counterflow_absorbed_by_ask_wall(monkeypatch):
    monkeypatch.setenv("ORDERFLOW_SAMPLES", "2")
    monkeypatch.setenv("ORDERFLOW_SAMPLE_INTERVAL_SEC", "0")
    raven, _ = make_orderflow_raven(
        FakeOrderflowSource(
            bid_qty=100.0,
            ask_qty=300.0,
            buy_trades=9,
            sell_trades=1,
            trade_amount=50.0,
        )
    )

    result = raven.assess_order_flow(
        "XRP/USDT", {"action": "sell"}, price=100.0
    )

    assert result["trade_allowed"] is True
    assert result["reason"] == "orderflow_counterflow_absorbed_by_persistent_wall"
    assert result["metrics"]["directional_book_imbalance"] > 0


def test_orderflow_gate_blocks_counterflow_when_wall_breaks(monkeypatch):
    monkeypatch.setenv("ORDERFLOW_SAMPLES", "2")
    monkeypatch.setenv("ORDERFLOW_SAMPLE_INTERVAL_SEC", "0")
    raven, _ = make_orderflow_raven(
        FakeOrderflowSource(
            bid_qty=300.0,
            ask_qty=100.0,
            buy_trades=1,
            sell_trades=9,
            trade_amount=50.0,
            mid_step=-0.01,
        )
    )

    result = raven.assess_order_flow(
        "XRP/USDT", {"action": "buy"}, price=100.0
    )

    assert result["trade_allowed"] is False
    assert result["reason"] == "orderflow_strongly_against_trade"
    assert result["metrics"]["counterflow_absorbed"] is False
    assert result["metrics"]["micro_move_bps"] < -0.25


def test_orderflow_gate_blocks_aggressive_flow_without_price_response(monkeypatch):
    monkeypatch.setenv("ORDERFLOW_SAMPLES", "2")
    monkeypatch.setenv("ORDERFLOW_SAMPLE_INTERVAL_SEC", "0")
    raven, _ = make_orderflow_raven(
        FakeOrderflowSource(
            bid_qty=300.0,
            ask_qty=100.0,
            buy_trades=8,
            sell_trades=2,
            trade_amount=50.0,
        )
    )

    result = raven.assess_order_flow(
        "XRP/USDT", {"action": "buy"}, price=100.0
    )

    assert result["trade_allowed"] is False
    assert result["reason"] == "orderflow_absorption_no_price_response"
    assert result["metrics"]["trade_rate_usdt_sec"] > 2_000
    assert result["metrics"]["micro_move_bps"] == 0.0


def test_orderflow_gate_blocks_large_directional_notional_at_low_rate(monkeypatch):
    monkeypatch.setenv("ORDERFLOW_SAMPLES", "2")
    monkeypatch.setenv("ORDERFLOW_SAMPLE_INTERVAL_SEC", "0")
    raven, _ = make_orderflow_raven(
        FakeOrderflowSource(
            bid_qty=300.0,
            ask_qty=100.0,
            buy_trades=9,
            sell_trades=1,
            trade_amount=15.0,
        )
    )

    result = raven.assess_order_flow(
        "AVAX/USDT", {"action": "buy"}, price=100.0
    )

    assert result["trade_allowed"] is False
    assert result["reason"] == "orderflow_absorption_no_price_response"
    assert result["metrics"]["trade_rate_usdt_sec"] < 2_000
    assert result["metrics"]["aligned_directional_notional_usdt"] > 8_000
    assert result["metrics"]["absorption_activity"] is True


def test_orderflow_quality_scales_directional_tape_against_book_depth(monkeypatch):
    monkeypatch.setenv("ORDERFLOW_SAMPLES", "2")
    monkeypatch.setenv("ORDERFLOW_SAMPLE_INTERVAL_SEC", "0")
    shallow, _ = make_orderflow_raven(
        FakeOrderflowSource(bid_qty=100.0, ask_qty=100.0)
    )
    deep, _ = make_orderflow_raven(
        FakeOrderflowSource(bid_qty=10_000.0, ask_qty=10_000.0)
    )

    shallow_result = shallow.assess_order_flow(
        "APT/USDT", {"action": "buy"}, price=100.0
    )
    deep_result = deep.assess_order_flow(
        "APT/USDT", {"action": "buy"}, price=100.0
    )

    assert shallow_result["trade_allowed"] is True
    assert deep_result["trade_allowed"] is True
    assert (
        shallow_result["metrics"]["directional_impact_ratio"]
        > deep_result["metrics"]["directional_impact_ratio"]
    )
    assert shallow_result["quality_score"] > deep_result["quality_score"]


def test_orderflow_gate_allows_high_flow_when_price_responds(monkeypatch):
    monkeypatch.setenv("ORDERFLOW_SAMPLES", "2")
    monkeypatch.setenv("ORDERFLOW_SAMPLE_INTERVAL_SEC", "0")
    raven, _ = make_orderflow_raven(
        FakeOrderflowSource(
            bid_qty=300.0,
            ask_qty=100.0,
            buy_trades=8,
            sell_trades=2,
            trade_amount=50.0,
            mid_step=0.01,
        )
    )

    result = raven.assess_order_flow(
        "XRP/USDT", {"action": "buy"}, price=100.0
    )

    assert result["trade_allowed"] is True
    assert result["reason"] == "orderflow_confirmed"
    assert result["metrics"]["micro_move_bps"] > 0.25


def test_orderflow_monitor_continuously_exposes_live_book_metrics():
    raven, _ = make_orderflow_raven(FakeOrderflowSource())

    result = raven.monitor_order_flow("BTC/USDT")
    snapshot = raven.snapshot()

    assert result["status"] == "live"
    assert result["symbol"] == "BTC/USDT"
    assert result["sequence"] == 1
    assert result["pressure"] == "buy"
    assert result["metrics"]["best_bid"] == 99.99
    assert result["metrics"]["bid_depth_usdt"] > 5_000
    assert result["metrics"]["recent_notional_usdt"] >= 1_000
    assert snapshot["orderflow_monitor"] == result
    assert snapshot["orderflow_monitor_health"]["successful_samples"] == 1
    assert snapshot["orderflow_monitor_health"]["symbols_covered"] == 1


def test_orderflow_monitor_reports_fetch_failure_without_faking_data():
    class BrokenOrderflowSource:
        def fetch_order_book(self, symbol, limit=50):
            raise RuntimeError("book unavailable")

        def fetch_recent_trades(self, symbol, limit=100):
            raise AssertionError("must not continue after book failure")

    raven, _ = make_orderflow_raven(BrokenOrderflowSource())

    result = raven.monitor_order_flow("BTC/USDT")

    assert result["status"] == "error"
    assert result["reason"] == "orderflow_monitor_fetch_failed"
    assert result["errors"] == ["book unavailable"]
    assert raven.snapshot()["orderflow_monitor_health"]["consecutive_errors"] == 1


def test_orderflow_quality_capped_for_tiny_flow_against_leaning_book(monkeypatch):
    """INJ #43 shape: a few hundred dollars of buying against a book that
    leans 20% to the ask must not score near-perfect execution quality just
    because the flow/depth RATIO saturates."""
    monkeypatch.setenv("ORDERFLOW_SAMPLES", "2")
    monkeypatch.setenv("ORDERFLOW_SAMPLE_INTERVAL_SEC", "0")
    raven, _ = make_orderflow_raven(
        FakeOrderflowSource(bid_qty=130.0, ask_qty=200.0,
                            buy_trades=8, sell_trades=2, trade_amount=2.0)
    )

    result = raven.assess_order_flow(
        "INJ/USDT", {"action": "buy"}, price=100.0
    )

    metrics = result["metrics"]
    assert metrics["impact_notional_factor"] < 0.5
    assert metrics["book_alignment_quality"] < 0.35
    assert result["quality_score"] < 0.70


def test_orderflow_impact_penalizes_flow_that_does_not_move_price(monkeypatch):
    """Meaningful aligned notional with a frozen mid is absorption territory:
    the response factor must drop to its floor, not stay neutral."""
    monkeypatch.setenv("ORDERFLOW_SAMPLES", "2")
    monkeypatch.setenv("ORDERFLOW_SAMPLE_INTERVAL_SEC", "0")
    frozen, _ = make_orderflow_raven(
        FakeOrderflowSource(trade_amount=30.0, mid_step=0.0)
    )
    moving, _ = make_orderflow_raven(
        FakeOrderflowSource(trade_amount=30.0, mid_step=0.02)
    )

    frozen_result = frozen.assess_order_flow(
        "BTC/USDT", {"action": "buy"}, price=100.0
    )
    moving_result = moving.assess_order_flow(
        "BTC/USDT", {"action": "buy"}, price=100.0
    )

    assert frozen_result["metrics"]["impact_response_factor"] == 0.25
    assert moving_result["metrics"]["impact_response_factor"] > \
        frozen_result["metrics"]["impact_response_factor"]
    assert moving_result["quality_score"] > frozen_result["quality_score"]
