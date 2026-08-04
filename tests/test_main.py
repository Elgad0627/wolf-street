from datetime import datetime, timezone

from agents.chief_trader import ChiefTradingAgent
from agents.risk_manager import RiskManagerAgent
from utils.store import Store
from utils.ai_pipeline import fallback_market_decision


def make_chief(store=None):
    return ChiefTradingAgent(RiskManagerAgent(), store=store)


def buy_decision(symbol="BTC/USDT"):
    return {
        "action": "buy", "symbol": symbol, "confidence": 0.8, "scores": {},
        "ai_validation": {"decision": "APPROVE_TRADE", "reason": "test"},
        "market_decision": fallback_market_decision("test", [symbol], "ONLY_LONG"),
    }


def playbook_decision(symbol="BTC/USDT"):
    return {"action": "buy", "symbol": symbol, "confidence": 0.8, "scores": {},
            "stop_price": 49000, "source": "playbook_engine",
            "playbook": "trend_pullback", "regime": {"regime": "trend_up"},
            "ai_validation": {"decision": "APPROVE_TRADE", "reason": "test"},
            "market_decision": fallback_market_decision("test", [symbol], "ONLY_LONG")}


def test_execution_applies_entry_costs():
    ct = make_chief()
    trade = ct.execute_trade(buy_decision(), 50000, 500, [])
    assert trade is not None
    assert trade['entry_price'] > 50000          # entry slippage against the buyer
    assert trade['entry_fee'] > 0
    assert ct.balance < 10000                    # fee left the balance immediately
    assert trade['margin'] > 0
    assert trade['liq_price'] < trade['sl']


def test_take_profit_close_is_net_of_costs():
    ct = make_chief()
    trade = ct.execute_trade(buy_decision(), 50000, 500, [])
    ct.update_position_pnl(trade, trade["entry_price"] + trade["risk_per_unit"])
    gross_target = (trade['tp'] - trade['entry_price']) * trade['size']

    closed = ct.close_position(trade, trade['tp'], "take_profit")
    assert 0 < closed['pnl'] < gross_target      # profitable but below gross
    assert closed["realized_r"] is not None
    assert closed["post_trade"]["mfe_r"] >= 1.0
    assert ct.wins == 1 and ct.losses == 0
    # balance delta over the whole trade equals the recorded net pnl
    assert abs(ct.balance - (10000 + closed['pnl'])) < 0.02


def test_liquidation_wipes_margin():
    ct = make_chief()
    trade = ct.execute_trade(buy_decision(), 50000, 500, [])
    margin = trade['margin']
    balance_before_close = ct.balance

    closed = ct.close_position(trade, trade['liq_price'], "liquidation")
    assert closed['close_reason'] == 'liquidation'
    assert abs(ct.balance - (balance_before_close - margin)) < 0.02
    assert ct.losses == 1


def test_daily_anchor_resets_on_new_utc_day():
    ct = make_chief()
    ct.balance = 8500.0
    ct.daily_anchor_date = "2020-01-01"
    ct.daily_start_balance = 10000.0
    ct.ensure_daily_anchor()
    assert ct.daily_anchor_date == datetime.now(timezone.utc).date().isoformat()
    assert ct.daily_start_balance == 8500.0


def test_partial_close_then_runner_exit():
    ct = make_chief()
    trade = ct.execute_trade(playbook_decision(), 50000, 500, [])
    assert trade is not None
    assert trade['sl'] == 49000 and trade['tp1'] is not None and trade['tp2'] is not None
    full_size = trade['size']
    full_margin = trade['margin']

    banked = ct.partial_close(trade, trade['tp1'], 0.5)
    assert banked > 0
    assert trade['tp1_done'] is True
    assert abs(trade['size'] - full_size / 2) < 1e-9
    assert abs(trade['margin'] - full_margin / 2) < 0.01
    assert ct.wins == 0                                  # not counted until final close

    closed = ct.close_position(trade, trade['tp2'], "take_profit")
    assert closed['pnl'] > banked                        # total includes both legs
    assert ct.wins == 1
    # balance delta over the whole trade equals recorded total pnl
    assert abs(ct.balance - (10000 + closed['pnl'])) < 0.02


def test_account_persists_through_store():
    store = Store(":memory:")
    ct = make_chief(store)
    trade = ct.execute_trade(buy_decision(), 50000, 500, [])
    ct.close_position(trade, trade['tp'], "take_profit")

    restored = make_chief(store)
    restored.restore_account()
    assert restored.balance == ct.balance
    assert restored.wins == 1
    assert restored.next_trade_id == 2
    assert store.load_trades("closed")[0]["id"] == trade["id"]
