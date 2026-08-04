import pandas as pd
import numpy as np
from agents.chart_watcher import ChartWatcherAgent
from agents.indicator_analyst import IndicatorAnalystAgent
from agents.news_analyst import NewsAnalystAgent
from agents.risk_manager import RiskManagerAgent


def market_frame(values):
    close = pd.Series(values, dtype=float)
    return pd.DataFrame({
        'close': close,
        'high': close * 1.01,
        'low': close * 0.99,
        'volume': np.linspace(1000, 2000, len(close)),
    })

def test_chart_watcher():
    agent = ChartWatcherAgent()
    df = market_frame(np.linspace(100, 130, 80))
    result = agent.analyze(df)
    assert result['trend'] == 'bullish'
    assert result['score'] > 0

def test_indicator_analyst():
    agent = IndicatorAnalystAgent()
    df = market_frame(np.linspace(100, 110, 40))
    result = agent.analyze(df)
    assert 'rsi' in result
    assert 'signal' in result

def test_news_analyst():
    agent = NewsAnalystAgent()
    news = [{"title": "Good news", "sentiment": 0.8}]
    result = agent.analyze(news)
    assert result['impact'] == 'euphoria'
    assert result['score'] >= 0.5
    assert result['available'] is True

def test_news_analyst_unavailable_source():
    agent = NewsAnalystAgent()
    result = agent.analyze(None)
    assert result['available'] is False
    assert result['score'] == 0.0
    assert result['impact'] == 'unavailable'

def test_risk_manager_margin_model_auto_leverage():
    agent = RiskManagerAgent()
    proposal = {"action": "buy", "price": 50000, "balance": 10000}
    result = agent.analyze(proposal)
    assert result['status'] == 'approved'
    # 1% ATR default → vol cap picks 8x on its own
    assert result['leverage_mode'] == 'auto'
    assert result['leverage'] == 8.0
    # margin = notional / leverage
    assert abs(result['margin'] - result['position_value'] / result['leverage']) < 0.02
    assert result['liq_price'] < result['stop_loss']  # stop must hit before liquidation
    assert result['entry_fee'] > 0


def test_risk_manager_can_size_by_margin_without_changing_exits():
    proposal = {
        "action": "buy",
        "symbol": "BTC/USDT",
        "price": 100.0,
        "balance": 1000.0,
        "atr": 2.0,
        "stop_price": 98.0,
        "requested_leverage": 10.0,
        "risk_multiplier": 0.75,
    }

    risk_sized = RiskManagerAgent()
    risk_sized.RISK_PER_TRADE = 0.01
    risk_sized.MARGIN_PER_TRADE = 0.0
    risk_result = risk_sized.analyze(proposal)

    margin_sized = RiskManagerAgent()
    margin_sized.MARGIN_PER_TRADE = 0.10
    margin_sized.MAX_CLUSTER_RISK = 0.02
    margin_result = margin_sized.analyze(proposal)

    assert margin_result["status"] == "approved"
    assert margin_result["sizing_mode"] == "margin"
    assert margin_result["target_margin_pct"] == 10.0
    assert margin_result["margin"] == 100.0
    assert margin_result["position_value"] == 1000.0
    assert margin_result["risk_amount"] == 20.0
    assert margin_result["stop_loss"] == risk_result["stop_loss"]
    assert margin_result["tp1"] == risk_result["tp1"]
    assert margin_result["tp2"] == risk_result["tp2"]


def test_risk_manager_auto_leverage_drops_in_volatile_market():
    agent = RiskManagerAgent()
    calm = agent.analyze({"action": "buy", "price": 50000, "balance": 10000, "atr": 500})
    wild = agent.analyze({"action": "buy", "price": 50000, "balance": 10000, "atr": 2500})
    assert calm['status'] == wild['status'] == 'approved'
    assert wild['leverage'] < calm['leverage']

def test_risk_manager_requested_leverage_honored():
    agent = RiskManagerAgent()
    result = agent.analyze({"action": "buy", "price": 50000, "balance": 10000,
                            "requested_leverage": 5})
    assert result['leverage'] == 5.0
    assert result['leverage_mode'] == 'requested'

def test_risk_manager_denies_without_free_margin():
    agent = RiskManagerAgent()
    proposal = {
        "action": "buy", "price": 50000, "balance": 10000,
        "open_positions": [{"symbol": "ETH/USDT", "margin": 9800.0}],
    }
    result = agent.analyze(proposal)
    assert result['status'] == 'denied'

def test_risk_manager_denies_duplicate_symbol():
    agent = RiskManagerAgent()
    proposal = {
        "action": "buy", "symbol": "BTC/USDT", "price": 50000, "balance": 10000,
        "open_positions": [{"symbol": "BTC/USDT", "margin": 100.0}],
    }
    assert agent.analyze(proposal)['status'] == 'denied'

def test_risk_manager_daily_drawdown_breaker():
    agent = RiskManagerAgent()
    proposal = {
        "action": "buy", "price": 50000,
        "balance": 9600, "daily_start_balance": 10000,
    }
    assert agent.analyze(proposal)['status'] == 'denied'

def test_risk_manager_denies_liquidation_before_stop():
    agent = RiskManagerAgent()
    proposal = {
        "action": "buy", "price": 50000, "balance": 10000,
        "requested_leverage": 10,
        "stop_loss_pct": 12, "take_profit_pct": 24,
    }
    result = agent.analyze(proposal)
    assert result['status'] == 'denied'
    assert 'Liquidation' in result['reason']

def test_risk_manager_max_open_positions():
    agent = RiskManagerAgent()
    open_positions = [
        {"symbol": s, "action": a, "margin": 100.0, "risk_amount": 10.0, "value": 300.0}
        for s, a in [("ADA/USDT", "buy"), ("DOT/USDT", "sell"), ("UNI/USDT", "buy")]
    ]
    result = agent.analyze({"action": "sell", "symbol": "BTC/USDT", "price": 50000,
                            "balance": 10000, "open_positions": open_positions})
    assert result['status'] == 'denied'
    assert 'Max' in result['reason']

def test_risk_manager_direction_crowding():
    agent = RiskManagerAgent()
    open_positions = [
        {"symbol": "BTC/USDT", "action": "buy", "margin": 100.0, "risk_amount": 10.0, "value": 300.0},
        {"symbol": "ADA/USDT", "action": "buy", "margin": 100.0, "risk_amount": 10.0, "value": 300.0},
    ]
    result = agent.analyze({"action": "buy", "symbol": "SOL/USDT", "price": 150,
                            "balance": 10000, "open_positions": open_positions})
    assert result['status'] == 'denied'
    assert 'direction' in result['reason']

def test_risk_manager_cluster_risk_cap():
    agent = RiskManagerAgent()
    # two alt positions already risking 2% of a $10k account
    open_positions = [
        {"symbol": "ADA/USDT", "action": "buy", "margin": 100.0, "risk_amount": 100.0, "value": 300.0},
        {"symbol": "DOT/USDT", "action": "sell", "margin": 100.0, "risk_amount": 100.0, "value": 300.0},
    ]
    result = agent.analyze({"action": "buy", "symbol": "AVAX/USDT", "price": 35,
                            "balance": 10000, "open_positions": open_positions})
    assert result['status'] == 'denied'
    assert 'Cluster' in result['reason']
    # majors are a separate cluster → BTC trade still allowed
    result_btc = agent.analyze({"action": "buy", "symbol": "BTC/USDT", "price": 50000,
                                "balance": 10000, "open_positions": open_positions})
    assert result_btc['status'] == 'approved'


def test_risk_manager_ten_percent_experiment_mode_limits_cluster():
    agent = RiskManagerAgent()
    agent.RISK_PER_TRADE = 0.10
    agent.MAX_CLUSTER_RISK = 0.10
    agent.MAX_TOTAL_NOTIONAL = 10.0

    result = agent.analyze({
        "action": "buy",
        "symbol": "ADA/USDT",
        "price": 100.0,
        "balance": 100.0,
        "atr": 2.0,
        "stop_loss_pct": 2.0,
        "take_profit_pct": 3.0,
        "requested_leverage": 10,
    })
    assert result["status"] == "approved"
    assert result["risk_amount"] == 10.0
    assert result["position_value"] == 500.0
    assert result["margin"] == 50.0

    second = agent.analyze({
        "action": "sell",
        "symbol": "AVAX/USDT",
        "price": 100.0,
        "balance": 100.0,
        "atr": 2.0,
        "stop_loss_pct": 2.0,
        "take_profit_pct": 3.0,
        "requested_leverage": 10,
        "open_positions": [{
            "symbol": "ADA/USDT",
            "action": "buy",
            "margin": 50.0,
            "risk_amount": 10.0,
            "value": 500.0,
        }],
    })
    assert second["status"] == "denied"
    assert "Cluster" in second["reason"]


def test_risk_manager_structural_stop_r_targets():
    agent = RiskManagerAgent()
    result = agent.analyze({"action": "buy", "symbol": "BTC/USDT", "price": 50000,
                            "balance": 10000, "stop_price": 49000})
    assert result['status'] == 'approved'
    assert result['stop_loss'] == 49000
    assert abs(result['tp1'] - 51000) < 1e-6            # 1R
    assert abs(result['tp2'] - 51500) < 1e-6            # 1.5R (audit 07.07: 2.2R never filled live)
    assert result['rr_ratio'] == 1.5

def test_risk_manager_fixed_grid_preserves_strategy_b_exits():
    agent = RiskManagerAgent()
    result = agent.analyze({
        "action": "buy",
        "symbol": "BTC/USDT",
        "price": 100.0,
        "balance": 10000,
        "stop_price": 96.0,
        "exit_model": "fixed_grid",
        "tp_grid": [
            {"price": 101.0, "fraction": 0.40},
            {"price": 102.72, "fraction": 0.60},
        ],
    })
    assert result["status"] == "approved"
    assert result["exit_model"] == "fixed_grid"
    assert result["stop_loss"] == 96.0
    assert result["take_profit"] == 102.72
    assert result["tp1"] == 101.0
    assert result["tp2"] == 102.72
    assert result["tp3"] is None
    assert result["tp_grid"] == [
        {"price": 101.0, "fraction": 0.40},
        {"price": 102.72, "fraction": 0.60},
    ]
    assert result["rr_ratio"] == 0.68  # report only; Strategy B is not R-target gated

def test_risk_manager_fixed_grid_rejects_invalid_targets():
    agent = RiskManagerAgent()
    result = agent.analyze({
        "action": "buy",
        "symbol": "BTC/USDT",
        "price": 100.0,
        "balance": 10000,
        "stop_price": 96.0,
        "exit_model": "fixed_grid",
        "tp_grid": [
            {"price": 101.0, "fraction": 0.40},
            {"price": 99.0, "fraction": 0.35},
            {"price": 104.48, "fraction": 0.25},
        ],
    })
    assert result["status"] == "denied"
    assert "targets" in result["reason"]

def test_risk_manager_rejects_stop_on_wrong_side():
    agent = RiskManagerAgent()
    result = agent.analyze({"action": "buy", "symbol": "BTC/USDT", "price": 50000,
                            "balance": 10000, "stop_price": 51000})
    assert result['status'] == 'denied'
