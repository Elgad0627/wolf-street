from utils.strategy_activation import build_active_strategy_from_proposal


def fake_proposal(kind="strategy_hypothesis"):
    return {
        "kind": kind,
        "strategy_text": "RSI(1h) < 30",
        "strategy": {"action": "buy", "conditions": [{"metric": "rsi", "timeframe": "1h",
                                                       "operator": "lt", "value": 30.0}],
                    "raw": "RSI(1h) < 30", "status": "draft"},
        "walk_forward": {
            "test": {"profit_factor": 1.8, "expectancy_r": 0.4, "trades": 12,
                    "win_rate": 60.0, "net_pnl": 120.0},
            "train": {"profit_factor": 1.3},
        },
        "summary": "RSI(1h) < 30: test PF 1.8 (12 out-of-sample trades)",
    }


def test_activates_with_walk_forward_test_as_backtest():
    strat = build_active_strategy_from_proposal(fake_proposal())
    assert strat["status"] == "active"
    assert strat["backtest"]["profit_factor"] == 1.8
    assert strat["backtest"]["expectancy_r"] == 0.4
    assert strat["action"] == "buy"
    assert strat["conditions"] == fake_proposal()["strategy"]["conditions"]


def test_activation_resets_match_bookkeeping():
    strat = build_active_strategy_from_proposal(fake_proposal())
    assert strat["matched_symbols"] == []
    assert strat["last_match"] is None
    assert strat["updated_at"] is not None


def test_activation_message_uses_proposal_summary():
    proposal = fake_proposal()
    strat = build_active_strategy_from_proposal(proposal)
    assert strat["message"] == proposal["summary"]
