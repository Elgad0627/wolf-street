from utils.stats import coin_playbook_stats, exclusion_candidates, playbook_stats
from utils.strategy_version import current_strategy_version


def trade(symbol, playbook, pnl):
    return {"symbol": symbol, "playbook": playbook, "pnl": pnl,
            "strategy_version": current_strategy_version()}


def test_coin_playbook_stats_keys_by_symbol_and_playbook():
    trades = [
        trade("AVAX/USDT", "range_fade", -10),
        trade("AVAX/USDT", "range_fade", -8),
        trade("BTC/USDT", "range_fade", 20),
    ]
    stats = coin_playbook_stats(trades)
    assert set(stats.keys()) == {("AVAX/USDT", "range_fade"), ("BTC/USDT", "range_fade")}
    assert stats[("AVAX/USDT", "range_fade")]["trades"] == 2
    assert stats[("AVAX/USDT", "range_fade")]["profit_factor"] == 0.0
    assert stats[("BTC/USDT", "range_fade")]["profit_factor"] == 999.0


def test_coin_playbook_stats_skips_incomplete_trades():
    trades = [{"symbol": "BTC/USDT", "pnl": 5}, {"playbook": "range_fade", "pnl": 5}, {}]
    assert coin_playbook_stats(trades) == {}


def test_playbook_stats_unaffected_by_new_function():
    trades = [trade("AVAX/USDT", "range_fade", -10), trade("BTC/USDT", "range_fade", 20)]
    stats = playbook_stats(trades)
    assert set(stats.keys()) == {"range_fade"}
    assert stats["range_fade"]["trades"] == 2


def test_exclusion_candidates_requires_min_trades_and_bad_pf():
    stats = {
        ("AVAX/USDT", "range_fade"): {"trades": 15, "profit_factor": 0.6, "net": -80,
                                      "wins": 3, "losses": 12, "gross_win": 20, "gross_loss": 100},
        ("BTC/USDT", "trend_pullback"): {"trades": 30, "profit_factor": 1.4, "net": 200,
                                         "wins": 20, "losses": 10, "gross_win": 400, "gross_loss": 200},
        ("ETH/USDT", "range_fade"): {"trades": 5, "profit_factor": 0.2, "net": -50,
                                     "wins": 1, "losses": 4, "gross_win": 10, "gross_loss": 60},
    }
    candidates = exclusion_candidates(stats, min_trades=15, pf_below=0.8)
    assert len(candidates) == 1
    assert candidates[0]["symbol"] == "AVAX/USDT"
    assert candidates[0]["playbook"] == "range_fade"


def test_exclusion_candidates_sorted_worst_first():
    stats = {
        ("A/USDT", "p1"): {"trades": 20, "profit_factor": 0.7, "net": -1,
                           "wins": 1, "losses": 1, "gross_win": 1, "gross_loss": 1},
        ("B/USDT", "p1"): {"trades": 20, "profit_factor": 0.3, "net": -1,
                           "wins": 1, "losses": 1, "gross_win": 1, "gross_loss": 1},
    }
    candidates = exclusion_candidates(stats)
    assert [c["symbol"] for c in candidates] == ["B/USDT", "A/USDT"]
