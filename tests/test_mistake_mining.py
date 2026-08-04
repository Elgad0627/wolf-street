from utils.mistake_mining import mine_loss_patterns


def loser(symbol, playbook, regime, reason, pnl=-10):
    return {"symbol": symbol, "playbook": playbook, "regime": regime,
           "close_reason": reason, "pnl": pnl}


def test_mine_loss_patterns_clusters_by_full_key():
    trades = [loser("ATOM/USDT", "trend_pullback", "trend_up", "stop_loss") for _ in range(6)]
    trades += [loser("ATOM/USDT", "trend_pullback", "trend_up", "stop_loss", pnl=100)]  # winner, ignored
    clusters = mine_loss_patterns(trades, min_cluster=5)
    assert len(clusters) == 1
    c = clusters[0]
    assert c["symbol"] == "ATOM/USDT" and c["playbook"] == "trend_pullback"
    assert c["regime"] == "trend_up" and c["close_reason"] == "stop_loss"
    assert c["trades"] == 6
    assert c["total_loss"] == 60.0
    assert c["share_of_total_loss_pct"] == 100.0


def test_mine_loss_patterns_below_threshold_excluded():
    trades = [loser("AVAX/USDT", "range_fade", "range", "stop_loss") for _ in range(3)]
    assert mine_loss_patterns(trades, min_cluster=5) == []


def test_mine_loss_patterns_sorted_by_total_loss_desc():
    trades = [loser("A/USDT", "p1", "trend_up", "stop_loss", pnl=-5) for _ in range(5)]
    trades += [loser("B/USDT", "p1", "trend_up", "stop_loss", pnl=-50) for _ in range(5)]
    clusters = mine_loss_patterns(trades, min_cluster=5)
    assert [c["symbol"] for c in clusters] == ["B/USDT", "A/USDT"]


def test_mine_loss_patterns_empty_input():
    assert mine_loss_patterns([]) == []
    assert mine_loss_patterns([{"symbol": "X", "playbook": "p", "pnl": 10}]) == []  # only winners
