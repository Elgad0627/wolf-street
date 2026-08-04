from utils.loss_streak import (
    diagnose_recent_losses,
    consecutive_losses_by_pair,
    build_desk_loss_review,
)
from utils.strategy_version import current_strategy_version


def trade(id, symbol="BTC/USDT", playbook="trend_pullback", action="buy",
         regime="trend_up", close_reason="stop_loss", pnl=-5.0, mood=None):
    return {"id": id, "symbol": symbol, "playbook": playbook, "action": action,
           "regime": regime, "close_reason": close_reason, "pnl": pnl,
           "mood_at_entry": mood, "strategy_version": current_strategy_version()}


# ── diagnose_recent_losses ──
def test_no_streak_when_most_recent_trade_is_a_win():
    trades = [trade(1, pnl=-5.0), trade(2, pnl=10.0)]
    assert diagnose_recent_losses(trades) is None


def test_no_streak_below_min_threshold():
    trades = [trade(1, pnl=10.0), trade(2, pnl=-5.0)]
    assert diagnose_recent_losses(trades, min_streak=2) is None


def test_streak_detected_at_exact_threshold():
    trades = [trade(1, pnl=10.0), trade(2, pnl=-5.0), trade(3, pnl=-3.0)]
    result = diagnose_recent_losses(trades, min_streak=2)
    assert result is not None
    assert result["streak_len"] == 2
    assert result["total_pnl"] == -8.0
    assert [t["id"] for t in result["trades"]] == [2, 3]


def test_streak_extends_past_min_threshold():
    trades = [trade(1, pnl=10.0), trade(2, pnl=-1.0), trade(3, pnl=-2.0), trade(4, pnl=-3.0)]
    result = diagnose_recent_losses(trades, min_streak=2)
    assert result["streak_len"] == 3
    assert result["total_pnl"] == -6.0


def test_contra_trend_flagged_for_buy_against_downtrend():
    trades = [trade(1, action="buy", regime="trend_down", pnl=-5.0),
              trade(2, action="buy", regime="trend_down", pnl=-3.0)]
    result = diagnose_recent_losses(trades)
    assert result["contra_trend_count"] == 2
    assert all(t["contra_trend"] for t in result["trades"])


def test_contra_trend_flagged_for_sell_against_uptrend():
    trades = [trade(1, action="sell", regime="trend_up", pnl=-5.0),
              trade(2, action="sell", regime="trend_up", pnl=-3.0)]
    result = diagnose_recent_losses(trades)
    assert result["contra_trend_count"] == 2


def test_contra_trend_not_flagged_for_range_or_aligned_trades():
    trades = [trade(1, action="buy", regime="trend_up", pnl=-5.0),
              trade(2, action="sell", regime="range", pnl=-3.0)]
    result = diagnose_recent_losses(trades)
    assert result["contra_trend_count"] == 0


def test_common_regime_and_reason_only_set_when_unanimous():
    trades = [trade(1, regime="trend_up", close_reason="stop_loss", pnl=-5.0),
              trade(2, regime="range", close_reason="stop_loss", pnl=-3.0)]
    result = diagnose_recent_losses(trades)
    assert result["common_regime"] is None          # differs
    assert result["common_close_reason"] == "stop_loss"  # shared


def test_mood_at_entry_passed_through():
    trades = [trade(1, mood="Fear", pnl=-5.0), trade(2, mood="Fear", pnl=-3.0)]
    result = diagnose_recent_losses(trades)
    assert result["trades"][0]["mood_at_entry"] == "Fear"


def test_empty_history_returns_none():
    assert diagnose_recent_losses([]) is None


# ── Desk-level loss guard ──
def test_build_desk_loss_review_triggers_after_four_stop_losses():
    trades = [trade(i, pnl=-5.0, close_reason="stop_loss") for i in range(1, 5)]
    review = build_desk_loss_review(trades)
    assert review is not None
    assert review["active"] is True
    assert review["mode"] == "pause_new_entries"
    assert review["evidence_trade_ids"] == [1, 2, 3, 4]
    assert review["stop_like_count"] == 4
    assert review["review"]["common_action"] == "buy"


def test_build_desk_loss_review_ignores_three_losses():
    trades = [trade(i, pnl=-5.0, close_reason="stop_loss") for i in range(1, 4)]
    assert build_desk_loss_review(trades) is None


def test_build_desk_loss_review_requires_stop_like_reasons():
    trades = [trade(i, pnl=-5.0, close_reason="manual_close") for i in range(1, 5)]
    assert build_desk_loss_review(trades) is None


def test_build_desk_loss_review_resets_after_win():
    trades = [trade(1, pnl=-5.0), trade(2, pnl=-5.0), trade(3, pnl=-5.0),
              trade(4, pnl=-5.0), trade(5, pnl=10.0)]
    assert build_desk_loss_review(trades) is None


# ── consecutive_losses_by_pair ──
def test_consecutive_losses_counts_per_pair():
    trades = [trade(1, symbol="ATOM/USDT", playbook="p1", pnl=-1.0),
              trade(2, symbol="ATOM/USDT", playbook="p1", pnl=-2.0)]
    counts = consecutive_losses_by_pair(trades)
    assert counts[("ATOM/USDT", "p1")] == 2


def test_consecutive_losses_resets_on_win():
    trades = [trade(1, symbol="ATOM/USDT", playbook="p1", pnl=-1.0),
              trade(2, symbol="ATOM/USDT", playbook="p1", pnl=-2.0),
              trade(3, symbol="ATOM/USDT", playbook="p1", pnl=5.0)]
    counts = consecutive_losses_by_pair(trades)
    assert ("ATOM/USDT", "p1") not in counts


def test_consecutive_losses_tracked_independently_per_pair():
    trades = [trade(1, symbol="ATOM/USDT", playbook="p1", pnl=-1.0),
              trade(2, symbol="ETH/USDT", playbook="p2", pnl=-1.0),
              trade(3, symbol="ETH/USDT", playbook="p2", pnl=-1.0)]
    counts = consecutive_losses_by_pair(trades)
    assert counts[("ATOM/USDT", "p1")] == 1
    assert counts[("ETH/USDT", "p2")] == 2


def test_consecutive_losses_ignores_trades_missing_symbol_or_playbook():
    trades = [trade(1, playbook=None, pnl=-1.0)]
    assert consecutive_losses_by_pair(trades) == {}


# ── streak aging (audit 11.07: a 4-day-old streak kept scaring the council) ──
def _stamped(id, closed_at, pnl=-5.0):
    t = trade(id, pnl=pnl)
    t["closed_at"] = closed_at
    return t


def test_fresh_streak_is_not_stale():
    from datetime import datetime, timedelta
    recent = (datetime.now() - timedelta(hours=2)).strftime("%Y-%m-%d %H:%M:%S")
    result = diagnose_recent_losses([_stamped(1, recent), _stamped(2, recent)])
    assert result["stale"] is False
    assert result["age_hours"] is not None and result["age_hours"] < 3
    assert result["last_loss_at"] == recent


def test_old_streak_is_flagged_stale():
    from datetime import datetime, timedelta
    old = (datetime.now() - timedelta(days=4)).strftime("%Y-%m-%d %H:%M:%S")
    result = diagnose_recent_losses([_stamped(1, old), _stamped(2, old)])
    assert result["stale"] is True
    assert result["age_hours"] > 48


def test_undatable_streak_counts_as_stale_not_active():
    # No closed_at/opened_at at all -> better to under-weigh than to block forever
    result = diagnose_recent_losses([trade(1), trade(2)])
    assert result["stale"] is True
    assert result["age_hours"] is None


def test_age_falls_back_to_opened_at_when_closed_at_missing():
    from datetime import datetime, timedelta
    opened = (datetime.now() - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S")
    t1, t2 = trade(1), trade(2)
    t2["opened_at"] = opened
    result = diagnose_recent_losses([t1, t2])
    assert result["stale"] is False
    assert result["last_loss_at"] == opened
