from utils.post_trade import (
    initialize_excursion,
    update_excursion,
    finalize_post_trade,
    summarize_post_trade,
)


def trade(action="buy"):
    return {
        "id": 1,
        "action": action,
        "entry_price": 100.0,
        "risk_per_unit": 2.0,
        "risk_amount": 20.0,
        "initial_size": 10.0,
        "size": 10.0,
        "sl": 98.0 if action == "buy" else 102.0,
        "tp": 104.0 if action == "buy" else 96.0,
        "pnl": 0.0,
    }


def test_update_excursion_tracks_long_mfe_mae_in_r():
    t = initialize_excursion(trade("buy"))
    update_excursion(t, 103.0)
    update_excursion(t, 99.0)

    assert t["max_favorable_price"] == 103.0
    assert t["max_adverse_price"] == 99.0
    assert t["mfe_r"] == 1.5
    assert t["mae_r"] == 0.5


def test_update_excursion_tracks_short_mfe_mae_in_r():
    t = initialize_excursion(trade("sell"))
    update_excursion(t, 97.0)
    update_excursion(t, 101.0)

    assert t["max_favorable_price"] == 97.0
    assert t["max_adverse_price"] == 101.0
    assert t["mfe_r"] == 1.5
    assert t["mae_r"] == 0.5


def test_finalize_post_trade_flags_giveback_after_good_move():
    t = initialize_excursion(trade("buy"))
    update_excursion(t, 103.0)  # +1.5R
    t.update({"exit_price": 98.0, "pnl": -20.0, "close_reason": "stop_loss"})

    finalize_post_trade(t)

    assert t["realized_r"] == -1.0
    assert t["post_trade"]["mfe_r"] == 1.5
    assert "moved_in_favor_then_stopped" in t["post_trade"]["diagnoses"]
    assert "gave_back_1r_plus" in t["post_trade"]["diagnoses"]


def test_summarize_post_trade_counts_diagnoses():
    a = finalize_post_trade({
        **trade("buy"), "exit_price": 98.0, "pnl": -20.0, "close_reason": "stop_loss",
        "mfe": 2.0, "mfe_r": 1.0, "mae": 2.0, "mae_r": 1.0,
    })
    b = finalize_post_trade({
        **trade("buy"), "exit_price": 100.1, "pnl": -1.0, "close_reason": "time_stop",
        "mfe": 0.1, "mfe_r": 0.05, "mae": 0.1, "mae_r": 0.05,
    })

    summary = summarize_post_trade([a, b])

    assert summary["trades"] == 2
    assert summary["diagnoses"]["moved_in_favor_then_stopped"] == 1
    assert summary["diagnoses"]["no_progress"] == 1
