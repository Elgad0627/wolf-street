from utils import costs


def test_entry_fill_slips_against_trader():
    assert costs.entry_fill_price(100.0, "buy") > 100.0
    assert costs.entry_fill_price(100.0, "sell") < 100.0


def test_exit_fill_never_better_than_level():
    # Long exits are sells: every fill lands below the level
    assert costs.exit_fill_price(100.0, "buy", "take_profit") < 100.0
    assert costs.exit_fill_price(100.0, "buy", "stop_loss") < 100.0
    # Short exits are buys: every fill lands above the level
    assert costs.exit_fill_price(100.0, "sell", "take_profit") > 100.0
    assert costs.exit_fill_price(100.0, "sell", "stop_loss") > 100.0
    # Stops slip more than take-profits
    tp_slip = 100.0 - costs.exit_fill_price(100.0, "buy", "take_profit")
    sl_slip = 100.0 - costs.exit_fill_price(100.0, "buy", "stop_loss")
    assert sl_slip > tp_slip


def test_taker_fee():
    assert costs.taker_fee(10000) == 10000 * 0.00055


def test_liquidation_price_scales_with_leverage():
    liq_3x  = costs.liquidation_price(100.0, 3.0, "buy")
    liq_10x = costs.liquidation_price(100.0, 10.0, "buy")
    assert liq_3x < 100.0 and liq_10x < 100.0
    # higher leverage → liquidation closer to entry
    assert liq_10x > liq_3x
    # short liquidation sits above entry
    assert costs.liquidation_price(100.0, 5.0, "sell") > 100.0
