import pandas as pd

from utils.liquidity_zones import liquidity_zones


def make_df(highs, lows):
    n = len(highs)
    return pd.DataFrame({
        "open": highs,
        "high": highs,
        "low": lows,
        "close": highs,
        "volume": [1.0] * n,
    })


def test_none_df_returns_honest_empty_result():
    result = liquidity_zones(None)
    assert result == {"swing_highs": [], "swing_lows": [], "equal_high_zone": None, "equal_low_zone": None}


def test_insufficient_bars_returns_honest_empty_result():
    df = make_df([100.0] * 5, [99.0] * 5)
    result = liquidity_zones(df)
    assert result["swing_highs"] == [] and result["equal_high_zone"] is None


def test_detects_single_swing_high_no_cluster():
    highs = [100.0] * 30
    highs[15] = 110.0
    lows = [99.0] * 30
    result = liquidity_zones(make_df(highs, lows))
    assert any(p["index"] == 15 and p["price"] == 110.0 for p in result["swing_highs"])
    assert result["equal_high_zone"] is None  # only one point -- no cluster to report


def test_equal_highs_cluster_detected_within_tolerance():
    highs = [100.0] * 40
    highs[10] = 110.0
    highs[25] = 110.1  # ~0.09% away -- inside the 0.15% tolerance
    lows = [99.0] * 40
    result = liquidity_zones(make_df(highs, lows))
    zone = result["equal_high_zone"]
    assert zone is not None
    assert zone["touches"] == 2
    assert 109.9 < zone["price"] < 110.2


def test_swing_highs_outside_tolerance_do_not_cluster():
    highs = [100.0] * 40
    highs[10] = 110.0
    highs[25] = 120.0  # far apart -- two real swings, not a liquidity pool
    lows = [99.0] * 40
    result = liquidity_zones(make_df(highs, lows))
    assert len(result["swing_highs"]) == 2
    assert result["equal_high_zone"] is None


def test_equal_lows_cluster_detected():
    lows = [99.0] * 40
    lows[10] = 90.0
    lows[25] = 90.05
    highs = [100.0] * 40
    result = liquidity_zones(make_df(highs, lows))
    zone = result["equal_low_zone"]
    assert zone is not None and zone["touches"] == 2


def test_flat_market_registers_no_swing_points():
    highs = [100.0] * 30
    lows = [99.0] * 30
    result = liquidity_zones(make_df(highs, lows))
    assert result["swing_highs"] == [] and result["swing_lows"] == []
