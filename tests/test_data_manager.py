import time

from utils.data_manager import DataManager


class FakeExchange:
    """Stub for ccxt: returns limit candles where the last one is 'forming'."""
    def __init__(self, fail=False):
        self.fail = fail

    def fetch_ohlcv(self, symbol, timeframe, limit):
        if self.fail:
            raise RuntimeError("network down")
        now_ms = int(time.time() * 1000)
        return [[now_ms + i, 100.0, 101.0, 99.0, 100.5, 1000.0] for i in range(limit)]

    def fetch_ticker(self, symbol):
        if self.fail:
            raise RuntimeError("network down")
        return {"last": 123.45, "percentage": 1.0, "quoteVolume": 5e6,
                "high": 125.0, "low": 120.0}


def make_dm(fail=False) -> DataManager:
    dm = DataManager()
    dm.mock_mode = False
    dm.exchange = FakeExchange(fail=fail)
    return dm


def test_ohlcv_drops_forming_candle():
    dm = make_dm()
    df = dm.fetch_ohlcv("BTC/USDT", "1h", limit=100)
    # asked for 100 closed candles → exchange returns 101, last one dropped
    assert len(df) == 100


def test_ohlcv_returns_none_on_failure_not_mock():
    dm = make_dm(fail=True)
    assert dm.fetch_ohlcv("BTC/USDT", "1h", limit=100) is None


def test_ticker_returns_none_on_failure():
    dm = make_dm(fail=True)
    assert dm.fetch_ticker("BTC/USDT") is None


def test_mock_mode_is_explicit():
    dm = make_dm(fail=True)
    dm.mock_mode = True
    df = dm.fetch_ohlcv("BTC/USDT", "1h", limit=50)
    assert df is not None and len(df) == 50
