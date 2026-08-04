"""
Replay a Strategy B entry decision on historical closed candles.

Rebuilds the exact dataframes the live scanner saw at a given moment
(250 closed bars per timeframe, forming candle dropped) and runs
utils.strategy_b.evaluate_symbol on them. Used to audit past live trades
against the current (or a candidate) rule set without touching the server.

Usage:
    python scripts/replay_b_decision.py SYMBOL EPOCH_TS SIGNAL_PRICE
    python scripts/replay_b_decision.py AVAX/USDT 1785432672 6.484
"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.data_manager import DataManager  # noqa: E402

# STRATEGY_B_PATH lets the replay run an alternative rule file (e.g. the
# server's deployed copy) against the same candles for A/B comparison.
_alt = os.getenv("STRATEGY_B_PATH")
if _alt:
    _spec = importlib.util.spec_from_file_location("strategy_b_alt", _alt)
    strategy_b = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(strategy_b)
else:
    from utils import strategy_b  # noqa: E402

TF_MINUTES = {"15m": 15, "1h": 60, "4h": 240}
BARS = 250


def closed_window(df15: pd.DataFrame, tf: str, at_ms: int, bars: int = BARS) -> pd.DataFrame:
    """Last `bars` candles of `tf` that had fully CLOSED at time `at_ms`,
    resampled from 15m exactly like the exchange would report them."""
    minutes = TF_MINUTES[tf]
    if tf == "15m":
        df = df15
    else:
        df = df15.resample(f"{minutes}min").agg({
            "open": "first", "high": "max", "low": "min",
            "close": "last", "volume": "sum",
        }).dropna()
    at = pd.Timestamp(at_ms, unit="ms")
    close_times = df.index + pd.Timedelta(minutes=minutes)
    return df[close_times <= at].tail(bars)


def fetch_15m_until(dm: DataManager, symbol: str, at_ms: int, days: int = 70) -> pd.DataFrame:
    """15m closed candles ending at `at_ms` (history fetch, then cut)."""
    df = dm.fetch_ohlcv_history(symbol, "15m", days)
    if df is None:
        raise SystemExit(f"no 15m history for {symbol}")
    close_times = df.index + pd.Timedelta(minutes=15)
    return df[close_times <= pd.Timestamp(at_ms, unit="ms")]


def replay(symbol: str, at_ms: int, price: float, days: int = 70) -> dict:
    # Live trading scans Bybit candles (see main.py LIVE_MARKET_DATA_EXCHANGE);
    # default to the same so replays match what the bot actually saw.
    dm = DataManager(exchange_id=os.getenv("REPLAY_EXCHANGE", "bybit"))
    df15_full = fetch_15m_until(dm, symbol, at_ms, days)
    btc15 = fetch_15m_until(dm, "BTC/USDT", at_ms, days)

    dfs = {tf: closed_window(df15_full, tf, at_ms) for tf in ("15m", "1h", "4h")}
    benchmark = strategy_b.benchmark_return_15m(closed_window(btc15, "15m", at_ms))

    decision, reject = strategy_b.evaluate_symbol(
        symbol=symbol,
        df_1h=dfs["1h"],
        df_4h=dfs["4h"],
        price=price,
        df_15m=dfs["15m"],
        benchmark_return_pct=benchmark,
    )
    return {
        "symbol": symbol,
        "at": str(pd.Timestamp(at_ms, unit="ms")),
        "price": price,
        "benchmark_return_pct": benchmark,
        "last_closed_15m": str(dfs["15m"].index[-1]),
        "decision": decision,
        "reject_reason": reject,
    }


if __name__ == "__main__":
    symbol, ts, price = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
    result = replay(symbol, int(ts * 1000) if ts < 1e12 else int(ts), price)
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
