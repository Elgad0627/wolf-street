"""Prefetch Bybit 15m history into .bt_cache for the portfolio backtest.

Serial on purpose: one process owns the rate limit and the cache files, so
the parallel simulation later only ever reads.

    python scripts/prefetch_bt_data.py --days 225
"""
import argparse
import os
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CACHE_DIR = Path(os.getenv("BT_CACHE_DIR", str(ROOT / ".bt_cache")))

UNIVERSE = [
    "LINK/USDT", "OP/USDT", "ATOM/USDT", "AVAX/USDT", "FIL/USDT",
    "UNI/USDT", "LTC/USDT", "XRP/USDT", "NEAR/USDT", "AAVE/USDT",
    "ADA/USDT", "APT/USDT", "XLM/USDT", "INJ/USDT", "ARB/USDT",
    "ONDO/USDT", "KAS/USDT", "SOL/USDT", "DOT/USDT", "APE/USDT",
    "SUI/USDT", "BNB/USDT", "ETC/USDT", "ALGO/USDT", "ICP/USDT",
    "BTC/USDT",
]


def cache_path(symbol: str, days: int) -> Path:
    return CACHE_DIR / f"{symbol.replace('/', '_')}_{days}d_15m.pkl"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=225)
    ap.add_argument("--exchange", default=os.getenv("BT_EXCHANGE", "bybit"))
    args = ap.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    from utils.data_manager import DataManager
    dm = DataManager(exchange_id=args.exchange)

    missing = 0
    for symbol in UNIVERSE:
        path = cache_path(symbol, args.days)
        if path.exists():
            with open(path, "rb") as fh:
                df = pickle.load(fh)
            print(f"cached  {symbol:12s} {len(df)} bars "
                  f"{df.index[0]} .. {df.index[-1]}", flush=True)
            continue
        t0 = time.time()
        df = dm.fetch_ohlcv_history(symbol, "15m", args.days)
        if df is None or df.empty:
            print(f"FAILED  {symbol}", flush=True)
            missing += 1
            continue
        with open(path, "wb") as fh:
            pickle.dump(df, fh)
        print(f"fetched {symbol:12s} {len(df)} bars in {time.time() - t0:.0f}s "
              f"{df.index[0]} .. {df.index[-1]}", flush=True)
    print(f"done, {missing} failed", flush=True)
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
