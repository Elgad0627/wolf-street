import os
import json
import urllib.request
import xml.etree.ElementTree as ET

import ccxt
import pandas as pd
import numpy as np
from loguru import logger

SYMBOLS = [
    'BTC/USDT', 'ETH/USDT', 'SOL/USDT', 'BNB/USDT',
    'ADA/USDT', 'AVAX/USDT', 'DOT/USDT', 'POL/USDT',
    'LINK/USDT', 'UNI/USDT', 'ATOM/USDT', 'NEAR/USDT'
]

TIMEFRAMES = ['15m', '1h', '4h']

NEWS_FEEDS = [
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://cointelegraph.com/rss",
]


class DataManager:
    """Market data access with an honesty contract:
    - analysis data contains CLOSED candles only (the forming candle is dropped);
    - a failed fetch returns None — never silently fabricated data;
    - mock data exists only in explicit mock mode (WOLF_MOCK_DATA=1) and is
      reported through `mock_mode` so the UI can show a banner.
    """

    TF_MS = {'15m': 15 * 60_000, '1h': 3_600_000, '4h': 4 * 3_600_000}

    def __init__(self, exchange_id='binanceusdm'):
        self.exchange_id = exchange_id
        exchange_config = {'enableRateLimit': True}
        self._is_futures = 'usdm' in exchange_id or exchange_id == "bybit"
        if exchange_id == "bybit":
            exchange_config["options"] = {"defaultType": "swap"}
        self.exchange = getattr(ccxt, exchange_id)(exchange_config)
        self.mock_mode = os.getenv("WOLF_MOCK_DATA") == "1"
        self.last_news_source = None
        self._history_cache = {}   # (symbol, tf, days) → (fetched_monotonic, df)
        self.HISTORY_CACHE_TTL = 3600
        logger.info(f"DataManager initialized with {exchange_id}"
                    + (" [MOCK MODE]" if self.mock_mode else ""))

    def _mkt(self, symbol: str) -> str:
        """ccxt unified perpetual symbol: BTC/USDT → BTC/USDT:USDT on futures."""
        return f"{symbol}:USDT" if self._is_futures and ":" not in symbol else symbol

    def fetch_ohlcv(self, symbol='BTC/USDT', timeframe='1h', limit=100):
        """Return `limit` CLOSED candles, or None if the fetch fails."""
        if self.mock_mode:
            return self._mock_ohlcv(symbol, timeframe, limit)
        try:
            # +1 so we can drop the last, still-forming candle
            ohlcv = self.exchange.fetch_ohlcv(self._mkt(symbol), timeframe, limit=limit + 1)
            if not ohlcv or len(ohlcv) < 2:
                logger.warning(f"No candles returned for {symbol} {timeframe}")
                return None
            df = pd.DataFrame(ohlcv[:-1], columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            return df.set_index('timestamp')
        except Exception as e:
            logger.warning(f"Failed to fetch {symbol} {timeframe}: {e}. Symbol marked STALE.")
            return None

    def fetch_ohlcv_history(self, symbol: str, timeframe: str = '15m',
                            days: int = 90):
        """Paginated history of CLOSED candles for backtesting, or None.
        Cached for an hour — repeated strategy tests don't rehit the API."""
        if self.mock_mode:
            bars = int(days * 86_400_000 / self.TF_MS[timeframe])
            return self._mock_ohlcv(symbol, timeframe, bars)

        import time as _time
        key = (symbol, timeframe, days)
        cached = self._history_cache.get(key)
        if cached and (_time.monotonic() - cached[0]) < self.HISTORY_CACHE_TTL:
            return cached[1]

        tf_ms = self.TF_MS[timeframe]
        since = self.exchange.milliseconds() - days * 86_400_000
        rows = []
        try:
            while True:
                batch = self.exchange.fetch_ohlcv(self._mkt(symbol), timeframe,
                                                  since=since, limit=1000)
                if not batch:
                    break
                rows.extend(batch)
                since = batch[-1][0] + tf_ms
                if len(batch) < 1000:
                    break
        except Exception as e:
            logger.warning(f"History fetch failed for {symbol} {timeframe}: {e}")
            return None
        if len(rows) < 2:
            return None

        df = pd.DataFrame(rows[:-1],  # drop the still-forming candle
                          columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df = df.drop_duplicates(subset='timestamp').set_index('timestamp').sort_index()
        self._history_cache[key] = (_time.monotonic(), df)
        return df

    def fetch_all_symbols(self, timeframe='1h', limit=100):
        return {symbol: self.fetch_ohlcv(symbol, timeframe, limit) for symbol in SYMBOLS}

    def fetch_multi_timeframe(self, symbol, limit=100):
        return {tf: self.fetch_ohlcv(symbol, tf, limit) for tf in TIMEFRAMES}

    def fetch_ticker(self, symbol):
        """Current price snapshot, or None if unavailable."""
        if self.mock_mode:
            return self._mock_ticker(symbol)
        try:
            ticker = self.exchange.fetch_ticker(self._mkt(symbol))
            last = ticker.get('last')
            if not last or last <= 0:
                return None
            return {
                'last': last,
                'change': ticker.get('percentage', 0),
                'volume': ticker.get('quoteVolume', 0),
                'high': ticker.get('high', 0),
                'low': ticker.get('low', 0),
            }
        except Exception as e:
            logger.warning(f"Failed to fetch ticker {symbol}: {e}")
            return None

    def fetch_all_tickers(self):
        return {symbol: self.fetch_ticker(symbol) for symbol in SYMBOLS}

    # ── News ──
    def fetch_news(self):
        """Fetch real headlines from public RSS feeds.
        Returns a list of {'title', 'sentiment'} or None when no source is
        reachable — the news agent must then report itself unavailable."""
        if self.mock_mode:
            self.last_news_source = "mock"
            return self._mock_news()

        headlines = []
        for feed_url in NEWS_FEEDS:
            titles = self._fetch_rss_titles(feed_url)
            headlines.extend(titles[:6])
        if not headlines:
            self.last_news_source = None
            logger.warning("All news feeds unreachable — news agent going dark")
            return None

        self.last_news_source = "rss"
        return [{'title': title, 'sentiment': self._score_headline(title.lower())}
                for title in headlines[:12]]

    def _fetch_rss_titles(self, url: str) -> list[str]:
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=6) as response:
                root = ET.fromstring(response.read())
            titles = [node.text.strip() for node in root.iter('title')
                      if node.text and node.text.strip()]
            # first <title> is the channel name, not a headline
            return titles[1:] if len(titles) > 1 else []
        except Exception as e:
            logger.warning(f"RSS feed failed ({url}): {e}")
            return []

    def _score_headline(self, title):
        """Simple keyword NLP scoring."""
        bullish_words = ['surge', 'rally', 'bull', 'breakout', 'ath', 'adoption',
                         'buy', 'etf', 'approved', 'launch', 'upgrade', 'growth',
                         'record', 'inflow', 'soar', 'gain', 'high']
        bearish_words = ['crash', 'drop', 'bear', 'hack', 'ban', 'regulation',
                         'sell', 'collapse', 'fraud', 'fear', 'warning', 'risk',
                         'dump', 'outflow', 'plunge', 'loss', 'lawsuit', 'exploit']
        score = 0
        for w in bullish_words:
            if w in title:
                score += 0.2
        for w in bearish_words:
            if w in title:
                score -= 0.2
        return max(-1.0, min(1.0, score))

    # ── Mock data: ONLY used in explicit WOLF_MOCK_DATA=1 mode ──
    def _mock_ohlcv(self, symbol, timeframe, limit):
        base_prices = {
            'BTC/USDT': 62000, 'ETH/USDT': 3200, 'SOL/USDT': 145,
            'BNB/USDT': 580, 'ADA/USDT': 0.45, 'AVAX/USDT': 35,
            'DOT/USDT': 7.2, 'POL/USDT': 0.68, 'LINK/USDT': 14.5,
            'UNI/USDT': 8.5, 'ATOM/USDT': 9.2, 'NEAR/USDT': 6.1,
        }
        base = base_prices.get(symbol, 100)
        rng = np.random.default_rng(abs(hash(symbol + timeframe)) % 2**31)
        closes = base * (1 + rng.standard_normal(limit).cumsum() * 0.002)
        opens = np.roll(closes, 1)
        opens[0] = closes[0]
        highs = np.maximum(opens, closes) * (1 + np.abs(rng.standard_normal(limit)) * 0.002)
        lows = np.minimum(opens, closes) * (1 - np.abs(rng.standard_normal(limit)) * 0.002)
        volumes = rng.uniform(500, 5000, limit)

        freq_map = {'15m': '15min', '1h': 'h', '4h': '4h'}
        idx = pd.date_range(end=pd.Timestamp.now(), periods=limit,
                            freq=freq_map.get(timeframe, 'h'))
        return pd.DataFrame({
            'open': opens, 'high': highs, 'low': lows,
            'close': closes, 'volume': volumes
        }, index=idx)

    def _mock_ticker(self, symbol):
        df = self._mock_ohlcv(symbol, '15m', 30)
        last = float(df['close'].iloc[-1])
        return {'last': last, 'change': 0.0, 'volume': 1_000_000,
                'high': last * 1.01, 'low': last * 0.99}

    def _mock_news(self):
        import random
        headlines = [
            ("Bitcoin ETF sees record inflows of $500M", 0.8),
            ("SEC issues warning about crypto leverage products", -0.4),
            ("Ethereum network upgrade boosts transaction speed", 0.6),
            ("Major exchange reports $200M hack, funds frozen", -0.9),
            ("Institutional adoption grows as banks explore DeFi", 0.5),
            ("Regulatory clarity in EU brings market confidence", 0.3),
            ("Whale alert: 10,000 BTC moved to exchange wallets", -0.3),
            ("Layer-2 solutions drive Ethereum to new heights", 0.7),
        ]
        selected = random.sample(headlines, 4)
        return [{'title': h[0], 'sentiment': h[1]} for h in selected]
