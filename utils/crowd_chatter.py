"""Psyche's optional crowd chatter source, from the AssetFeed API.

Answers two questions about the desk's coins: is one getting far more mentions
than usual, and if so, what is the sentiment? The data is daily, so it is shown
as background only. It never feeds the mood score or a trade decision.

Set ASSETFEED_API_KEY to enable it. https://assetfeed.com/market-data/api?utm_source=github&utm_medium=pr&utm_campaign=integrations&utm_content=wolf-street
"""
import json
import os
import statistics
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone
from http.client import HTTPException
from urllib.error import HTTPError

from loguru import logger

BASE_URL = "https://api.assetfeed.com/api/v2/"
DAYS = 7
MAX_COINS = 3
MIN_EARLIER_DAYS = 4
MIN_MENTIONS = 20      # below this, a doubling is just noise
SPIKE_RATIO = 2.0
MAX_MENTIONS = 1e12    # anything above this is a broken value, not a count
META_KEY = "crowd_chatter"


def api_get(name: str, params: dict, key: str):
    """GET one endpoint and return the `data` part of the reply."""
    request = urllib.request.Request(
        BASE_URL + name + "?" + urllib.parse.urlencode(params),
        headers={"Authorization": f"Bearer {key}", "User-Agent": "wolf-street"},
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        body = json.loads(response.read())
    if not body.get("success"):
        raise ValueError(f"{name} returned an error")
    return body["data"]


def _within(value, top):
    """The value if it lies between 0 and top, else None. Also rules out NaN,
    infinity and integers too large for float arithmetic."""
    return value if value is not None and 0 <= value <= top else None


def summarize(series: list[dict]) -> dict | None:
    """Compare the latest day that has arrived with the median of the days
    before it. Null days are unknown, so they are left out."""
    points = sorted((p["date"], p["value"]) for p in series
                    if _within(p["value"], MAX_MENTIONS) is not None)
    if len(points) <= MIN_EARLIER_DAYS:
        return None
    day, latest = points[-1]
    usual = statistics.median(value for _, value in points[:-1])
    if usual < 0.5:  # counts are whole numbers, so this means none
        return None
    ratio = latest / usual
    return {"date": day, "mentions": latest, "usual": usual,
            "ratio": round(ratio, 2),
            "spike": ratio >= SPIKE_RATIO and latest >= MIN_MENTIONS}


def _mood_word(value) -> str:
    for upper, word in ((20, "very bearish"), (40, "bearish"),
                        (60, "neutral"), (80, "bullish")):
        if value <= upper:
            return word
    return "very bullish"


def _short_date(iso: str) -> str:
    day = date.fromisoformat(iso)
    return f"{day:%b} {day.day}"


def _line(coins: dict) -> str:
    spikes, quiet, unknown = [], [], []
    for symbol, coin in coins.items():
        if "ratio" not in coin:
            unknown.append(symbol)
        elif coin["spike"]:
            mood = ("too few posts to read the mood" if coin["sentiment"] is None
                    else f"mood {_mood_word(coin['sentiment'])}")
            spikes.append(f"{symbol} chatter {coin['ratio']:.1f}x usual on "
                          f"{_short_date(coin['date'])}, {mood}.")
        else:
            quiet.append(symbol)

    parts = spikes
    if quiet and not spikes:
        day = min(coins[symbol]["date"] for symbol in quiet)
        parts = [f"{', '.join(quiet)}: chatter not unusually high ({_short_date(day)})."]
    if unknown:
        parts.append(f"{', '.join(unknown)}: not enough chatter data.")
    return " ".join(parts)


def _unavailable(line: str) -> dict:
    return {"available": False, "line": line, "coins": {}}


class CrowdChatter:
    """Checks each coin once per UTC day and keeps the result in the store,
    so restarts do not repeat requests."""

    def __init__(self, store, symbols: list[str], get=api_get,
                 today=lambda: datetime.now(timezone.utc).date()):
        self.store = store
        self.coins = list(dict.fromkeys(s.split("/")[0].upper() for s in symbols))[:MAX_COINS]
        self.get = get
        self.today = today

    def refresh(self) -> dict:
        key = os.getenv("ASSETFEED_API_KEY", "").strip()
        if not key:
            return _unavailable("Crowd chatter unavailable (no ASSETFEED_API_KEY).")

        cache = self.store.get_meta(META_KEY, {})
        known = cache.get("known", [])
        today = self.today().isoformat()
        done = cache.get("coins", {}) if cache.get("day") == today else {}

        for symbol in self.coins:
            if symbol in done:
                continue
            try:
                done[symbol] = self._check(symbol, known, key)
            except HTTPError as e:
                if e.code in (404, 422):   # the API has nothing for this coin
                    done[symbol] = {}
                else:
                    logger.warning(f"[CrowdChatter] {symbol}: HTTP {e.code}")
            except (OSError, HTTPException, ValueError, KeyError, TypeError) as e:
                logger.warning(f"[CrowdChatter] {symbol}: {type(e).__name__}: {e}")

        self.store.set_meta(META_KEY, {"day": today, "known": known, "coins": done})
        coins = {symbol: done[symbol] for symbol in self.coins if symbol in done}
        if not coins:
            return _unavailable("Crowd chatter unavailable.")
        return {"available": True, "line": _line(coins), "coins": coins}

    def _check(self, symbol: str, known: list, key: str) -> dict:
        if symbol not in known:
            found = self.get("search_cryptos", {"query": symbol}, key)
            if not any(c["symbol"].upper() == symbol for c in found):
                return {}
            known.append(symbol)

        params = {"class": "crypto", "identifier": symbol, "kind": "mentions", "days": DAYS}
        result = summarize(self.get("get_chart_data", params, key)["series"])
        if result is None:
            return {}
        if result["spike"]:
            rows = self.get("get_chart_data", {**params, "kind": "index"}, key)["series"]
            result["sentiment"] = _within(next(
                (p["value"] for p in rows if p["date"] == result["date"]), None), 100)
        return result
