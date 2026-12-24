"""Psyche's optional crowd chatter source. Every API reply here is mocked."""
import json
from datetime import date, timedelta
from urllib.error import HTTPError

import pytest

from utils.crowd_chatter import CrowdChatter, summarize
from utils.store import Store

TODAY = date(2026, 3, 16)  # a Monday
QUIET = [100, 110, 90, 105, 95, 100]


def series(values, end=TODAY - timedelta(days=2)):
    start = end - timedelta(days=len(values) - 1)
    return [{"date": (start + timedelta(days=i)).isoformat(), "value": v}
            for i, v in enumerate(values)]


class FakeAPI:
    def __init__(self, mentions=None, index=None, fail=None):
        self.mentions = mentions or series(QUIET + [101])
        self.index = index or series([50] * 7)
        self.fail = fail or {}
        self.calls = []

    def __call__(self, name, params, key):
        self.calls.append((name, params))
        kind = params.get("kind", name)
        if kind in self.fail:
            raise self.fail[kind]
        if name == "search_cryptos":
            query = params["query"]
            return [{"id": 9, "symbol": query + "X", "name": "Lookalike"},
                    {"id": 1, "symbol": query, "name": query}]
        rows = self.mentions if params["kind"] == "mentions" else self.index
        return {"kind": params["kind"], "series": rows}


@pytest.fixture
def store(tmp_path):
    return Store(path=tmp_path / "chatter.db")


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("ASSETFEED_API_KEY", "test-key")


def chatter(store, api, symbols=("BTC/USDT",), today=TODAY):
    return CrowdChatter(store, list(symbols), get=api, today=lambda: today)


def http_error(code):
    return HTTPError("https://api.assetfeed.com", code, "error", {}, None)


def test_no_key_says_unavailable_and_makes_no_requests(store, monkeypatch):
    monkeypatch.delenv("ASSETFEED_API_KEY")
    api = FakeAPI()
    report = chatter(store, api).refresh()
    assert report["available"] is False
    assert report["line"] == "Crowd chatter unavailable (no ASSETFEED_API_KEY)."
    assert api.calls == []


def test_ordinary_day_asks_for_seven_days_of_mentions_only(store):
    api = FakeAPI()
    report = chatter(store, api).refresh()
    assert report["available"] is True
    assert report["line"] == "BTC: chatter not unusually high (Mar 14)."
    assert api.calls == [
        ("search_cryptos", {"query": "BTC"}),
        ("get_chart_data", {"class": "crypto", "identifier": "BTC",
                            "kind": "mentions", "days": 7}),
    ]


def test_spike_reads_sentiment_of_that_day(store):
    api = FakeAPI(mentions=series(QUIET + [250]), index=series([50] * 6 + [72]))
    report = chatter(store, api).refresh()
    assert report["line"] == "BTC chatter 2.5x usual on Mar 14, mood bullish."
    assert report["coins"]["BTC"]["sentiment"] == 72
    assert api.calls[-1][1]["kind"] == "index"
    assert api.calls[-1][1]["days"] == 7


def test_null_sentiment_on_the_spike_day_is_not_a_zero(store):
    api = FakeAPI(mentions=series(QUIET + [250]), index=series([50] * 6 + [None]))
    report = chatter(store, api).refresh()
    assert report["coins"]["BTC"]["sentiment"] is None
    assert report["line"] == (
        "BTC chatter 2.5x usual on Mar 14, too few posts to read the mood.")


def test_null_sentiment_earlier_in_the_week_changes_nothing(store):
    api = FakeAPI(mentions=series(QUIET + [250]),
                  index=series([50, 50, None, 50, 50, 50, 15]))
    report = chatter(store, api).refresh()
    assert report["line"] == (
        "BTC chatter 2.5x usual on Mar 14, mood very bearish.")


def test_null_mention_days_are_skipped_not_counted_as_zero():
    result = summarize(series([100, None, 100, 100, None, 100, 150]))
    assert result["usual"] == 100
    assert result["ratio"] == 1.5


def test_too_few_days_gives_no_comparison():
    assert summarize(series([100, 100, 100, 900])) is None
    assert summarize([]) is None


def test_tiny_coin_doubling_is_not_a_spike():
    assert summarize(series([2, 2, 2, 2, 2, 2, 8]))["spike"] is False


@pytest.mark.parametrize("offset", range(7))
def test_weekend_dip_never_makes_a_spike_on_any_weekday(store, offset):
    # Weekends at a third of a weekday, window ending on each day of the week.
    end = TODAY + timedelta(days=offset)
    values = [300 if (end - timedelta(days=6 - i)).weekday() >= 5 else 900
              for i in range(7)]
    result = summarize(series(values, end=end))
    assert result["spike"] is False
    assert result["ratio"] <= 1.0


def test_same_day_is_not_fetched_twice_even_after_restart(store):
    api = FakeAPI()
    first = chatter(store, api).refresh()
    spent = len(api.calls)
    again = chatter(store, api).refresh()
    assert len(api.calls) == spent
    assert again["line"] == first["line"]


def test_next_day_skips_the_lookup_and_fetches_again(store):
    api = FakeAPI()
    chatter(store, api).refresh()
    chatter(store, api, today=TODAY + timedelta(days=1)).refresh()
    assert [name for name, _ in api.calls] == [
        "search_cryptos", "get_chart_data", "get_chart_data"]


def test_at_most_three_coins_are_checked(store):
    api = FakeAPI()
    report = chatter(store, api, symbols=[
        "BTC/USDT", "ETH/USDT", "SOL/USDT", "ADA/USDT"]).refresh()
    assert list(report["coins"]) == ["BTC", "ETH", "SOL"]
    assert report["line"] == "BTC, ETH, SOL: chatter not unusually high (Mar 14)."


@pytest.mark.parametrize("error", [
    OSError("offline"), http_error(401), http_error(429), ValueError("bad json")])
def test_failure_says_unavailable_and_is_retried(store, error):
    api = FakeAPI(fail={"mentions": error})
    source = chatter(store, api)
    report = source.refresh()
    assert report["available"] is False
    assert report["line"] == "Crowd chatter unavailable."
    api.fail = {}
    assert source.refresh()["available"] is True


def test_failed_sentiment_request_is_retried(store):
    api = FakeAPI(mentions=series(QUIET + [250]), index=series([50] * 6 + [65]),
                  fail={"index": OSError("offline")})
    source = chatter(store, api)
    assert source.refresh()["available"] is False
    api.fail = {}
    assert source.refresh()["line"].endswith("mood bullish.")


def test_coin_without_mention_data_is_not_asked_again_that_day(store):
    api = FakeAPI(fail={"mentions": http_error(422)})
    source = chatter(store, api)
    assert source.refresh()["line"] == "BTC: not enough chatter data."
    spent = len(api.calls)
    source.refresh()
    assert len(api.calls) == spent


def test_unknown_ticker_is_reported_not_guessed(store):
    def api(name, params, key):
        assert name == "search_cryptos"
        return [{"symbol": "OTHER", "name": "Other"}]

    report = chatter(store, api).refresh()
    assert report["line"] == "BTC: not enough chatter data."


@pytest.mark.parametrize("bad", [
    10 ** 400, float("inf"), float("-inf"), float("nan"), 1e308, -5], ids=["huge-int", "inf", "-inf", "nan", "1e308", "negative"])
@pytest.mark.parametrize("values", [
    lambda bad: QUIET + [bad], lambda bad: [bad] * 3 + QUIET[3:] + [101]], ids=["latest", "earlier"])
def test_impossible_mention_counts_are_skipped(store, bad, values):
    report = chatter(store, FakeAPI(mentions=series(values(bad)))).refresh()
    assert report["line"].startswith("BTC: ")
    json.dumps(report, allow_nan=False)  # /api/state has to serialise it


def test_tiny_fraction_cannot_make_an_endless_ratio():
    assert summarize(series([1e-320] * 6 + [100])) is None


@pytest.mark.parametrize("bad", [
    10 ** 400, float("inf"), float("-inf"), float("nan"), -5, 101], ids=["huge-int", "inf", "-inf", "nan", "negative", "over-100"])
def test_impossible_sentiment_is_treated_as_unknown(store, bad):
    api = FakeAPI(mentions=series(QUIET + [250]), index=series([50] * 6 + [bad]))
    report = chatter(store, api).refresh()
    assert report["coins"]["BTC"]["sentiment"] is None
    json.dumps(report, allow_nan=False)


def test_mood_score_is_untouched_by_chatter():
    from utils.mood import build_fear_greed

    state = {"news_report": {"sentiment": 0.2}, "signals": []}
    before = build_fear_greed(state)
    state["crowd_chatter"] = {"coins": {"BTC": {"spike": True, "sentiment": 95}}}
    assert build_fear_greed(state) == before


def test_request_uses_bearer_key_and_unwraps_data(monkeypatch):
    import io
    from utils import crowd_chatter

    seen = {}

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        seen["auth"] = request.get_header("Authorization")
        return io.BytesIO(b'{"success": true, "data": {"series": []}}')

    monkeypatch.setattr(crowd_chatter.urllib.request, "urlopen", fake_urlopen)
    data = crowd_chatter.api_get("get_chart_data", {"days": 7}, "test-key")
    assert data == {"series": []}
    assert seen["url"] == "https://api.assetfeed.com/api/v2/get_chart_data?days=7"
    assert seen["auth"] == "Bearer test-key"
