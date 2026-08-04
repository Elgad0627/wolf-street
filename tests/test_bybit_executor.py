import ccxt

from utils.bybit_executor import BybitExecutor


def make_executor(**kwargs):
    """Construct with fake credentials -- ccxt.bybit(...) never hits the
    network at construction time (only load_markets/fetch_*/create_* do),
    so this is safe with no key at all too."""
    defaults = {"api_key": "k", "api_secret": "s", "testnet": True}
    defaults.update(kwargs)
    return BybitExecutor(**defaults)


# ── enabled / disabled ──
def test_disabled_without_keys():
    ex = BybitExecutor(api_key=None, api_secret=None, testnet=True)
    assert ex.enabled is False


def test_enabled_with_keys():
    ex = make_executor()
    assert ex.enabled is True


def test_defaults_to_testnet_when_unset(monkeypatch):
    monkeypatch.delenv("BYBIT_TESTNET", raising=False)
    ex = BybitExecutor(api_key="k", api_secret="s")
    assert ex.testnet is True


# ── symbol mapping ──
def test_to_ccxt_symbol_appends_settle_currency():
    assert BybitExecutor.to_ccxt_symbol("BTC/USDT") == "BTC/USDT:USDT"


def test_to_ccxt_symbol_is_idempotent():
    assert BybitExecutor.to_ccxt_symbol("BTC/USDT:USDT") == "BTC/USDT:USDT"


# ── market limits (filters to linear+swap, reads amount/cost/leverage limits) ──
def test_get_market_limits_reads_amount_cost_leverage():
    ex = make_executor()
    ex._ex.load_markets = lambda: {
        "BTC/USDT:USDT": {
            "linear": True, "swap": True,
            "limits": {"amount": {"min": 0.001}, "cost": {"min": 5.0}, "leverage": {"max": 100}},
        },
        "BTC/USDT": {"linear": False, "swap": False, "limits": {}},  # spot -- must be filtered out
    }
    limits = ex.get_market_limits("BTC/USDT")
    assert limits == {"min_qty": 0.001, "min_notional": 5.0, "max_leverage": 100}
    # spot market was filtered out of the cached linear+swap map
    assert "BTC/USDT" not in ex._markets


def test_get_market_limits_defaults_max_leverage_when_missing():
    ex = make_executor()
    ex._ex.load_markets = lambda: {
        "ETH/USDT:USDT": {"linear": True, "swap": True, "limits": {}},
    }
    limits = ex.get_market_limits("ETH/USDT")
    assert limits["max_leverage"] == 100


# ── leverage idempotency ──
def test_set_leverage_treats_not_modified_as_success():
    ex = make_executor()
    ex._ex.set_leverage = lambda *a, **k: (_ for _ in ()).throw(
        ccxt.ExchangeError("110043 leverage not modified"))
    assert ex.set_leverage("BTC/USDT", 5) is True


def test_set_leverage_reraises_real_errors():
    ex = make_executor()
    ex._ex.set_leverage = lambda *a, **k: (_ for _ in ()).throw(
        ccxt.ExchangeError("insufficient available balance"))
    try:
        ex.set_leverage("BTC/USDT", 5)
        assert False, "expected ExchangeError to propagate"
    except ccxt.ExchangeError:
        pass


# ── fetch_equity: unified total, raw-info fallback, failure -> None ──
def test_fetch_equity_reads_unified_total():
    ex = make_executor()
    ex._ex.fetch_balance = lambda params=None: {"USDT": {"total": 123.45}}
    assert ex.fetch_equity() == 123.45


def test_fetch_equity_falls_back_to_raw_info_total_equity():
    ex = make_executor()
    ex._ex.fetch_balance = lambda params=None: {
        "USDT": {},
        "info": {"result": {"list": [{"accountType": "UNIFIED", "totalEquity": "99.5"}]}},
    }
    assert ex.fetch_equity() == 99.5


def test_fetch_equity_returns_none_when_nothing_found():
    ex = make_executor()
    ex._ex.fetch_balance = lambda params=None: {"USDT": {}, "info": {}}
    assert ex.fetch_equity() is None


def test_fetch_equity_returns_none_on_persistent_failure(monkeypatch):
    ex = make_executor()
    monkeypatch.setattr("utils.bybit_executor.time.sleep", lambda s: None)

    def always_fail(params=None):
        raise ccxt.NetworkError("down")
    ex._ex.fetch_balance = always_fail
    assert ex.fetch_equity() is None


# ── _call retry/backoff classification ──
def test_call_does_not_retry_insufficient_funds():
    ex = make_executor()
    calls = []

    def fn():
        calls.append(1)
        raise ccxt.InsufficientFunds("no money")
    try:
        ex._call(fn)
        assert False, "expected InsufficientFunds to propagate"
    except ccxt.InsufficientFunds:
        pass
    assert len(calls) == 1  # no retry


def test_call_does_not_retry_invalid_order():
    ex = make_executor()
    calls = []

    def fn():
        calls.append(1)
        raise ccxt.InvalidOrder("bad qty")
    try:
        ex._call(fn)
        assert False, "expected InvalidOrder to propagate"
    except ccxt.InvalidOrder:
        pass
    assert len(calls) == 1


def test_call_retries_network_error_then_succeeds(monkeypatch):
    ex = make_executor()
    monkeypatch.setattr("utils.bybit_executor.time.sleep", lambda s: None)
    calls = []

    def fn():
        calls.append(1)
        if len(calls) < 2:
            raise ccxt.NetworkError("blip")
        return "ok"
    assert ex._call(fn) == "ok"
    assert len(calls) == 2


def test_call_gives_up_after_max_retries(monkeypatch):
    ex = make_executor()
    monkeypatch.setattr("utils.bybit_executor.time.sleep", lambda s: None)
    calls = []

    def fn():
        calls.append(1)
        raise ccxt.RateLimitExceeded("slow down")
    try:
        ex._call(fn)
        assert False, "expected RateLimitExceeded to propagate after exhausting retries"
    except ccxt.RateLimitExceeded:
        pass
    assert len(calls) == ex.MAX_RETRIES


def test_call_reraises_generic_exchange_error_immediately():
    ex = make_executor()
    calls = []

    def fn():
        calls.append(1)
        raise ccxt.ExchangeError("permission denied")
    try:
        ex._call(fn)
        assert False, "expected ExchangeError to propagate"
    except ccxt.ExchangeError:
        pass
    assert len(calls) == 1


# ── mutating=True: order-placing calls must never retry on an ambiguous
# network failure -- a timeout doesn't tell us whether Bybit already
# executed the order before the response was lost, and retrying would risk
# placing the same real order twice. ──
def test_call_mutating_does_not_retry_network_error():
    ex = make_executor()
    calls = []

    def fn():
        calls.append(1)
        raise ccxt.NetworkError("connection reset")
    try:
        ex._call(fn, mutating=True)
        assert False, "expected NetworkError to propagate without retry"
    except ccxt.NetworkError:
        pass
    assert len(calls) == 1  # no retry -- must not risk a duplicate real order


def test_call_mutating_does_not_retry_exchange_not_available():
    ex = make_executor()
    calls = []

    def fn():
        calls.append(1)
        raise ccxt.ExchangeNotAvailable("maintenance")
    try:
        ex._call(fn, mutating=True)
        assert False, "expected ExchangeNotAvailable to propagate without retry"
    except ccxt.ExchangeNotAvailable:
        pass
    assert len(calls) == 1


def test_call_mutating_still_retries_rate_limit(monkeypatch):
    """RateLimitExceeded is unambiguous -- the request was rejected before
    Bybit acted on it, so retrying it even for a mutating call is safe."""
    ex = make_executor()
    monkeypatch.setattr("utils.bybit_executor.time.sleep", lambda s: None)
    calls = []

    def fn():
        calls.append(1)
        if len(calls) < 2:
            raise ccxt.RateLimitExceeded("slow down")
        return "ok"
    assert ex._call(fn, mutating=True) == "ok"
    assert len(calls) == 2


def test_market_entry_does_not_retry_network_errors():
    """market_entry (order placement) must route through _call with
    mutating=True. Precision lookup is bypassed here (covered by its own
    tests above) so this test isolates just the retry-classification
    behavior without needing ccxt's real markets loaded."""
    ex = make_executor()
    ex.amount_to_precision = lambda symbol, qty: qty
    calls = []

    def fake_create_order(*a, **k):
        calls.append(1)
        raise ccxt.NetworkError("connection reset")
    ex._ex.create_order = fake_create_order
    try:
        ex.market_entry("BTC/USDT", "buy", 0.01)
        assert False, "expected NetworkError to propagate without retry"
    except ccxt.NetworkError:
        pass
    assert len(calls) == 1


# ── fetch_all_positions: one bulk call for the whole account ──
def test_fetch_all_positions_filters_zero_size_and_strips_settle_suffix():
    ex = make_executor()
    ex._ex.fetch_positions = lambda *a, **k: [
        {"symbol": "BTC/USDT:USDT", "contracts": 0.01},
        {"symbol": "ETH/USDT:USDT", "contracts": 0},   # flat -- excluded
    ]
    result = ex.fetch_all_positions()
    assert result == {"BTC/USDT": {"symbol": "BTC/USDT:USDT", "contracts": 0.01}}


# ── InvalidNonce (Bybit "invalid timestamp/recv_window"): resync, don't
# just blindly retry with the same stale clock offset -- observed in
# production after the host was powered off overnight. ──
def test_call_resyncs_time_on_invalid_nonce_then_retries(monkeypatch):
    ex = make_executor()
    monkeypatch.setattr("utils.bybit_executor.time.sleep", lambda s: None)
    resynced = []
    ex._ex.load_time_difference = lambda: resynced.append(1)
    calls = []

    def fn():
        calls.append(1)
        if len(calls) < 2:
            raise ccxt.InvalidNonce("recv_window check failed")
        return "ok"
    assert ex._call(fn) == "ok"
    assert len(calls) == 2
    assert resynced == [1]   # resynced exactly once, before the retry that succeeded


def test_call_resyncs_time_but_does_not_retry_mutating_calls():
    ex = make_executor()
    resynced = []
    ex._ex.load_time_difference = lambda: resynced.append(1)
    calls = []

    def fn():
        calls.append(1)
        raise ccxt.InvalidNonce("recv_window check failed")
    try:
        ex._call(fn, mutating=True)
        assert False, "expected InvalidNonce to propagate without retry"
    except ccxt.InvalidNonce:
        pass
    assert len(calls) == 1        # no retry -- still avoids a duplicate real order
    assert resynced == [1]        # but the clock is still fixed for the NEXT call


def test_call_survives_time_resync_itself_failing(monkeypatch):
    """If load_time_difference() itself errors (e.g. no network at all),
    that must not mask or replace the original InvalidNonce."""
    ex = make_executor()
    monkeypatch.setattr("utils.bybit_executor.time.sleep", lambda s: None)

    def broken_resync():
        raise RuntimeError("no network")
    ex._ex.load_time_difference = broken_resync
    calls = []

    def fn():
        calls.append(1)
        raise ccxt.InvalidNonce("recv_window check failed")
    try:
        ex._call(fn)
        assert False, "expected InvalidNonce to propagate after exhausting retries"
    except ccxt.InvalidNonce:
        pass
    assert len(calls) == ex.MAX_RETRIES


def test_market_entry_retries_until_fill_and_fee_are_confirmed(monkeypatch):
    ex = make_executor()
    ex.amount_to_precision = lambda symbol, qty: qty
    ex._ex.create_order = lambda *args, **kwargs: {"id": "entry-1"}
    monkeypatch.setattr(ex, "FILL_CONFIRM_DELAYS", (0, 0))
    responses = [
        {"id": "entry-1", "status": "open", "filled": 0.0},
        {
            "id": "entry-1",
            "status": "closed",
            "filled": 0.02,
            "average": 100.25,
            "fee": {"cost": 0.012},
        },
    ]
    ex._ex.fetch_order = lambda *args, **kwargs: responses.pop(0)

    order = ex.market_entry("BTC/USDT", "buy", 0.02)

    assert order["fill_confirmed"] is True
    assert order["fee_confirmed"] is True
    assert order["filled"] == 0.02
    assert order["average"] == 100.25
    assert order["fee"]["cost"] == 0.012
    assert responses == []


def test_market_entry_uses_trade_fills_when_order_fee_is_missing(monkeypatch):
    ex = make_executor()
    ex.amount_to_precision = lambda symbol, qty: qty
    ex._ex.create_order = lambda *args, **kwargs: {"id": "entry-2"}
    monkeypatch.setattr(ex, "FILL_CONFIRM_DELAYS", (0,))
    ex._ex.fetch_order = lambda *args, **kwargs: {
        "id": "entry-2",
        "status": "closed",
        "filled": 0.02,
        "average": 100.5,
    }
    ex._ex.fetch_my_trades = lambda *args, **kwargs: [
        {
            "order": "entry-2",
            "amount": 0.01,
            "price": 100.0,
            "cost": 1.0,
            "fee": {"cost": 0.001},
        },
        {
            "order": "entry-2",
            "amount": 0.01,
            "price": 101.0,
            "cost": 1.01,
            "fee": {"cost": 0.001},
        },
    ]

    order = ex.market_entry("BTC/USDT", "buy", 0.02)

    assert order["fill_confirmed"] is True
    assert order["fee_confirmed"] is True
    assert order["confirmation_source"] == "my_trades"
    assert abs(order["average"] - 100.5) < 1e-9
    assert order["fee"]["cost"] == 0.002


def test_closed_pnl_falls_back_to_raw_v5_when_unified_history_is_empty():
    ex = make_executor()
    ex._ex.fetch_positions_history = lambda *args, **kwargs: []
    calls = []

    def raw_closed_pnl(params):
        calls.append(params)
        return {
            "result": {
                "list": [
                    {
                        "symbol": "BTCUSDT",
                        "closedPnl": "-1.25",
                        "closedSize": "0.02",
                    }
                ]
            }
        }

    ex._ex.privateGetV5PositionClosedPnl = raw_closed_pnl

    records = ex.fetch_closed_pnl("BTC/USDT", since_ms=1_234_000)

    assert records[0]["closedPnl"] == "-1.25"
    assert calls == [{
        "category": "linear",
        "symbol": "BTCUSDT",
        "limit": 100,
        "startTime": 1_234_000,
    }]
