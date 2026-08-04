"""WebSocket order-book / tape tests.

Everything here drives the pure ingestion path (`BookState.apply`,
`TradeTape.ingest`, `MicrostructureWindow`, `BybitOrderflowStream.handle_message`)
with hand-built Bybit V5 payloads — no socket is ever opened.
"""
import time

from utils.orderbook_ws import (
    BookState, BybitOrderflowStream, MicrostructureWindow, Trade, TradeTape,
)

SYMBOL = "BTCUSDT"


def ob(msg_type, u, seq, bids, asks, cts=1_700_000_000_000, symbol=SYMBOL):
    """One orderbook.50.<SYMBOL> message."""
    return {
        "topic": f"orderbook.50.{symbol}",
        "type": msg_type,
        "ts": cts,
        "cts": cts,
        "data": {
            "s": symbol,
            "b": [[str(p), str(q)] for p, q in bids],
            "a": [[str(p), str(q)] for p, q in asks],
            "u": u,
            "seq": seq,
        },
    }


def trade_row(trade_id, price, size, side="Buy", ts_ms=1_700_000_000_000):
    return {"i": str(trade_id), "T": ts_ms, "p": str(price), "v": str(size), "S": side}


def snap(book, bids=((99.99, 1.0),), asks=((100.01, 1.0),), u=100, seq=1000, cts=1_700_000_000_000):
    return book.apply(ob("snapshot", u, seq, bids, asks, cts))


# ────────────────────────── snapshot / delta ──────────────────────────
def test_snapshot_builds_the_book():
    book = BookState(SYMBOL)
    assert snap(book, [(99.99, 2.0), (99.95, 5.0)], [(100.01, 3.0)]) == "snapshot"
    assert book.synced is True
    assert book.best_bid == 99.99
    assert book.best_ask == 100.01
    assert book.mid == 100.0
    assert book.update_id == 100
    assert book.snapshots == 1


def test_delta_adds_updates_and_deletes_levels():
    book = BookState(SYMBOL)
    snap(book, [(99.99, 2.0)], [(100.01, 3.0)], u=100)
    # 99.98 added, 99.99 resized, 100.01 deleted (size "0"), 100.02 added
    assert book.apply(
        ob("delta", 101, 1001, [(99.98, 4.0), (99.99, 7.0)], [(100.01, 0), (100.02, 1.0)])
    ) == "delta"
    assert book.bids == {99.99: 7.0, 99.98: 4.0}
    assert book.asks == {100.02: 1.0}
    assert book.best_ask == 100.02
    assert book.deltas == 1 and book.gaps == 0


def test_delta_cannot_bootstrap_a_book():
    """A delta arriving before any snapshot is a gap, not a half-built book."""
    book = BookState(SYMBOL)
    assert book.apply(ob("delta", 55, 900, [(99.99, 1.0)], [(100.01, 1.0)])) == "gap"
    assert book.synced is False
    assert book.bids == {} and book.asks == {}
    assert book.last_gap_reason == "delta_before_snapshot"


def test_update_id_jump_is_a_gap_and_drops_the_book():
    book = BookState(SYMBOL)
    snap(book, u=100)
    # 100 -> 102: message 101 was lost, so every level is now suspect
    assert book.apply(ob("delta", 102, 1002, [(99.98, 1.0)], [])) == "gap"
    assert book.synced is False
    assert book.bids == {} and book.asks == {}
    assert book.update_id is None
    assert book.gaps == 1
    assert "update_id_jump 100->102" in book.last_gap_reason


def test_contiguous_update_ids_are_not_a_gap():
    book = BookState(SYMBOL)
    snap(book, u=100)
    for u in (101, 102, 103):
        assert book.apply(ob("delta", u, 1000 + u, [(99.98, 1.0)], [])) == "delta"
    assert book.gaps == 0 and book.update_id == 103


def test_sequence_regression_is_a_gap():
    """seq going backwards means the message came from a different service
    instance — the book must be rebuilt even if update ids look contiguous."""
    book = BookState(SYMBOL)
    snap(book, u=100, seq=5000)
    assert book.apply(ob("delta", 101, 4999, [(99.98, 1.0)], [])) == "gap"
    assert "sequence_regression" in book.last_gap_reason


def test_u1_service_restart_is_treated_as_a_fresh_snapshot():
    book = BookState(SYMBOL)
    snap(book, [(99.99, 1.0), (99.90, 9.0)], [(100.01, 1.0)], u=100)
    # Bybit restarts the service and re-emits u == 1
    assert book.apply(ob("delta", 1, 1, [(50.0, 1.0)], [(50.1, 1.0)])) == "snapshot"
    assert book.bids == {50.0: 1.0}          # the old book is gone, not merged
    assert book.asks == {50.1: 1.0}
    assert book.synced is True and book.gaps == 0


def test_recovery_after_gap_requires_a_snapshot():
    book = BookState(SYMBOL)
    snap(book, u=100)
    book.apply(ob("delta", 105, 1005, [(99.98, 1.0)], []))       # gap
    assert book.apply(ob("delta", 106, 1006, [(99.98, 1.0)], [])) == "gap"
    assert snap(book, u=200, seq=2000) == "snapshot"
    assert book.synced is True
    assert book.apply(ob("delta", 201, 2001, [(99.98, 1.0)], [])) == "delta"


# ────────────────────────── book reads ──────────────────────────
def test_microprice_leans_toward_the_thin_side():
    book = BookState(SYMBOL)
    # 10 on the bid, 1 on the offer -> the next print is likely higher
    snap(book, [(99.99, 10.0)], [(100.01, 1.0)])
    assert book.mid == 100.0
    assert book.microprice() > book.mid


def test_depth_and_imbalance_respect_the_bps_band():
    book = BookState(SYMBOL)
    snap(
        book,
        [(99.99, 1.0), (99.90, 100.0)],    # 99.90 is 10bps below mid
        [(100.01, 1.0)],
    )
    bid5, ask5 = book.depth_notional(5)
    bid25, ask25 = book.depth_notional(25)
    assert bid5 < bid25                     # the far level only counts at 25bps
    assert round(bid5, 2) == 99.99
    assert book.imbalance(5) < book.imbalance(25)
    assert book.imbalance(25) > 0.9         # a wall of bids inside the band


def test_largest_level_and_level_notional():
    book = BookState(SYMBOL)
    snap(book, [(99.99, 1.0), (99.95, 300.0)], [(100.01, 1.0)])
    price, notional = book.largest_level("bid", 25)
    assert price == 99.95
    assert round(notional) == round(99.95 * 300)
    assert round(book.level_notional(99.95)) == round(99.95 * 300)
    assert book.level_notional(98.0) == 0.0


def test_empty_book_reads_are_zero_not_exceptions():
    book = BookState(SYMBOL)
    assert book.mid == 0.0 and book.spread_bps() == 0.0
    assert book.microprice() == 0.0
    assert book.depth_notional(5) == (0.0, 0.0)
    assert book.imbalance(5) == 0.0


# ────────────────────────── trade tape ──────────────────────────
def test_trades_are_deduplicated_by_trade_id():
    tape = TradeTape()
    rows = [trade_row(1, 100.0, 1.0), trade_row(2, 100.1, 2.0)]
    assert tape.ingest(rows) == 2
    # Bybit replays the tail of the tape on resubscribe
    assert tape.ingest(rows) == 0
    assert tape.accepted == 2
    assert tape.duplicates == 2
    assert len(tape.trades) == 2


def test_partial_replay_keeps_only_the_new_prints():
    tape = TradeTape()
    tape.ingest([trade_row(1, 100.0, 1.0), trade_row(2, 100.0, 1.0)])
    added = tape.ingest([trade_row(2, 100.0, 1.0), trade_row(3, 100.0, 1.0)])
    assert added == 1
    assert [t.trade_id for t in tape.trades] == ["1", "2", "3"]


def test_taker_side_and_notional():
    tape = TradeTape()
    tape.ingest([trade_row(1, 100.0, 2.0, side="Buy"), trade_row(2, 100.0, 3.0, side="Sell")])
    buy, sell = tape.trades
    assert buy.side == "buy" and buy.notional == 200.0
    assert sell.side == "sell" and sell.notional == 300.0


def test_window_uses_the_matching_engine_clock():
    tape = TradeTape()
    base = 1_700_000_000_000
    tape.ingest([
        trade_row(1, 100.0, 1.0, ts_ms=base),
        trade_row(2, 100.0, 1.0, ts_ms=base + 4_000),
        trade_row(3, 100.0, 1.0, ts_ms=base + 9_000),
    ])
    now = base + 10_000
    assert len(tape.window(now, 5.0)) == 1      # only the +9s print
    assert len(tape.window(now, 15.0)) == 3
    assert tape.last_ts_ms == base + 9_000


def test_retention_drops_ancient_prints():
    tape = TradeTape(retention_sec=10.0)
    base = 1_700_000_000_000
    tape.ingest([trade_row(1, 100.0, 1.0, ts_ms=base)])
    tape.ingest([trade_row(2, 100.0, 1.0, ts_ms=base + 60_000)])
    assert [t.trade_id for t in tape.trades] == ["2"]


def test_zero_size_or_zero_price_prints_are_ignored():
    tape = TradeTape()
    assert tape.ingest([trade_row(1, 0, 1.0), trade_row(2, 100.0, 0)]) == 0


# ────────────────────── rolling microstructure ──────────────────────
def feed_book(micro, book, bids, asks, u, cts):
    book.apply(ob("delta" if book.synced else "snapshot", u, u * 10, bids, asks, cts))
    micro.on_book(book)


def test_flow_and_price_response_are_measured_on_one_window():
    """The 5s flow number and the 5s price move come from the same interval —
    that is the whole point of the rewrite."""
    book, micro, tape = BookState(SYMBOL), MicrostructureWindow(SYMBOL), TradeTape()
    base = 1_700_000_000_000
    snap(book, [(99.99, 1.0)], [(100.01, 1.0)], cts=base)
    micro.on_book(book)
    feed_book(
        micro, book,
        [(99.99, 0), (100.09, 1.0)],      # the old quote is deleted, not stacked
        [(100.01, 0), (100.11, 1.0)],
        101, base + 4_000,
    )
    tape.ingest([
        trade_row(1, 100.0, 10.0, "Buy", base + 1_000),
        trade_row(2, 100.0, 2.0, "Sell", base + 2_000),
        trade_row(9, 100.0, 50.0, "Buy", base - 30_000),   # outside the 5s window
    ])
    m = micro.metrics(tape, base + 4_000, 5.0)
    assert m["trades"] == 2                       # the -30s print is excluded
    assert round(m["buy_notional"]) == 1000
    assert round(m["sell_notional"]) == 200
    assert m["trade_flow"] > 0.6
    assert round(m["cvd_notional"]) == 800
    assert m["mid_response_bps"] > 9              # mid 100.00 -> 100.10
    assert m["book_updates"] == 2

    wide = micro.metrics(tape, base + 4_000, 60.0)
    assert wide["trades"] == 3                    # same tape, wider interval


def test_ofi_is_positive_when_the_bid_is_reinforced():
    book, micro = BookState(SYMBOL), MicrostructureWindow(SYMBOL)
    base = 1_700_000_000_000
    snap(book, [(99.99, 1.0)], [(100.01, 1.0)], cts=base)
    micro.on_book(book)
    feed_book(micro, book, [(99.99, 20.0)], [], 101, base + 1_000)
    m = micro.metrics(TradeTape(), base + 1_000, 5.0)
    assert m["ofi_notional"] > 0


def test_ofi_is_negative_when_the_bid_is_pulled():
    book, micro = BookState(SYMBOL), MicrostructureWindow(SYMBOL)
    base = 1_700_000_000_000
    snap(book, [(99.99, 20.0), (99.98, 1.0)], [(100.01, 1.0)], cts=base)
    micro.on_book(book)
    feed_book(micro, book, [(99.99, 0)], [], 101, base + 1_000)   # bid pulled
    m = micro.metrics(TradeTape(), base + 1_000, 5.0)
    assert m["ofi_notional"] < 0


def test_absorption_shape_big_flow_no_move_wall_refilled():
    """Aggressive selling, a bid wall that gets refilled, and a mid that does
    not move — the three facts the absorption rule is allowed to combine."""
    book, micro, tape = BookState(SYMBOL), MicrostructureWindow(SYMBOL), TradeTape()
    base = 1_700_000_000_000
    snap(book, [(99.99, 1.0), (99.95, 300.0)], [(100.01, 1.0)], cts=base)
    micro.on_book(book)
    for k, qty in enumerate((260.0, 300.0, 330.0), start=1):
        feed_book(micro, book, [(99.95, qty)], [], 100 + k, base + k * 1_000)
        prints = [trade_row(k, 99.95, 40.0, "Sell", base + k * 1_000)]
        tape.ingest(prints)
        micro.on_trades([Trade(base + k * 1_000, 99.95, 40.0, 99.95 * 40, "sell", str(k))])

    m = micro.metrics(tape, base + 3_000, 5.0)
    assert m["sell_notional"] > m["buy_notional"]
    assert abs(m["mid_response_bps"]) < 1.0            # price did not give way

    wall = micro.wall_report()["bid"]
    assert wall["price"] == 99.95
    assert wall["consumed_notional"] > 0
    assert wall["replenished_notional"] > 0             # it was refilled
    assert wall["persistence"] == 1.0                   # never halved


def test_wall_pulled_without_being_traded_is_flagged_as_spoof():
    book, micro = BookState(SYMBOL), MicrostructureWindow(SYMBOL)
    base = 1_700_000_000_000
    snap(book, [(99.99, 1.0), (99.95, 300.0)], [(100.01, 1.0)], cts=base)
    micro.on_book(book)
    feed_book(micro, book, [(99.95, 300.0)], [], 101, base + 500)
    assert micro.wall_report()["spoof_events"] == 0
    feed_book(micro, book, [(99.95, 0)], [], 102, base + 1_000)   # ~30k pulled in 1s
    assert micro.wall_report()["spoof_events"] == 1


def test_wall_eaten_by_aggressors_is_not_spoof():
    book, micro = BookState(SYMBOL), MicrostructureWindow(SYMBOL)
    base = 1_700_000_000_000
    snap(book, [(99.99, 1.0), (99.95, 300.0)], [(100.01, 1.0)], cts=base)
    micro.on_book(book)
    feed_book(micro, book, [(99.95, 300.0)], [], 101, base + 500)
    micro.on_trades([Trade(base + 600, 99.95, 200.0, 99.95 * 200, "sell", "x")])
    feed_book(micro, book, [(99.95, 0)], [], 102, base + 1_000)
    assert micro.wall_report()["spoof_events"] == 0     # consumed, not pulled


# ────────────────────────── stream plumbing ──────────────────────────
class FakeWS:
    def __init__(self):
        self.sent = []

    def send(self, payload):
        self.sent.append(payload)


def make_stream(symbols=("BTC/USDT",)):
    return BybitOrderflowStream(list(symbols))


def test_handle_message_routes_book_and_trades():
    stream = make_stream()
    stream.handle_message(ob("snapshot", 100, 1000, [(99.99, 1.0)], [(100.01, 1.0)]))
    stream.handle_message({
        "topic": f"publicTrade.{SYMBOL}",
        "data": [trade_row(1, 100.0, 1.0)],
    })
    feed = stream.feeds[SYMBOL]
    assert feed.book.synced is True
    assert feed.tape.accepted == 1


def test_unknown_symbol_and_empty_topic_are_ignored():
    stream = make_stream()
    stream.handle_message(ob("snapshot", 1, 1, [(1.0, 1.0)], [(2.0, 1.0)], symbol="DOGEUSDT"))
    stream.handle_message({"data": []})
    assert all(not f.book.synced for f in stream.feeds.values())


def test_gap_requests_a_resubscribe_for_that_symbol_only():
    stream = make_stream(["BTC/USDT", "ETH/USDT"])
    ws = FakeWS()
    stream._ws = ws
    stream.handle_message(ob("snapshot", 100, 1000, [(99.99, 1.0)], [(100.01, 1.0)]))
    stream.handle_message(ob("delta", 105, 1005, [(99.98, 1.0)], []))
    feed = stream.feeds[SYMBOL]
    assert feed.resync_requested is True
    assert feed.book.synced is False
    assert any("unsubscribe" in s and SYMBOL in s for s in ws.sent)
    assert any('"subscribe"' in s and SYMBOL in s for s in ws.sent)
    assert stream.feeds["ETHUSDT"].resync_requested is False


def test_stale_when_symbol_not_subscribed():
    stream = make_stream()
    assert stream.staleness("SOL/USDT") == {"stale": True, "reason": "symbol_not_subscribed"}


def test_stale_while_awaiting_the_first_snapshot():
    stream = make_stream()
    state = stream.staleness("BTC/USDT")
    assert state["stale"] is True and state["reason"] == "awaiting_snapshot"


def test_stale_when_the_book_stopped_updating():
    stream = make_stream()
    now_ms = time.time() * 1000
    stream.handle_message(ob("snapshot", 100, 1000, [(99.99, 1.0)], [(100.01, 1.0)], cts=now_ms))
    book = stream.feeds[SYMBOL].book
    assert stream.staleness("BTC/USDT")["stale"] is False
    book.local_ts = time.time() - (stream.max_book_age_sec + 1)
    state = stream.staleness("BTC/USDT")
    assert state["stale"] is True and state["reason"] == "book_age"


def test_stale_on_clock_skew():
    stream = make_stream()
    skewed = (time.time() - stream.max_clock_skew_sec - 5) * 1000
    stream.handle_message(ob("snapshot", 100, 1000, [(99.99, 1.0)], [(100.01, 1.0)], cts=skewed))
    state = stream.staleness("BTC/USDT")
    assert state["stale"] is True and state["reason"] == "clock_skew"


def test_stale_on_one_sided_book():
    stream = make_stream()
    now_ms = time.time() * 1000
    stream.handle_message(ob("snapshot", 100, 1000, [], [], cts=now_ms))
    state = stream.staleness("BTC/USDT")
    assert state["stale"] is True and state["reason"] == "empty_book"


def test_snapshot_marks_itself_unavailable_when_stale():
    """`available` is what a caller gates an entry on."""
    stream = make_stream()
    stream.handle_message(ob("snapshot", 100, 1000, [(99.99, 1.0)], [(100.01, 1.0)]))
    out = stream.snapshot("BTC/USDT")
    assert out["stale"] is True                 # 2023 timestamp -> huge skew
    assert out["available"] is False
    assert out["stale_reason"] == "clock_skew"


def test_snapshot_reports_live_metrics_and_health():
    stream = make_stream()
    now_ms = time.time() * 1000
    stream.handle_message(
        ob("snapshot", 100, 1000, [(99.99, 5.0), (99.95, 10.0)], [(100.01, 1.0)], cts=now_ms)
    )
    stream.handle_message({
        "topic": f"publicTrade.{SYMBOL}",
        "data": [trade_row(1, 100.0, 3.0, "Buy", now_ms)],
    })
    out = stream.snapshot("BTC/USDT")
    assert out["available"] is True
    assert out["symbol"] == "BTC/USDT"          # display form is preserved
    assert out["mid"] == 100.0
    assert out["imbalance_5bps"] > 0
    assert set(out["windows"]) == {"w5s", "w15s", "w60s"}
    assert out["windows"]["w5s"]["trades"] == 1
    assert out["health"]["synced"] is True
    assert out["health"]["snapshots"] == 1


def test_health_aggregates_across_symbols():
    stream = make_stream(["BTC/USDT", "ETH/USDT"])
    stream.handle_message(ob("snapshot", 100, 1000, [(99.99, 1.0)], [(100.01, 1.0)]))
    stream.handle_message(ob("delta", 200, 2000, [(99.98, 1.0)], []))    # gap
    h = stream.health()
    assert h["symbols"] == 2
    assert h["synced"] == 0
    assert h["gaps"] == 1
