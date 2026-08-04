"""Bybit V5 order-book (L50) + public-trade WebSocket microstructure.

Replaces the five REST snapshots Raven used to poll before every entry.  Five
0.75s-apart REST reads are five random photographs: they cannot see a wall
being refilled, cannot tell an aggressive sweep from a slow drip, and cost
~4 seconds of decision latency during which the price the setup was measured
at has already moved.

The module is split so that everything decision-relevant is pure and unit
testable, and only the socket itself does I/O:

    BookState              snapshot/delta application, update-id continuity,
                           sequence-gap detection, resync bookkeeping
    TradeTape              publicTrade ingestion with trade-id dedup
    MicrostructureWindow   rolling 5/15/60 s metrics over ONE time base
    BybitOrderflowStream   the websocket-client thread that feeds the above

Timestamps: every window uses the MATCHING-ENGINE clock — `cts` for book
updates (falling back to `ts`) and `T` for trades — never local wall clock.
Local time is used for one thing only: deciding that the feed has gone
stale, which is a liveness question, not a measurement.

Bybit V5 contract (public/linear):
  orderbook.50.<SYMBOL>   type=snapshot|delta, data.u update id, data.seq
                          cross-sequence, data.b/.a as [price, size] with
                          size "0" meaning delete.  u == 1 means the service
                          restarted and the next message is a fresh snapshot.
  publicTrade.<SYMBOL>    data[]: T ts, S taker side, v size, p price,
                          i trade id (dedup key).
"""
from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

from loguru import logger

BYBIT_PUBLIC_LINEAR = "wss://stream.bybit.com/v5/public/linear"

DEFAULT_DEPTH = 50
DEFAULT_WINDOWS_SEC = (5.0, 15.0, 60.0)
# a book older than this is not a book any more
DEFAULT_MAX_BOOK_AGE_SEC = 2.0
DEFAULT_MAX_CLOCK_SKEW_SEC = 5.0

# Observers are intentionally write-only side channels.  They make it possible
# to archive the exact public feed and its integrity events without coupling
# the recorder to trading or letting a recorder failure alter book handling.
RawMessageObserver = Callable[[str, int], None]
StreamEventObserver = Callable[[dict], None]


def _f(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# ────────────────────────────── book ──────────────────────────────
class BookState:
    """One symbol's L50 book.

    Not thread-safe on its own; BybitOrderflowStream owns the lock.
    """

    def __init__(self, symbol: str):
        self.symbol = symbol
        self.bids: dict[float, float] = {}
        self.asks: dict[float, float] = {}
        self.update_id: int | None = None
        self.seq: int | None = None
        self.engine_ts_ms: float | None = None
        self.local_ts: float | None = None
        self.synced = False
        # diagnostics — surfaced to the journal so a bad feed is visible
        self.snapshots = 0
        self.deltas = 0
        self.gaps = 0
        self.last_gap_reason: str | None = None
        self.last_gap_ts: float | None = None

    # -- ingestion --
    def apply(self, message: dict) -> str:
        """Apply one orderbook.50 message.

        Returns "snapshot", "delta", or "gap".  On "gap" the book is dropped
        and marked unsynced: the caller must resubscribe, and until a fresh
        snapshot arrives every metric reader sees stale=True.
        """
        data = message.get("data") or {}
        msg_type = str(message.get("type") or "").lower()
        u = data.get("u")
        u = int(u) if u is not None else None
        seq = data.get("seq")
        seq = int(seq) if seq is not None else None

        if msg_type == "snapshot" or u == 1 or not self.synced:
            if msg_type != "snapshot" and u != 1:
                # a delta cannot bootstrap a book
                self._mark_gap("delta_before_snapshot")
                return "gap"
            self._load_snapshot(data, message)
            return "snapshot"

        if u is not None and self.update_id is not None and u != self.update_id + 1:
            self._mark_gap(f"update_id_jump {self.update_id}->{u}")
            return "gap"
        if (seq is not None and self.seq is not None and seq < self.seq):
            self._mark_gap(f"sequence_regression {self.seq}->{seq}")
            return "gap"

        self._apply_side(self.bids, data.get("b") or [])
        self._apply_side(self.asks, data.get("a") or [])
        self.update_id = u if u is not None else self.update_id
        self.seq = seq if seq is not None else self.seq
        self._stamp(message)
        self.deltas += 1
        return "delta"

    def _load_snapshot(self, data: dict, message: dict) -> None:
        self.bids = {}
        self.asks = {}
        self._apply_side(self.bids, data.get("b") or [])
        self._apply_side(self.asks, data.get("a") or [])
        u = data.get("u")
        seq = data.get("seq")
        self.update_id = int(u) if u is not None else None
        self.seq = int(seq) if seq is not None else None
        self._stamp(message)
        self.synced = True
        self.snapshots += 1
        self.last_gap_reason = None

    @staticmethod
    def _apply_side(side: dict[float, float], rows: list) -> None:
        for row in rows:
            if not row or len(row) < 2:
                continue
            price = _f(row[0])
            size = _f(row[1])
            if price <= 0:
                continue
            if size <= 0:
                side.pop(price, None)
            else:
                side[price] = size

    def _stamp(self, message: dict) -> None:
        engine = message.get("cts") or message.get("ts")
        self.engine_ts_ms = _f(engine, 0.0) or self.engine_ts_ms
        self.local_ts = time.time()

    def _mark_gap(self, reason: str) -> None:
        self.gaps += 1
        self.last_gap_reason = reason
        self.last_gap_ts = time.time()
        self.synced = False
        self.bids = {}
        self.asks = {}
        self.update_id = None
        self.seq = None

    # -- reads --
    @property
    def best_bid(self) -> float:
        return max(self.bids) if self.bids else 0.0

    @property
    def best_ask(self) -> float:
        return min(self.asks) if self.asks else 0.0

    @property
    def mid(self) -> float:
        bb, ba = self.best_bid, self.best_ask
        return (bb + ba) / 2 if bb > 0 and ba > 0 else 0.0

    def spread_bps(self) -> float:
        bb, ba, mid = self.best_bid, self.best_ask, self.mid
        return (ba - bb) / mid * 10_000 if mid > 0 else 0.0

    def microprice(self) -> float:
        """Size-weighted fair price: leans toward the thinner side, which is
        where the next trade is most likely to print."""
        bb, ba = self.best_bid, self.best_ask
        if bb <= 0 or ba <= 0:
            return 0.0
        qb = self.bids.get(bb, 0.0)
        qa = self.asks.get(ba, 0.0)
        total = qb + qa
        if total <= 0:
            return (bb + ba) / 2
        return (bb * qa + ba * qb) / total

    def depth_notional(self, bps: float) -> tuple[float, float]:
        """(bid, ask) resting notional within `bps` of mid."""
        mid = self.mid
        if mid <= 0:
            return 0.0, 0.0
        band = mid * bps / 10_000
        bid = sum(p * q for p, q in self.bids.items() if p >= mid - band)
        ask = sum(p * q for p, q in self.asks.items() if p <= mid + band)
        return bid, ask

    def imbalance(self, bps: float) -> float:
        bid, ask = self.depth_notional(bps)
        total = bid + ask
        return (bid - ask) / total if total > 0 else 0.0

    def largest_level(self, side: str, bps: float) -> tuple[float, float]:
        """(price, notional) of the biggest resting level within the band."""
        mid = self.mid
        if mid <= 0:
            return 0.0, 0.0
        band = mid * bps / 10_000
        book = self.bids if side == "bid" else self.asks
        best = (0.0, 0.0)
        for price, size in book.items():
            if side == "bid" and price < mid - band:
                continue
            if side == "ask" and price > mid + band:
                continue
            notional = price * size
            if notional > best[1]:
                best = (price, notional)
        return best

    def level_notional(self, price: float, tol_bps: float = 1.0) -> float:
        """Resting notional at (approximately) one price, both sides."""
        if price <= 0:
            return 0.0
        tol = price * tol_bps / 10_000
        total = 0.0
        for book in (self.bids, self.asks):
            for p, q in book.items():
                if abs(p - price) <= tol:
                    total += p * q
        return total

    def snapshot_summary(self) -> dict:
        bid5, ask5 = self.depth_notional(5)
        bid10, ask10 = self.depth_notional(10)
        bid25, ask25 = self.depth_notional(25)
        return {
            "engine_ts_ms": self.engine_ts_ms,
            "best_bid": self.best_bid,
            "best_ask": self.best_ask,
            "best_bid_qty": self.bids.get(self.best_bid, 0.0),
            "best_ask_qty": self.asks.get(self.best_ask, 0.0),
            "mid": self.mid,
            "microprice": self.microprice(),
            "spread_bps": self.spread_bps(),
            "bid_5bps": bid5, "ask_5bps": ask5,
            "bid_10bps": bid10, "ask_10bps": ask10,
            "bid_25bps": bid25, "ask_25bps": ask25,
        }


# ────────────────────────────── tape ──────────────────────────────
@dataclass
class Trade:
    ts_ms: float
    price: float
    size: float
    notional: float
    side: str          # "buy" = aggressive buy (taker lifted the offer)
    trade_id: str


class TradeTape:
    """publicTrade ingestion, deduplicated by Bybit's trade id.

    Bybit replays the last trades on (re)subscribe and can repeat an id after
    a reconnect; counting one sweep twice is exactly how a $900 tape starts
    looking like $2 700 of conviction.
    """

    def __init__(self, retention_sec: float = 300.0, max_ids: int = 20_000):
        self.retention_sec = retention_sec
        self.trades: deque[Trade] = deque()
        self._ids: deque[str] = deque(maxlen=max_ids)
        self._id_set: set[str] = set()
        self.duplicates = 0
        self.accepted = 0

    def ingest(self, rows: list[dict]) -> int:
        added = 0
        for row in rows or []:
            trade_id = str(row.get("i") or "")
            if trade_id and trade_id in self._id_set:
                self.duplicates += 1
                continue
            price = _f(row.get("p"))
            size = _f(row.get("v"))
            if price <= 0 or size <= 0:
                continue
            ts_ms = _f(row.get("T"))
            side = "buy" if str(row.get("S", "")).lower().startswith("b") else "sell"
            if trade_id:
                if len(self._ids) == self._ids.maxlen:
                    self._id_set.discard(self._ids[0])
                self._ids.append(trade_id)
                self._id_set.add(trade_id)
            self.trades.append(
                Trade(ts_ms, price, size, price * size, side, trade_id)
            )
            added += 1
            self.accepted += 1
        self._trim()
        return added

    def _trim(self) -> None:
        if not self.trades:
            return
        cutoff = self.trades[-1].ts_ms - self.retention_sec * 1000
        while self.trades and self.trades[0].ts_ms < cutoff:
            self.trades.popleft()

    def window(self, now_ms: float, seconds: float) -> list[Trade]:
        cutoff = now_ms - seconds * 1000
        return [t for t in self.trades if t.ts_ms >= cutoff]

    @property
    def last_ts_ms(self) -> float:
        return self.trades[-1].ts_ms if self.trades else 0.0


# ──────────────────────── rolling microstructure ────────────────────────
@dataclass
class WallState:
    price: float = 0.0
    initial_notional: float = 0.0
    min_notional: float = 0.0
    last_notional: float = 0.0
    replenished: float = 0.0     # sum of positive size increases at the level
    consumed: float = 0.0        # aggressive notional printed at/through it
    samples: int = 0
    held_samples: int = 0
    born_ts_ms: float = 0.0
    vanished: bool = False


class MicrostructureWindow:
    """Rolling book/tape state over ONE matching-engine time base.

    Everything a decision reads — flow, price response, replenishment — is
    measured on the same [now - window, now] interval, so "big flow that
    moved nothing" is a statement about one interval, not a comparison of a
    4-second REST poll against a 100-trade REST page of unknown length.
    """

    def __init__(self, symbol: str, windows_sec=DEFAULT_WINDOWS_SEC,
                 wall_band_bps: float = 25.0,
                 spoof_min_notional: float = 25_000.0,
                 spoof_max_lifetime_sec: float = 10.0,
                 history_sec: float = 300.0):
        self.symbol = symbol
        self.windows_sec = tuple(windows_sec)
        self.wall_band_bps = wall_band_bps
        self.spoof_min_notional = spoof_min_notional
        self.spoof_max_lifetime_sec = spoof_max_lifetime_sec
        self.history_sec = history_sec
        self.book_history: deque[dict] = deque()
        self._prev: dict | None = None
        self._ofi: deque[tuple[float, float]] = deque()   # (engine ts, e_n)
        self.walls: dict[str, WallState] = {}
        self.spoof_events: deque[float] = deque()

    # -- ingestion --
    def on_book(self, book: BookState) -> None:
        summary = book.snapshot_summary()
        ts = summary["engine_ts_ms"] or 0.0
        if ts <= 0:
            return
        self._update_ofi(summary, ts)
        self._update_walls(book, summary, ts)
        self.book_history.append(summary)
        cutoff = ts - self.history_sec * 1000
        while self.book_history and (self.book_history[0]["engine_ts_ms"] or 0) < cutoff:
            self.book_history.popleft()
        while self._ofi and self._ofi[0][0] < cutoff:
            self._ofi.popleft()
        while self.spoof_events and self.spoof_events[0] < cutoff:
            self.spoof_events.popleft()
        self._prev = summary

    def _update_ofi(self, cur: dict, ts: float) -> None:
        """Cont-Kukanov order-flow imbalance on the best quotes.

        Positive = net buying pressure added at the touch.  Unlike a static
        depth ratio this counts what CHANGED, so pulling a bid is as bearish
        as adding an offer.
        """
        prev = self._prev
        if not prev:
            return
        e = 0.0
        pb, pb_prev = cur["best_bid"], prev["best_bid"]
        qb, qb_prev = cur["best_bid_qty"], prev["best_bid_qty"]
        if pb > pb_prev:
            e += pb * qb
        elif pb == pb_prev:
            e += pb * (qb - qb_prev)
        else:
            e -= pb_prev * qb_prev
        pa, pa_prev = cur["best_ask"], prev["best_ask"]
        qa, qa_prev = cur["best_ask_qty"], prev["best_ask_qty"]
        if pa < pa_prev:
            e -= pa * qa
        elif pa == pa_prev:
            e -= pa * (qa - qa_prev)
        else:
            e += pa_prev * qa_prev
        self._ofi.append((ts, e))

    def _update_walls(self, book: BookState, summary: dict, ts: float) -> None:
        for side in ("bid", "ask"):
            price, notional = book.largest_level(side, self.wall_band_bps)
            wall = self.walls.get(side)
            if wall is None or price <= 0 or (
                wall.price > 0 and abs(price - wall.price) / max(wall.price, 1e-9) > 1e-6
            ):
                if wall is not None and wall.price > 0 and not wall.vanished:
                    self._maybe_spoof(wall, ts)
                wall = WallState(
                    price=price, initial_notional=notional, min_notional=notional,
                    last_notional=notional, born_ts_ms=ts,
                )
                self.walls[side] = wall
                continue
            if notional > wall.last_notional:
                wall.replenished += notional - wall.last_notional
            wall.min_notional = min(wall.min_notional, notional)
            wall.last_notional = notional
            wall.samples += 1
            if notional >= 0.5 * max(wall.initial_notional, 1e-9):
                wall.held_samples += 1

    def _maybe_spoof(self, wall: WallState, ts: float) -> None:
        """A large level that vanished quickly without being traded through."""
        if wall.initial_notional < self.spoof_min_notional:
            return
        lifetime = (ts - wall.born_ts_ms) / 1000.0
        if lifetime > self.spoof_max_lifetime_sec:
            return
        if wall.consumed >= 0.2 * wall.initial_notional:
            return   # it was eaten, not pulled
        wall.vanished = True
        self.spoof_events.append(ts)

    def on_trades(self, trades: list[Trade]) -> None:
        """Attribute aggressive prints to the walls they hit."""
        for tr in trades:
            for side, wall in self.walls.items():
                if wall.price <= 0:
                    continue
                tol = wall.price * 2 / 10_000
                hit = (
                    (side == "bid" and tr.side == "sell" and tr.price <= wall.price + tol)
                    or (side == "ask" and tr.side == "buy" and tr.price >= wall.price - tol)
                )
                if hit:
                    wall.consumed += tr.notional

    # -- reads --
    def metrics(self, tape: TradeTape, now_ms: float, seconds: float) -> dict:
        books = [b for b in self.book_history
                 if (b["engine_ts_ms"] or 0) >= now_ms - seconds * 1000]
        trades = tape.window(now_ms, seconds)
        buy = sum(t.notional for t in trades if t.side == "buy")
        sell = sum(t.notional for t in trades if t.side == "sell")
        total = buy + sell
        first_mid = books[0]["mid"] if books else 0.0
        last_mid = books[-1]["mid"] if books else 0.0
        response_bps = (
            (last_mid - first_mid) / first_mid * 10_000 if first_mid > 0 else 0.0
        )
        ofi = sum(e for ts, e in self._ofi if ts >= now_ms - seconds * 1000)
        cvd = buy - sell
        span = max((trades[-1].ts_ms - trades[0].ts_ms) / 1000.0, 1e-9) if len(trades) > 1 else seconds
        return {
            "window_sec": seconds,
            "book_updates": len(books),
            "trades": len(trades),
            "buy_notional": round(buy, 2),
            "sell_notional": round(sell, 2),
            "total_notional": round(total, 2),
            "trade_flow": round((buy - sell) / total, 4) if total > 0 else 0.0,
            "cvd_notional": round(cvd, 2),
            "trade_rate_usdt_sec": round(total / max(span, 1e-9), 2),
            "trades_per_sec": round(len(trades) / max(span, 1e-9), 3),
            "mid_response_bps": round(response_bps, 4),
            "ofi_notional": round(ofi, 2),
            "spread_bps_max": round(max((b["spread_bps"] for b in books), default=0.0), 4),
            "spread_bps_mean": round(
                sum(b["spread_bps"] for b in books) / len(books), 4
            ) if books else 0.0,
            "imbalance_5bps": round(
                _mean([_imb(b, "5bps") for b in books]), 4),
            "imbalance_25bps": round(
                _mean([_imb(b, "25bps") for b in books]), 4),
            "bid_depth_25bps": round(_mean([b["bid_25bps"] for b in books]), 2),
            "ask_depth_25bps": round(_mean([b["ask_25bps"] for b in books]), 2),
            "microprice_lean_bps": round(_mean([
                (b["microprice"] - b["mid"]) / b["mid"] * 10_000
                for b in books if b["mid"] > 0
            ]), 4),
        }

    def wall_report(self) -> dict:
        out = {}
        for side, wall in self.walls.items():
            out[side] = {
                "price": round(wall.price, 10),
                "initial_notional": round(wall.initial_notional, 2),
                "last_notional": round(wall.last_notional, 2),
                "min_notional": round(wall.min_notional, 2),
                "consumed_notional": round(wall.consumed, 2),
                "replenished_notional": round(wall.replenished, 2),
                "replenishment_ratio": round(
                    wall.replenished / wall.consumed, 4
                ) if wall.consumed > 0 else None,
                "persistence": round(
                    wall.held_samples / wall.samples, 4
                ) if wall.samples else None,
                "samples": wall.samples,
            }
        out["spoof_events"] = len(self.spoof_events)
        return out


def _mean(values: list[float]) -> float:
    values = [v for v in values if v is not None and not math.isnan(v)]
    return sum(values) / len(values) if values else 0.0


def _imb(book: dict, key: str) -> float:
    bid, ask = book[f"bid_{key}"], book[f"ask_{key}"]
    total = bid + ask
    return (bid - ask) / total if total > 0 else 0.0


# ────────────────────────────── stream ──────────────────────────────
@dataclass
class SymbolFeed:
    book: BookState
    tape: TradeTape
    micro: MicrostructureWindow
    last_trade_local_ts: float = 0.0
    resync_requested: bool = False
    stats: dict = field(default_factory=dict)


class BybitOrderflowStream:
    """One background thread, one socket, N symbols.

    Contract with the caller: `snapshot(symbol)` never blocks on the network
    and always reports `stale` honestly.  A stale feed must forbid entry —
    trading on a book that stopped updating is worse than not trading.
    """

    def __init__(self, symbols: list[str], url: str = BYBIT_PUBLIC_LINEAR,
                 depth: int = DEFAULT_DEPTH,
                 windows_sec=DEFAULT_WINDOWS_SEC,
                 max_book_age_sec: float = DEFAULT_MAX_BOOK_AGE_SEC,
                 max_clock_skew_sec: float = DEFAULT_MAX_CLOCK_SKEW_SEC,
                 raw_message_observer: RawMessageObserver | None = None,
                 stream_event_observer: StreamEventObserver | None = None):
        self.symbols = [s.replace("/", "").upper() for s in symbols]
        self._display = {s.replace("/", "").upper(): s for s in symbols}
        self.url = url
        self.depth = depth
        self.max_book_age_sec = max_book_age_sec
        self.max_clock_skew_sec = max_clock_skew_sec
        self.raw_message_observer = raw_message_observer
        self.stream_event_observer = stream_event_observer
        self.feeds: dict[str, SymbolFeed] = {
            s: SymbolFeed(
                book=BookState(s), tape=TradeTape(),
                micro=MicrostructureWindow(s, windows_sec=windows_sec),
            )
            for s in self.symbols
        }
        self._lock = threading.RLock()
        self._ws = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.connected = False
        self.connects = 0
        self.reconnects = 0
        self.last_error: str | None = None

    def _observe_raw(self, raw: str, received_at_ns: int) -> None:
        """Archive a frame before parsing it, without trusting the observer."""
        if not self.raw_message_observer:
            return
        try:
            self.raw_message_observer(raw, received_at_ns)
        except Exception as exc:
            # A recorder cannot be allowed to stop a public market-data feed.
            logger.error(f"[Orderflow] raw observer failed: {exc}")

    def _emit_event(self, event: dict) -> None:
        """Report connection/gap diagnostics without trusting the observer."""
        if not self.stream_event_observer:
            return
        try:
            self.stream_event_observer(event)
        except Exception as exc:
            logger.error(f"[Orderflow] event observer failed: {exc}")

    # -- lifecycle --
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run_forever, name="bybit-orderflow", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        try:
            if self._ws:
                self._ws.close()
        except Exception:
            pass
        if self._thread:
            self._thread.join(timeout=5)

    def _run_forever(self) -> None:
        backoff = 1.0
        while not self._stop.is_set():
            try:
                self._connect_once()
                backoff = 1.0
            except Exception as exc:
                self.last_error = str(exc)[:200]
                logger.warning(f"[Orderflow] socket error: {exc}")
            finally:
                was_connected = self.connected
                self.connected = False
                if was_connected:
                    self._emit_event({
                        "event": "stream_disconnected",
                        "received_at_ns": time.time_ns(),
                        "connects": self.connects,
                        "reconnects": self.reconnects,
                        "last_error": self.last_error,
                    })
            if self._stop.is_set():
                break
            self.reconnects += 1
            # every reconnect invalidates every book: an L50 delta stream has
            # no history, so each symbol must wait for a fresh snapshot
            with self._lock:
                for feed in self.feeds.values():
                    feed.book.synced = False
                    feed.book.bids = {}
                    feed.book.asks = {}
            time.sleep(min(backoff, 30.0))
            backoff *= 2

    def _connect_once(self) -> None:
        import websocket  # websocket-client

        args = []
        for sym in self.symbols:
            args.append(f"orderbook.{self.depth}.{sym}")
            args.append(f"publicTrade.{sym}")
        ws = websocket.create_connection(self.url, timeout=15)
        self._ws = ws
        self.connected = True
        self.connects += 1
        self._emit_event({
            "event": "stream_connected",
            "received_at_ns": time.time_ns(),
            "connects": self.connects,
            "reconnects": self.reconnects,
            "symbols": list(self.symbols),
        })
        ws.send(json.dumps({"op": "subscribe", "args": args}))
        last_ping = time.time()
        while not self._stop.is_set():
            if time.time() - last_ping > 20:
                ws.send(json.dumps({"op": "ping"}))
                last_ping = time.time()
            raw = ws.recv()
            if not raw:
                continue
            received_at_ns = time.time_ns()
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            self._observe_raw(raw, received_at_ns)
            try:
                self.handle_message(json.loads(raw), received_at_ns=received_at_ns)
            except Exception as exc:
                logger.warning(f"[Orderflow] bad message: {exc}")
                self._emit_event({
                    "event": "message_parse_error",
                    "received_at_ns": received_at_ns,
                    "error": str(exc)[:200],
                })
        ws.close()

    # -- ingestion (pure enough to drive from tests) --
    def handle_message(self, message: dict, received_at_ns: int | None = None) -> None:
        topic = str(message.get("topic") or "")
        if not topic:
            return
        parts = topic.split(".")
        symbol = parts[-1]
        feed = self.feeds.get(symbol)
        if feed is None:
            return
        with self._lock:
            if topic.startswith("orderbook"):
                result = feed.book.apply(message)
                if result == "gap":
                    feed.resync_requested = True
                    self._emit_event({
                        "event": "book_gap",
                        "received_at_ns": received_at_ns or time.time_ns(),
                        "symbol": self._display.get(symbol, symbol),
                        "topic": topic,
                        "reason": feed.book.last_gap_reason,
                        "engine_ts_ms": feed.book.engine_ts_ms,
                    })
                    self._resubscribe(symbol)
                    return
                feed.micro.on_book(feed.book)
                feed.resync_requested = False
                if result == "snapshot":
                    self._emit_event({
                        "event": "book_snapshot",
                        "received_at_ns": received_at_ns or time.time_ns(),
                        "symbol": self._display.get(symbol, symbol),
                        "topic": topic,
                        "engine_ts_ms": feed.book.engine_ts_ms,
                        "update_id": feed.book.update_id,
                        "sequence": feed.book.seq,
                    })
            elif topic.startswith("publicTrade"):
                rows = message.get("data") or []
                before = len(feed.tape.trades)
                feed.tape.ingest(rows)
                new = list(feed.tape.trades)[before:]
                feed.micro.on_trades(new)
                feed.last_trade_local_ts = time.time()

    def _resubscribe(self, symbol: str) -> None:
        if not self._ws:
            return
        try:
            self._ws.send(json.dumps({
                "op": "unsubscribe", "args": [f"orderbook.{self.depth}.{symbol}"],
            }))
            self._ws.send(json.dumps({
                "op": "subscribe", "args": [f"orderbook.{self.depth}.{symbol}"],
            }))
        except Exception as exc:
            logger.warning(f"[Orderflow] resubscribe failed for {symbol}: {exc}")

    # -- reads --
    def _key(self, symbol: str) -> str:
        return symbol.replace("/", "").upper()

    def staleness(self, symbol: str) -> dict:
        feed = self.feeds.get(self._key(symbol))
        if feed is None:
            return {"stale": True, "reason": "symbol_not_subscribed"}
        book = feed.book
        now = time.time()
        if not book.synced:
            return {"stale": True, "reason": book.last_gap_reason or "awaiting_snapshot"}
        if book.local_ts is None:
            return {"stale": True, "reason": "no_book_yet"}
        age = now - book.local_ts
        if age > self.max_book_age_sec:
            return {"stale": True, "reason": "book_age", "age_sec": round(age, 3)}
        if book.engine_ts_ms:
            skew = abs(now - book.engine_ts_ms / 1000.0)
            if skew > self.max_clock_skew_sec:
                return {"stale": True, "reason": "clock_skew", "skew_sec": round(skew, 3)}
        if not book.bids or not book.asks:
            return {"stale": True, "reason": "empty_book"}
        return {"stale": False, "reason": "live", "age_sec": round(age, 3)}

    def snapshot(self, symbol: str,
                 windows_sec=DEFAULT_WINDOWS_SEC) -> dict:
        """Everything a decision needs, on one matching-engine clock."""
        key = self._key(symbol)
        feed = self.feeds.get(key)
        stale = self.staleness(symbol)
        if feed is None:
            return {"symbol": symbol, "available": False, **stale}
        with self._lock:
            book = feed.book
            now_ms = max(book.engine_ts_ms or 0.0, feed.tape.last_ts_ms)
            windows = {
                f"w{int(w)}s": feed.micro.metrics(feed.tape, now_ms, w)
                for w in windows_sec
            } if now_ms > 0 else {}
            return {
                "symbol": self._display.get(key, symbol),
                "available": not stale["stale"],
                "stale": stale["stale"],
                "stale_reason": stale.get("reason"),
                "book_age_sec": stale.get("age_sec"),
                "engine_ts_ms": book.engine_ts_ms,
                "best_bid": book.best_bid,
                "best_ask": book.best_ask,
                "mid": book.mid,
                "microprice": book.microprice(),
                "spread_bps": round(book.spread_bps(), 4),
                "imbalance_5bps": round(book.imbalance(5), 4),
                "imbalance_10bps": round(book.imbalance(10), 4),
                "imbalance_25bps": round(book.imbalance(25), 4),
                "depth_5bps": [round(v, 2) for v in book.depth_notional(5)],
                "depth_10bps": [round(v, 2) for v in book.depth_notional(10)],
                "depth_25bps": [round(v, 2) for v in book.depth_notional(25)],
                "windows": windows,
                "walls": feed.micro.wall_report(),
                "health": {
                    "synced": book.synced,
                    "snapshots": book.snapshots,
                    "deltas": book.deltas,
                    "gaps": book.gaps,
                    "last_gap_reason": book.last_gap_reason,
                    "trade_duplicates": feed.tape.duplicates,
                    "trades_accepted": feed.tape.accepted,
                    "connected": self.connected,
                    "reconnects": self.reconnects,
                },
            }

    def health(self) -> dict:
        with self._lock:
            return {
                "connected": self.connected,
                "connects": self.connects,
                "reconnects": self.reconnects,
                "last_error": self.last_error,
                "symbols": len(self.feeds),
                "synced": sum(1 for f in self.feeds.values() if f.book.synced),
                "gaps": sum(f.book.gaps for f in self.feeds.values()),
                "trade_duplicates": sum(f.tape.duplicates for f in self.feeds.values()),
            }
