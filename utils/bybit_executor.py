"""
Bybit live execution -- real orders, real money.

Sync ccxt (matches the rest of the project's ccxt usage in utils/data_manager.py;
no asyncio/ccxt.async_support mismatch to introduce). Modeled on the proven
patterns of a separate, already-live Bybit bot (test-root exchange.py /
trade_executor.py, not part of this project):
- real exchange-side stop-loss/take-profit orders, never client-side-only
- ccxt's own amount_to_precision/price_to_precision -- never a hand round()
- exchange minimum qty/notional is looked up and enforced by the caller
  (agents/live_trader.py), never silently resized here
- a categorized retry policy: real denials never retry, transient network/rate
  limit errors get a capped exponential backoff, a down exchange gets one
  longer pause
"""
import os
import time

import ccxt
from loguru import logger


class BybitExecutor:
    """Thin wrapper around ccxt.bybit for linear USDT perpetuals.

    Every public method that talks to the exchange routes through `_call`,
    which classifies ccxt exceptions into "denial, don't retry" (bad params,
    insufficient funds), "transient, retry with backoff" (rate limit,
    network), or "exchange down, pause and retry" (ExchangeNotAvailable).
    """

    MAX_RETRIES = 3
    FILL_CONFIRM_DELAYS = (0.0, 0.25, 0.50, 1.0)

    def __init__(self, api_key: str | None = None, api_secret: str | None = None,
                testnet: bool | None = None):
        self.api_key = api_key or os.getenv("BYBIT_API_KEY")
        self.api_secret = api_secret or os.getenv("BYBIT_API_SECRET")
        if testnet is None:
            testnet = os.getenv("BYBIT_TESTNET", "true").lower() == "true"
        self.testnet = testnet
        self.enabled = bool(self.api_key and self.api_secret)

        self._ex = ccxt.bybit({
            "apiKey": self.api_key or "",
            "secret": self.api_secret or "",
            "enableRateLimit": True,
            "options": {
                "defaultType": "swap",
                "adjustForTimeDifference": True,
                "recvWindow": 10_000,
            },
        })
        if self.testnet:
            self._ex.set_sandbox_mode(True)
        self._ex.has["fetchCurrencies"] = False
        self._markets: dict = {}
        self._markets_loaded = False
        # No eager time sync here -- _call() resyncs reactively on the first
        # InvalidNonce it hits (see below), which is enough in practice (the
        # self-heal loop picks it up within one cycle) without forcing every
        # construction -- including in tests -- to make a real network call.

        logger.info(f"[Bybit] BybitExecutor {'enabled' if self.enabled else 'DISABLED (no API key)'}"
                    + (" [TESTNET]" if self.testnet else " [LIVE -- REAL MONEY]"))

    # ── symbol / market helpers ──
    @staticmethod
    def to_ccxt_symbol(symbol: str) -> str:
        """BTC/USDT -> BTC/USDT:USDT -- same linear-swap convention DataManager._mkt() uses."""
        return f"{symbol}:USDT" if ":" not in symbol else symbol

    def _ensure_markets(self):
        if self._markets_loaded:
            return
        markets = self._call(self._ex.load_markets)
        self._markets = {sym: m for sym, m in markets.items()
                         if m.get("linear") and m.get("swap")}
        self._markets_loaded = True

    def get_market_limits(self, symbol: str) -> dict:
        """{'min_qty', 'min_notional', 'max_leverage'} for the given unified symbol."""
        self._ensure_markets()
        ccxt_sym = self.to_ccxt_symbol(symbol)
        market = self._markets.get(ccxt_sym) or self._ex.market(ccxt_sym)
        limits = market.get("limits", {})
        return {
            "min_qty": (limits.get("amount") or {}).get("min"),
            "min_notional": (limits.get("cost") or {}).get("min"),
            "max_leverage": (limits.get("leverage") or {}).get("max") or 100,
        }

    def amount_to_precision(self, symbol: str, qty: float) -> float:
        self._ensure_markets()
        return float(self._ex.amount_to_precision(self.to_ccxt_symbol(symbol), qty))

    def price_to_precision(self, symbol: str, price: float) -> float:
        self._ensure_markets()
        return float(self._ex.price_to_precision(self.to_ccxt_symbol(symbol), price))

    # Public market data (read-only)
    def fetch_order_book(self, symbol: str, limit: int = 50) -> dict:
        """Read Bybit's public order book through ccxt.

        Raven uses this as a required execution-quality gate before entry.
        It does not place, edit, or cancel orders.
        """
        return self._call(self._ex.fetch_order_book, self.to_ccxt_symbol(symbol), limit)

    def fetch_recent_trades(self, symbol: str, limit: int = 100) -> list[dict]:
        """Recent public trades for a symbol, used only for order-flow context."""
        trades = self._call(self._ex.fetch_trades, self.to_ccxt_symbol(symbol), None, limit)
        return trades or []

    # ── account ──
    def fetch_equity(self) -> float | None:
        """Real USDT equity, or None if the fetch fails -- never fabricated."""
        try:
            balance = self._call(self._ex.fetch_balance, {"type": "swap"})
        except Exception as e:
            logger.warning(f"[Bybit] fetch_equity failed: {e}")
            return None
        usdt = balance.get("USDT") or {}
        total = usdt.get("total")
        if total is not None:
            return float(total)
        # Raw-info fallback: some unified accounts don't populate `total` for swap
        try:
            for acct in balance.get("info", {}).get("result", {}).get("list", []):
                if acct.get("accountType") in ("UNIFIED", "CONTRACT"):
                    return float(acct["totalEquity"])
        except (KeyError, TypeError, ValueError):
            pass
        return None

    def set_leverage(self, symbol: str, leverage: float) -> bool:
        """Idempotent -- Bybit's "leverage not modified" error means success, not failure."""
        ccxt_sym = self.to_ccxt_symbol(symbol)
        try:
            self._call(self._ex.set_leverage, leverage, ccxt_sym,
                      {"buyLeverage": str(leverage), "sellLeverage": str(leverage)})
            return True
        except ccxt.ExchangeError as e:
            if self._is_idempotent_error(e):
                return True
            raise

    @staticmethod
    def _is_idempotent_error(e: Exception) -> bool:
        msg = str(e).lower()
        return "not modified" in msg

    # ── orders ──
    def market_entry(self, symbol: str, side: str, qty: float) -> dict:
        """side: 'buy' or 'sell'. Returns the ccxt order dict (real fill)."""
        ccxt_sym = self.to_ccxt_symbol(symbol)
        qty_p = self.amount_to_precision(symbol, qty)
        order = self._call(
            self._ex.create_order, ccxt_sym, "market", side, qty_p, mutating=True
        )
        return self.confirm_order_fill(order, symbol, expected_qty=qty_p)

    def place_stop_market(self, symbol: str, side: str, qty: float, trigger_price: float) -> dict:
        """Real exchange-side conditional stop-market order, reduce-only.
        `side` is the CLOSING side (opposite of the position's entry side).

        Bybit requires an explicit triggerDirection for every conditional
        order (rejected otherwise: "stop/trigger orders require a
        triggerDirection parameter"). Closing a long (side="sell") means the
        stop fires when price FALLS to the trigger -> descending (2);
        closing a short (side="buy") means it fires when price RISES to the
        trigger -> ascending (1)."""
        ccxt_sym = self.to_ccxt_symbol(symbol)
        qty_p = self.amount_to_precision(symbol, qty)
        trig_p = self.price_to_precision(symbol, trigger_price)
        trigger_direction = 2 if side == "sell" else 1
        params = {
            "reduceOnly": True,
            "stopOrderType": "Stop",
            "triggerPrice": trig_p,
            "triggerBy": "LastPrice",
            "triggerDirection": trigger_direction,
            "orderFilter": "StopOrder",
        }
        return self._call(self._ex.create_order, ccxt_sym, "market", side, qty_p, None, params,
                          mutating=True)

    def place_reduce_only_limit(self, symbol: str, side: str, qty: float, price: float) -> dict:
        """Real reduce-only take-profit limit order. `side` is the CLOSING side."""
        ccxt_sym = self.to_ccxt_symbol(symbol)
        qty_p = self.amount_to_precision(symbol, qty)
        price_p = self.price_to_precision(symbol, price)
        return self._call(self._ex.create_order, ccxt_sym, "limit", side, qty_p, price_p,
                          {"reduceOnly": True}, mutating=True)

    def close_market(self, symbol: str, side: str, qty: float) -> dict:
        """Reduce-only market close. `side` is the CLOSING side (opposite of the position)."""
        ccxt_sym = self.to_ccxt_symbol(symbol)
        qty_p = self.amount_to_precision(symbol, qty)
        order = self._call(
            self._ex.create_order, ccxt_sym, "market", side, qty_p, None,
            {"reduceOnly": True}, mutating=True,
        )
        return self.confirm_order_fill(order, symbol, expected_qty=qty_p)

    @staticmethod
    def _fee_cost(order: dict) -> tuple[float, bool]:
        fee = order.get("fee")
        if isinstance(fee, dict) and fee.get("cost") is not None:
            return float(fee.get("cost") or 0.0), True
        fees = order.get("fees")
        if isinstance(fees, list) and fees:
            costs = [
                float(row.get("cost") or 0.0)
                for row in fees if isinstance(row, dict) and row.get("cost") is not None
            ]
            if costs:
                return sum(costs), True
        return 0.0, False

    def _trades_for_order(self, order_id: str, symbol: str) -> list[dict]:
        ccxt_sym = self.to_ccxt_symbol(symbol)
        try:
            trades = self._call(
                self._ex.fetch_my_trades,
                ccxt_sym,
                None,
                100,
                {"orderId": order_id},
            ) or []
        except Exception:
            return []
        matched = []
        for trade in trades:
            trade_order = trade.get("order") or (trade.get("info") or {}).get("orderId")
            if trade_order and str(trade_order) != str(order_id):
                continue
            matched.append(trade)
        return matched

    def _aggregate_order_trades(self, order_id: str, symbol: str) -> dict | None:
        trades = self._trades_for_order(order_id, symbol)
        if not trades:
            return None
        filled = sum(float(row.get("amount") or 0.0) for row in trades)
        cost = sum(
            float(row.get("cost") or 0.0)
            or float(row.get("amount") or 0.0) * float(row.get("price") or 0.0)
            for row in trades
        )
        average = cost / filled if filled > 0 else 0.0
        fee = 0.0
        fee_confirmed = False
        for row in trades:
            row_fee, confirmed = self._fee_cost(row)
            fee += row_fee
            fee_confirmed = fee_confirmed or confirmed
        return {
            "id": order_id,
            "status": "closed",
            "filled": filled,
            "average": average,
            "cost": cost,
            "fee": {"cost": fee} if fee_confirmed else None,
            "fill_confirmed": filled > 0 and average > 0,
            "fee_confirmed": fee_confirmed,
            "confirmation_source": "my_trades",
        }

    def confirm_order_fill(self, order: dict, symbol: str,
                           expected_qty: float | None = None) -> dict:
        """Poll order history and fills until price, size and fee are settled."""
        best = dict(order or {})
        order_id = best.get("id")
        if not order_id:
            best["fill_confirmed"] = False
            best["fee_confirmed"] = self._fee_cost(best)[1]
            best["confirmation_source"] = "create_order_without_id"
            return best

        for delay in self.FILL_CONFIRM_DELAYS:
            if delay > 0:
                time.sleep(delay)
            try:
                fetched = self.fetch_order(str(order_id), symbol)
            except Exception:
                fetched = None
            if fetched:
                best.update({
                    key: value for key, value in fetched.items()
                    if value is not None
                })

            filled = float(best.get("filled") or 0.0)
            average = float(best.get("average") or best.get("price") or 0.0)
            fee_cost, fee_confirmed = self._fee_cost(best)
            expected_filled = (
                expected_qty is None
                or filled >= float(expected_qty) * 0.999
            )
            fill_confirmed = filled > 0 and average > 0 and expected_filled
            if fill_confirmed and not fee_confirmed:
                aggregate = self._aggregate_order_trades(str(order_id), symbol)
                if aggregate:
                    best.update({
                        key: value for key, value in aggregate.items()
                        if value is not None
                    })
                    filled = float(best.get("filled") or 0.0)
                    average = float(best.get("average") or 0.0)
                    fee_cost, fee_confirmed = self._fee_cost(best)
                    fill_confirmed = filled > 0 and average > 0
            if fill_confirmed and fee_confirmed:
                best["fill_confirmed"] = True
                best["fee_confirmed"] = True
                best["confirmation_source"] = best.get(
                    "confirmation_source", "fetch_order"
                )
                best["fee"] = {"cost": fee_cost}
                return best

        filled = float(best.get("filled") or 0.0)
        average = float(best.get("average") or best.get("price") or 0.0)
        fee_cost, fee_confirmed = self._fee_cost(best)
        best["fill_confirmed"] = filled > 0 and average > 0
        best["fee_confirmed"] = fee_confirmed
        best["confirmation_source"] = "best_available_after_retry"
        if fee_confirmed:
            best["fee"] = {"cost": fee_cost}
        return best

    def fetch_order_fill(self, order_id: str, symbol: str,
                         expected_qty: float | None = None) -> dict:
        order = self.fetch_order(order_id, symbol) or {"id": order_id}
        return self.confirm_order_fill(order, symbol, expected_qty=expected_qty)

    def cancel_order(self, order_id: str, symbol: str) -> None:
        try:
            self._call(self._ex.cancel_order, order_id, self.to_ccxt_symbol(symbol))
        except ccxt.OrderNotFound:
            pass  # already filled/cancelled -- nothing to clean up

    def fetch_order(self, order_id: str, symbol: str) -> dict | None:
        try:
            # Bybit's fetchOrder refuses to run without this flag ("can only
            # access an order if it is in the last 500 orders... set
            # params['acknowledged'] = True to hide this warning") -- our
            # orders are always recent, so this is safe to always set.
            return self._call(self._ex.fetch_order, order_id, self.to_ccxt_symbol(symbol),
                              {"acknowledged": True})
        except ccxt.OrderNotFound:
            return None

    def fetch_position(self, symbol: str) -> dict | None:
        """The real open position for this symbol, or None if flat."""
        positions = self._call(self._ex.fetch_positions, [self.to_ccxt_symbol(symbol)])
        for p in positions:
            if float(p.get("contracts") or 0) > 0:
                return p
        return None

    def fetch_all_positions(self) -> dict:
        """Every real open position across the whole account, in ONE call --
        {symbol: position} keyed by our plain 'BTC/USDT' format. ccxt/Bybit's
        fetch_positions() explicitly rejects a multi-symbol list ("does not
        accept an array with more than one symbol"), but calling it with no
        filter at all returns everything -- far cheaper than one call per
        symbol when scanning a large symbol universe for orphans."""
        positions = self._call(self._ex.fetch_positions)
        result = {}
        for p in positions:
            if float(p.get("contracts") or 0) > 0:
                sym = (p.get("symbol") or "").split(":")[0]
                if sym:
                    result[sym] = p
        return result

    def fetch_closed_pnl(self, symbol: str, since_ms: int | None = None) -> list[dict]:
        """Real realized PnL records from Bybit -- never computed locally."""
        ccxt_sym = self.to_ccxt_symbol(symbol)
        try:
            records = self._call(
                self._ex.fetch_positions_history, [ccxt_sym], since_ms
            ) or []
            if records:
                return records
        except (AttributeError, ccxt.NotSupported):
            pass

        # ccxt/Bybit can return an empty unified history even when the raw
        # V5 closed-PnL endpoint already has the record. An empty result is
        # therefore not authoritative and must be verified here.
        params = {
            "category": "linear",
            "symbol": ccxt_sym.split(":")[0].replace("/", ""),
            "limit": 100,
        }
        if since_ms:
            params["startTime"] = since_ms
        resp = self._call(self._ex.privateGetV5PositionClosedPnl, params)
        return (resp.get("result", {}) or {}).get("list", []) or []

    # ── retry wrapper ──
    def _call(self, fn, *args, mutating: bool = False, **kwargs):
        """`mutating=True` (order-placing calls) disables retries for
        NetworkError/RequestTimeout/ExchangeNotAvailable: a timeout doesn't
        tell us whether Bybit actually received and executed the request
        before the response was lost, so blindly retrying risks placing the
        SAME real order twice. RateLimitExceeded is still safely retryable
        even when mutating -- a 429 means the request was rejected before
        Bybit ever acted on it, so there is no ambiguity to compound."""
        delay = 1.0
        last_exc: Exception = RuntimeError("Unknown Bybit error")
        for _ in range(self.MAX_RETRIES):
            try:
                return fn(*args, **kwargs)
            except (ccxt.InsufficientFunds, ccxt.InvalidOrder):
                raise  # our params/balance are the problem -- no retry
            except ccxt.RateLimitExceeded as e:
                last_exc = e
                time.sleep(delay)
                delay = min(delay * 2, 60.0)
            except ccxt.InvalidNonce as e:
                # Bybit rejected our request timestamp/recv_window -- almost
                # always a stale local clock offset after the process or
                # machine was suspended/idle for a while (observed in
                # production after the host was powered off overnight).
                # Resync once so the NEXT attempt -- this retry, or the next
                # scan cycle's self-heal for a mutating call we don't retry
                # here -- uses a corrected offset instead of failing the
                # exact same way repeatedly.
                try:
                    self._ex.load_time_difference()
                except Exception:
                    pass
                if mutating:
                    raise
                last_exc = e
                time.sleep(delay)
                delay = min(delay * 2, 30.0)
            except (ccxt.NetworkError, ccxt.RequestTimeout) as e:
                if mutating:
                    raise
                last_exc = e
                time.sleep(delay)
                delay = min(delay * 2, 30.0)
            except ccxt.ExchangeNotAvailable as e:
                if mutating:
                    raise
                last_exc = e
                time.sleep(60.0)
            except ccxt.ExchangeError:
                raise  # everything else -- surface immediately, don't mask it
        raise last_exc
