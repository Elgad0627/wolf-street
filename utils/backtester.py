"""
Flash strategy backtester—the gate between "strategy drafted" and
"strategy can trade".

Honesty contract:
- conditions are evaluated by utils.strategy_rules — the SAME evaluator the
  live scanner uses; there is no separate backtest implementation;
- 1h/4h views are resampled from 15m closed candles and mapped WITHOUT
  lookahead (a 15m bar only sees higher-timeframe candles that had fully
  closed by its own close);
- a signal on the close of bar N enters at the OPEN of bar N+1 with entry
  slippage and taker fees; stops are checked before targets inside a bar;
  funding accrues every 8h;
- risk is a fixed $ amount per trade (no compounding) so the profit factor
  measures the rules, not the position sizing.
"""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from loguru import logger

from utils import costs
from utils import strategy_rules as rules

ACCOUNT = 10_000.0
RISK_PCT = 0.01
ATR_SL_MULT = 1.5   # defaults when the strategy gives no explicit exits
ATR_TP_MULT = 3.0
WARMUP_BARS_15M = 500          # ≥ 30 closed 4h candles before trading
GATE_MIN_TRADES = 20
GATE_MIN_PF = 1.1

# Walk-forward: a Raven-found hypothesis must hold up OUT of the window it
# was found in, not just on it — proves the edge isn't pure overfitting.
WF_TRAIN_DAYS = 60
WF_TEST_DAYS = 30
WF_GATE_TEST_MIN_TRADES = 10   # out-of-sample sample floor (smaller than
                               # GATE_MIN_TRADES since the window is smaller)
WF_GATE_TEST_MIN_PF = 1.1
WF_GATE_TRAIN_MIN_PF = 1.0     # train just needs to not be actively broken


def _resample(df15: pd.DataFrame, freq: str) -> pd.DataFrame:
    return df15.resample(freq).agg({
        'open': 'first', 'high': 'max', 'low': 'min',
        'close': 'last', 'volume': 'sum',
    }).dropna()


def _series_pack(df: pd.DataFrame) -> dict:
    """Mirrors strategy_rules.build_snapshot's per-timeframe key set exactly
    -- a metric added to one but not the other silently never matches in
    backtests even though it matches live (see tests/test_backtester.py's
    key-parity test)."""
    close = df['close']
    return {
        "close": close.to_numpy(),
        "rsi": rules.rsi_series(close).to_numpy(),
        "ema9": rules.ema_series(close, 9).to_numpy(),
        "ema21": rules.ema_series(close, 21).to_numpy(),
        "ema50": rules.ema_series(close, 50).to_numpy(),
        "ema200": rules.ema_series(close, 200).to_numpy(),
        "macd_label": rules.macd_label_series(close).to_numpy(),
        "macd_hist": rules.macd_hist_series(close).to_numpy(),
        "cross": rules.cross_label_series(close).to_numpy(),
        "bb_pct": rules.bb_pct_series(close).to_numpy(),
        "bb_signal": rules.bb_signal_series(close).to_numpy(),
        "stoch_k": rules.stoch_k_series(df).to_numpy(),
        "stoch_signal": rules.stoch_signal_series(df).to_numpy(),
        "adx": rules.adx_series(df).to_numpy(),
        "vol_ratio": rules.volume_ratio_series(df).to_numpy(),
        "rsi_div": rules.rsi_divergence_series(close).to_numpy(),
    }


def _closed_index_map(df15: pd.DataFrame, htf: pd.DataFrame, freq: str) -> np.ndarray:
    """For each 15m bar: index of the last HTF candle CLOSED by that bar's close.
    Pure Timedelta arithmetic — no assumptions about the datetime64 unit."""
    close_times_15 = (df15.index + pd.Timedelta(minutes=15)).values
    htf_close_times = (htf.index + pd.Timedelta(freq)).values
    return np.searchsorted(htf_close_times, close_times_15, side='right') - 1


def simulate_symbol(symbol: str, df15: pd.DataFrame, strategy: dict) -> list[dict]:
    """Run the strategy over one symbol's 15m history. Returns closed trades."""
    if df15 is None or len(df15) < WARMUP_BARS_15M + 10:
        return []

    h1 = _resample(df15, '1h')
    h4 = _resample(df15, '4h')
    packs = {"15m": _series_pack(df15), "1h": _series_pack(h1), "4h": _series_pack(h4)}
    idx_1h = _closed_index_map(df15, h1, '1h')
    idx_4h = _closed_index_map(df15, h4, '4h')
    atr1 = rules.atr_series(h1).to_numpy()

    action = strategy.get("action", "buy")
    sl_pct = strategy.get("stop_loss_pct")
    tp_pct = strategy.get("take_profit_pct")
    max_hold_hours = strategy.get("max_hold_hours")
    risk_amount = ACCOUNT * RISK_PCT

    opens = df15['open'].to_numpy()
    highs = df15['high'].to_numpy()
    lows = df15['low'].to_numpy()
    closes = df15['close'].to_numpy()
    times = df15.index

    def snapshot_at(i: int) -> dict:
        j1, j4 = idx_1h[i], idx_4h[i]
        if j1 < 30 or j4 < 30:
            return {}
        snap = {}
        for tf, j in (("15m", i), ("1h", j1), ("4h", j4)):
            pack = packs[tf]
            snap[tf] = {
                "close": float(pack["close"][j]),
                "rsi": float(pack["rsi"][j]),
                "ema9": float(pack["ema9"][j]),
                "ema21": float(pack["ema21"][j]),
                "ema50": float(pack["ema50"][j]),
                "ema200": float(pack["ema200"][j]),
                "macd_label": str(pack["macd_label"][j]),
                "macd_hist": float(pack["macd_hist"][j]),
                "cross": str(pack["cross"][j]),
                "bb_pct": float(pack["bb_pct"][j]),
                "bb_signal": str(pack["bb_signal"][j]),
                "stoch_k": float(pack["stoch_k"][j]),
                "stoch_signal": str(pack["stoch_signal"][j]),
                "adx": float(pack["adx"][j]),
                "vol_ratio": float(pack["vol_ratio"][j]),
                "rsi_div": str(pack["rsi_div"][j]),
            }
        return snap

    trades = []
    pos = None

    for i in range(WARMUP_BARS_15M, len(df15)):
        if pos is not None:
            # Exit checks on this bar, stop BEFORE target (pessimistic)
            high, low = highs[i], lows[i]
            exit_level, reason = None, None
            if action == "buy":
                if low <= pos["sl"]:
                    exit_level, reason = pos["sl"], "stop_loss"
                elif high >= pos["tp"]:
                    exit_level, reason = pos["tp"], "take_profit"
            else:
                if high >= pos["sl"]:
                    exit_level, reason = pos["sl"], "stop_loss"
                elif low <= pos["tp"]:
                    exit_level, reason = pos["tp"], "take_profit"

            held_hours_now = (times[i] - pos["opened"]).total_seconds() / 3600
            if exit_level is None and max_hold_hours and held_hours_now >= max_hold_hours:
                exit_level, reason = opens[i], "flash_time_stop"

            if exit_level is not None:
                fill = costs.exit_fill_price(exit_level, action, reason)
                gross = (fill - pos["entry"]) * pos["size"] if action == "buy" \
                    else (pos["entry"] - fill) * pos["size"]
                exit_fee = costs.taker_fee(fill * pos["size"])
                held_hours = held_hours_now
                funding = pos["notional"] * costs.FUNDING_RATE_8H * int(held_hours // 8)
                if action == "sell":
                    funding = -funding
                net = gross - pos["entry_fee"] - exit_fee - funding
                trades.append({
                    "symbol": symbol,
                    "action": action,
                    "entry": round(pos["entry"], 6),
                    "exit": round(fill, 6),
                    "reason": reason,
                    "net": round(net, 4),
                    "r_multiple": round(net / risk_amount, 3),
                    "opened": str(pos["opened"]),
                    "closed": str(times[i]),
                })
                pos = None
            continue

        # No position: signal on the close of bar i-1 → enter at open of bar i
        price_signal = closes[i - 1]
        snap = snapshot_at(i - 1)
        if not snap:
            continue
        matched, _ = rules.strategy_matches(strategy, price_signal, snap)
        if not matched:
            continue

        j1 = idx_1h[i - 1]
        atr = atr1[j1] if j1 >= 14 and np.isfinite(atr1[j1]) else price_signal * 0.01
        entry = costs.entry_fill_price(opens[i], action)
        sl_dist = entry * sl_pct / 100 if sl_pct else atr * ATR_SL_MULT
        tp_dist = entry * tp_pct / 100 if tp_pct else atr * ATR_TP_MULT
        if sl_dist <= 0 or tp_dist <= 0:
            continue
        size = risk_amount / sl_dist
        pos = {
            "entry": entry,
            "size": size,
            "notional": size * entry,
            "entry_fee": costs.taker_fee(size * entry),
            "sl": entry - sl_dist if action == "buy" else entry + sl_dist,
            "tp": entry + tp_dist if action == "buy" else entry - tp_dist,
            "opened": times[i],
        }

    return trades


def aggregate_report(all_trades: list[dict], days: int, symbols: list[str]) -> dict:
    trades = sorted(all_trades, key=lambda t: t["closed"])
    nets = [t["net"] for t in trades]
    wins = [n for n in nets if n > 0]
    losses = [n for n in nets if n <= 0]

    equity = np.cumsum(nets) if nets else np.array([0.0])
    peak = np.maximum.accumulate(np.concatenate([[0.0], equity]))
    drawdown = float((peak[1:] - equity).max()) if nets else 0.0

    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = round(gross_win / gross_loss, 2) if gross_loss > 0 \
        else (999.0 if gross_win > 0 else 0.0)

    per_symbol = {}
    for t in trades:
        s = per_symbol.setdefault(t["symbol"], {"trades": 0, "net": 0.0})
        s["trades"] += 1
        s["net"] = round(s["net"] + t["net"], 2)

    report = {
        "days": days,
        "symbols": symbols,
        "trades": len(trades),
        "wins": len(wins),
        "losses": len(losses),
        "win_rate": round(len(wins) / len(trades) * 100, 1) if trades else 0.0,
        "profit_factor": profit_factor,
        "net_pnl": round(sum(nets), 2),
        "expectancy_r": round(float(np.mean([t["r_multiple"] for t in trades])), 3) if trades else 0.0,
        "max_drawdown": round(drawdown, 2),
        "risk_per_trade": ACCOUNT * RISK_PCT,
        "per_symbol": per_symbol,
        "simulated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    report["passed"] = bool(len(trades) >= GATE_MIN_TRADES
                            and profit_factor >= GATE_MIN_PF)
    return report


def split_walk_forward(df15: pd.DataFrame, train_days: int = WF_TRAIN_DAYS,
                       test_days: int = WF_TEST_DAYS):
    """Hard temporal split: train = first `train_days` from the fetched
    window, test = the following `test_days` (out-of-sample). None if
    either half is too short to warm up and trade on — a symbol simply
    doesn't get a walk-forward verdict rather than a misleading one."""
    if df15 is None or len(df15) == 0:
        return None
    start = df15.index[0]
    train_cutoff = start + timedelta(days=train_days)
    test_cutoff = train_cutoff + timedelta(days=test_days)

    train = df15[df15.index < train_cutoff]
    test = df15[(df15.index >= train_cutoff) & (df15.index < test_cutoff)]

    if len(train) < WARMUP_BARS_15M + 10 or len(test) < WARMUP_BARS_15M + 10:
        return None
    return train, test


class FlashBacktester:
    """Fetches history and runs a strategy through simulate_symbol per symbol."""

    def __init__(self, data_manager):
        self.dm = data_manager

    def run(self, strategy: dict, symbols: list[str], days: int = 90) -> dict | None:
        all_trades = []
        tested = []
        for symbol in symbols:
            df15 = self.dm.fetch_ohlcv_history(symbol, '15m', days)
            if df15 is None:
                logger.warning(f"[Backtest] No history for {symbol} — skipped")
                continue
            tested.append(symbol)
            trades = simulate_symbol(symbol, df15, strategy)
            all_trades.extend(trades)
            logger.info(f"[Backtest] {symbol}: {len(trades)} trades")
        if not tested:
            return None
        return aggregate_report(all_trades, days, tested)

    def run_walk_forward(self, strategy: dict, symbols: list[str],
                         days: int = WF_TRAIN_DAYS + WF_TEST_DAYS) -> dict | None:
        """Fetch once per symbol, split train/test, run simulate_symbol on
        each half independently. `passed` here is NOT aggregate_report's own
        field (that uses GATE_MIN_TRADES=20, wrong for a 10-trade test
        gate) — it's recomputed from WF_GATE_* against the test window."""
        train_trades, test_trades = [], []
        tested = []
        for symbol in symbols:
            df15 = self.dm.fetch_ohlcv_history(symbol, '15m', days)
            if df15 is None:
                logger.warning(f"[WalkForward] No history for {symbol} — skipped")
                continue
            split = split_walk_forward(df15)
            if split is None:
                logger.warning(f"[WalkForward] {symbol}: window too short for a clean split — skipped")
                continue
            train_df, test_df = split
            tested.append(symbol)
            train_trades.extend(simulate_symbol(symbol, train_df, strategy))
            test_trades.extend(simulate_symbol(symbol, test_df, strategy))

        if not tested:
            return None

        train_report = aggregate_report(train_trades, WF_TRAIN_DAYS, tested)
        test_report = aggregate_report(test_trades, WF_TEST_DAYS, tested)
        passed = bool(
            test_report["trades"] >= WF_GATE_TEST_MIN_TRADES
            and test_report["profit_factor"] >= WF_GATE_TEST_MIN_PF
            and train_report["profit_factor"] >= WF_GATE_TRAIN_MIN_PF
        )
        logger.info(f"[WalkForward] train PF {train_report['profit_factor']} "
                   f"({train_report['trades']} trades) | test PF {test_report['profit_factor']} "
                   f"({test_report['trades']} trades) | passed={passed}")
        return {"train": train_report, "test": test_report, "passed": passed, "symbols": tested}
