"""Live-equivalent portfolio backtest for Strategy B.

Why this exists: `scripts/backtest_b.py` simulated every symbol on its own
private clock, so it could hold 25 positions at once and never had to choose
between two simultaneous signals.  Live does the opposite — ChiefTrader's
`_has_open_strategy_position` denies a Strategy B entry while ANY Strategy B
position is open, so the desk runs exactly ONE trade at a time and the
ranking is what decides which candidate gets it.  Numbers produced by the
per-symbol engine are therefore not comparable to live at all.

What this engine reproduces (each item is a live code path, referenced):

  clock         one 15m timeline shared by all pairs; each closed bar is one
                scan cycle, so at most B_MAX_NEW_TRADES_PER_SCAN=1 new trade
                per bar (ScannerAgent._execute_ranked_candidates)
  signals       utils.strategy_b.evaluate_symbol — the same function the live
                scanner calls, on CLOSED candles only; 1h/4h are resampled
                from 15m and a bar only sees higher-timeframe candles that had
                fully closed by its own close (no lookahead)
  btc context   BTC 4h market regime blocks LONGs when BEARISH, BTC 15m
                benchmark participation feeds the trigger
                (ScannerAgent._refresh_strategy_b_market_context /
                _apply_strategy_b_profitability_rules)
  expectancy    model EV blended with the per-symbol empirical expectancy once
                8+ closed trades exist on that symbol, then compared against
                B_MIN_EXPECTANCY_R (_apply_strategy_b_profitability_rules)
  ranking       candidates sorted by execution quality; the order-flow term
                cannot be replayed from candles, so the candle-side score is
                renormalised: (0.25*level + 0.35*trigger) / 0.60.  Identical
                for baseline and candidate, so it never favours one variant
  slots         one open Strategy B position globally
                (ChiefTraderAgent._has_open_strategy_position), plus the
                RiskManager portfolio guards (max 3 open, max 2 same
                direction, one position per symbol)
  risk gate     RiskManagerAgent.analyze reproduced for the fixed_grid path:
                fixed-grid validation, the cost guard (round-trip fees +
                entry slippage may not exceed 15% of R — this alone rejects
                every stop tighter than ~1.07% of price), auto-leverage, the
                margin-mode cluster-risk cap (0.10*leverage*stop_pct <= 0.02,
                balance cancels out) and the liquidation-beyond-stop check
  cooldowns     60 min global strategy pause and 24 h per-symbol pause after
                any stop-like close (ScannerAgent._pause_strategy_after_stop /
                _pause_symbol_after_stop)
  fills         a signal on the close of bar N enters at the OPEN of bar N+1
                with entry slippage, and that SAME bar's high/low can already
                stop it out or fill a target
  intrabar      pessimistic: stop is checked before any target, and the
                profit-lock ladder only uses the PREVIOUS bar's MFE (live
                trails intrabar, so this is strictly worse)
  exits         TP1 40% partial then fee-aware breakeven (the higher of the
                fee-aware BE stop and the ladder lock at MFE>=1R), TP2 60%,
                profit-lock ladder, B_EXPIRY_HOURS market close before TP1
                (ScannerAgent._manage_fixed_grid / _check_time_stop)
  costs         taker 0.055%/side, slippage 0.05% entry / 0.10% stop / 0.02%
                TP / 0.05% expiry-at-market, funding 0.01% per 8 h (longs pay)
  sizing        P&L is booked at a FIXED $100 risk per trade — no compounding,
                so the result measures the rules, not the sizing.  The live
                margin sizing is still applied inside the risk gate above,
                where it decides IF a trade is allowed

Not simulated (stated, never silently ignored):
  - order flow / Raven and the AI gatekeeper: no book history exists.  Both
    variants are compared on the candle side only.
  - the desk loss guard (4 stop-like losses in a row pauses the desk until a
    human resumes) — the resume time is a human decision; --desk-guard-hours
    switches on an approximation.
  - the 3%/day drawdown breaker — --daily-stop-r approximates it in R space.

Usage:
    python scripts/backtest_portfolio.py --days 180 --folds 5 --label candidate
    STRATEGY_B_PATH=/path/to/baseline_strategy_b.py \
        python scripts/backtest_portfolio.py --label baseline
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import os
import pickle
import sys
import time
from datetime import timezone
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.b_exit_sim import (  # noqa: E402
    DEFAULT_COSTS, RISK_USD, SLIP_ENTRY, STOP_LIKE, TAKER_FEE, CostModel,
    simulate_exit,
)

# ── live portfolio limits ──
MAX_OPEN_POSITIONS = 3        # RiskManagerAgent.MAX_OPEN_POSITIONS
MAX_SAME_DIRECTION = 2        # RiskManagerAgent.MAX_SAME_DIRECTION
MAX_STRATEGY_POSITIONS = 1    # ChiefTrader._has_open_strategy_position
MAX_NEW_TRADES_PER_CYCLE = 1  # B_MAX_NEW_TRADES_PER_SCAN
STRATEGY_COOLDOWN_MIN = 60.0  # STRATEGY_STOP_LOSS_COOLDOWN_MIN
SYMBOL_COOLDOWN_HOURS = 24.0  # SYMBOL_STOP_LOSS_COOLDOWN_HOURS

# ── risk-manager constants (agents/risk_manager.py) ──
MAX_LEVERAGE = 10.0
VOL_LEVERAGE_BUDGET = 0.08
MARGIN_PER_TRADE = 0.10       # MARGIN_PER_TRADE_PCT=10
MAX_CLUSTER_RISK = 0.02       # MAX_CLUSTER_RISK_PCT=2
MAX_COST_FRACTION_OF_R = 0.15
MAINT_MARGIN_RATE = 0.005

WARMUP_DAYS = 45              # full 250-bar 4h window before the first bar
BARS_WINDOW = 250
BENCHMARK_SYMBOL = "BTC/USDT"

UNIVERSE = [s.strip() for s in os.getenv("BT_UNIVERSE", "").split(",") if s.strip()] or [
    "LINK/USDT", "OP/USDT", "ATOM/USDT", "AVAX/USDT", "FIL/USDT",
    "UNI/USDT", "LTC/USDT", "XRP/USDT", "NEAR/USDT", "AAVE/USDT",
    "ADA/USDT", "APT/USDT", "XLM/USDT", "INJ/USDT", "ARB/USDT",
    "ONDO/USDT", "KAS/USDT", "SOL/USDT", "DOT/USDT", "APE/USDT",
    "SUI/USDT", "BNB/USDT", "ETC/USDT", "ALGO/USDT", "ICP/USDT",
]

CACHE_DIR = Path(os.getenv("BT_CACHE_DIR", str(ROOT / ".bt_cache")))


# ────────────────────────── data ──────────────────────────
def load_strategy_module():
    path = os.getenv("STRATEGY_B_PATH")
    if not path:
        from utils import strategy_b
        return strategy_b
    spec = importlib.util.spec_from_file_location("strategy_b_bt", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fetch_symbol(symbol: str, days: int) -> pd.DataFrame | None:
    """Read-only in workers: scripts/prefetch_bt_data.py fills the cache."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"{symbol.replace('/', '_')}_{days}d_15m.pkl"
    if cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    from utils.data_manager import DataManager
    dm = DataManager(exchange_id=os.getenv("BT_EXCHANGE", "bybit"))
    df = dm.fetch_ohlcv_history(symbol, "15m", days)
    if df is not None:
        with open(cache, "wb") as fh:
            pickle.dump(df, fh)
    return df


def resample_htf(df15: pd.DataFrame, minutes: int) -> pd.DataFrame:
    return df15.resample(f"{minutes}min").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum",
    }).dropna()


def closed_idx_map(df15: pd.DataFrame, htf: pd.DataFrame, minutes: int) -> np.ndarray:
    """Index of the last HTF candle fully closed at each 15m bar's close."""
    close_15 = (df15.index + pd.Timedelta(minutes=15)).values
    close_htf = (htf.index + pd.Timedelta(minutes=minutes)).values
    return np.searchsorted(close_htf, close_15, side="right") - 1


def rules_fingerprint(module) -> str:
    """Hash of the rule file + every B_* env override actually in force, so a
    cached signal set can never be reused across different rules."""
    src = Path(module.__file__).read_bytes()
    env = json.dumps(
        {k: v for k, v in sorted(os.environ.items()) if k.startswith("B_")},
        sort_keys=True,
    ).encode()
    return hashlib.sha256(src + env).hexdigest()[:16]


# ─────────────────── stage 1: per-bar signals ───────────────────
def precompute_symbol(args) -> tuple[str, list[dict]]:
    """Every bar where evaluate_symbol returns a candidate, plus the features
    the portfolio stage needs.  Portfolio state never feeds back into this
    (live scans every symbol every cycle regardless of open positions), so it
    is safe to compute once and cache."""
    symbol, days, module_path, fingerprint, start_ts = args
    if module_path:
        os.environ["STRATEGY_B_PATH"] = module_path
    sb = load_strategy_module()

    cache = CACHE_DIR / f"sig2_{fingerprint}_{symbol.replace('/', '_')}_{days}d.pkl"
    if cache.exists():
        with open(cache, "rb") as fh:
            return symbol, pickle.load(fh)

    df15 = fetch_symbol(symbol, days)
    btc15 = fetch_symbol(BENCHMARK_SYMBOL, days)
    if df15 is None or len(df15) < 500:
        return symbol, {"accepted": [], "rejected": []}

    h1 = resample_htf(df15, 60)
    h4 = resample_htf(df15, 240)
    idx1 = closed_idx_map(df15, h1, 60)
    idx4 = closed_idx_map(df15, h4, 240)

    # BTC context, exactly as the live scanner builds it once per cycle
    btc_h4 = resample_htf(btc15, 240) if btc15 is not None else None
    idx_btc15 = closed_idx_map(df15, btc15, 15) if btc15 is not None else None
    idx_btc4h = closed_idx_map(df15, btc_h4, 240) if btc_h4 is not None else None

    closes = df15["close"].to_numpy()
    times = df15.index
    signals: list[dict] = []
    rejects: list[dict] = []
    # the deployed v5 file predates the context out-param; a baseline run
    # simply produces no shadow rows rather than crashing
    supports_context = "context" in inspect.signature(sb.evaluate_symbol).parameters

    regime_cache: dict[int, str] = {}
    for j in range(len(df15)):
        t = times[j]
        if start_ts is not None and t < start_ts:
            continue
        j1, j4 = idx1[j], idx4[j]
        if j1 < 30 or j4 < 30:
            continue

        benchmark = None
        if idx_btc15 is not None and idx_btc15[j] >= 2:
            k = idx_btc15[j]
            b = btc15.iloc[k - 1: k + 1]
            start_o = float(b["open"].iloc[0])
            if start_o > 0:
                benchmark = round(
                    (float(b["close"].iloc[-1]) - start_o) / start_o * 100, 4
                )

        btc_regime = "UNKNOWN"
        if btc_h4 is not None and idx_btc4h is not None and idx_btc4h[j] >= 51:
            k4 = int(idx_btc4h[j])
            if k4 not in regime_cache:
                regime_cache[k4] = sb.market_regime_4h(
                    btc_h4.iloc[max(0, k4 + 1 - BARS_WINDOW): k4 + 1]
                )
            btc_regime = regime_cache[k4]

        d15 = df15.iloc[max(0, j + 1 - BARS_WINDOW): j + 1]
        d1 = h1.iloc[max(0, j1 + 1 - BARS_WINDOW): j1 + 1]
        d4 = h4.iloc[max(0, j4 + 1 - BARS_WINDOW): j4 + 1]
        price = float(closes[j])

        ctx: dict = {}
        kwargs = {"context": ctx} if supports_context else {}
        decision, reason = sb.evaluate_symbol(
            symbol=symbol, df_1h=d1, df_4h=d4, price=price,
            df_15m=d15, benchmark_return_pct=benchmark, **kwargs,
        )
        if decision is None:
            # Rejected candidates that already had a direction and a level are
            # shadow material: they carry the entry/stop/TP they WOULD have
            # traded, so accepted and rejected can be scored the same way.
            if ctx.get("hypothetical_levels") and ctx.get("stage") in (
                "structure_ok", "trigger_ok"
            ):
                rejects.append({
                    "symbol": symbol, "bar": j, "ts": t, "price": price,
                    "direction": ctx["direction"], "level": ctx["level"],
                    "level_type": ctx["level_type"], "atr_1h": ctx["atr_1h"],
                    "reason": reason, "stage": ctx["stage"],
                    "trigger_score": round(
                        float((ctx.get("trigger_15m") or {}).get("score") or 0.0), 4),
                    "trigger_reason": (ctx.get("trigger_15m") or {}).get("reason"),
                    "level_quality": round(
                        float((ctx.get("level_quality") or {}).get("score") or 0.0), 4),
                    "btc_regime": btc_regime,
                    "range_pos": ctx.get("range_pos"),
                    "dist_pct": ctx.get("dist_pct"),
                    "trend_4h": ctx.get("trend_4h"),
                    "features": {
                        "trigger_15m": ctx.get("trigger_15m") or {},
                        "obstacle_map": ctx.get("obstacle_map") or {},
                        "opposing_level": ctx.get("opposing_level") or {},
                        "benchmark_return_pct": benchmark,
                    },
                })
            continue

        # ScannerAgent._apply_strategy_b_profitability_rules — the BTC regime
        # gate and the regime-aware model EV (the empirical blend needs the
        # running trade history and is applied in the portfolio stage).
        direction = decision["direction"]
        if direction == "LONG" and btc_regime == "BEARISH":
            rejects.append({
                "symbol": symbol, "bar": j, "ts": t, "price": price,
                "direction": direction, "level": float(decision["level"]),
                "level_type": decision["level_type"],
                "atr_1h": float(decision.get("atr_1h") or 0.0),
                "reason": "strategy_b_btc_bearish_blocks_long",
                "stage": "accepted",
                "trigger_score": round(
                    float((decision.get("trigger_15m") or {}).get("score") or 0.0), 4),
                "trigger_reason": (decision.get("trigger_15m") or {}).get("reason"),
                "level_quality": round(
                    float((decision.get("level_quality") or {}).get("score") or 0.0), 4),
                "btc_regime": btc_regime,
                "range_pos": decision.get("range_pos"),
                "dist_pct": decision.get("dist_pct"),
                "trend_4h": decision.get("trend_4h"),
                "features": {
                    "trigger_15m": decision.get("trigger_15m") or {},
                    "obstacle_map": decision.get("obstacle_map") or {},
                    "opposing_level": decision.get("opposing_level") or {},
                    "benchmark_return_pct": benchmark,
                },
            })
            continue
        quality_score = float((decision.get("level_quality") or {}).get("score") or 0.5)
        model_ev = sb.expected_value_r(
            quality_score, market_regime=btc_regime, direction=direction,
        )

        trigger = decision.get("trigger_15m") or {}
        obstacle = decision.get("obstacle_map") or {}
        opposing = decision.get("opposing_level") or {}
        signals.append({
            "symbol": symbol,
            "bar": j,
            "ts": t,
            "price": price,
            "direction": direction,
            "action": decision["action"],
            "stop_price": float(decision["stop_price"]),
            "stop_pct": float(decision["stop_pct"]),
            "tp_grid": [
                {"price": float(g["price"]), "fraction": float(g["fraction"])}
                for g in decision["tp_grid"]
            ],
            "level": float(decision["level"]),
            "level_type": decision["level_type"],
            "atr_1h": float(decision.get("atr_1h") or 0.0),
            "level_quality": round(quality_score, 4),
            "trigger_score": round(float(trigger.get("score") or 0.0), 4),
            "model_ev_r": round(float(model_ev), 4),
            "btc_regime": btc_regime,
            "range_pos": decision.get("range_pos"),
            "dist_pct": decision.get("dist_pct"),
            "trend_4h": decision.get("trend_4h"),
            # full feature payload for post-hoc analysis / shadow comparison
            "features": {
                "trigger_15m": trigger,
                "obstacle_map": obstacle,
                "opposing_level": opposing,
                "benchmark_return_pct": benchmark,
            },
        })

    out = {"accepted": signals, "rejected": rejects}
    with open(cache, "wb") as fh:
        pickle.dump(out, fh)
    return symbol, out


# ─────────────────── live risk gate ───────────────────
def auto_leverage(price: float, sl_distance: float, atr_ratio: float) -> float:
    liq_safe = 1.0 / (2.0 * sl_distance / price + MAINT_MARGIN_RATE)
    vol_cap = VOL_LEVERAGE_BUDGET / max(atr_ratio, 1e-9)
    return max(1.0, round(min(MAX_LEVERAGE, liq_safe, vol_cap), 1))


def risk_gate(sig: dict, open_positions: list[dict]) -> str | None:
    """Reproduce RiskManagerAgent.analyze for the fixed_grid path.
    Returns a denial reason, or None when approved."""
    price = sig["price"]
    stop = sig["stop_price"]
    action = sig["action"]
    grid = sig["tp_grid"]

    # _validate_fixed_grid
    if len(grid) not in (2, 3):
        return "fixed_grid requires 2 or 3 take-profit levels"
    if abs(sum(g["fraction"] for g in grid) - 1.0) > 1e-6:
        return "fixed_grid fractions must sum to 1.0"
    prices = [g["price"] for g in grid]
    if action == "buy":
        if stop >= price:
            return "structural stop above entry"
        if any(tp <= price for tp in prices) or prices != sorted(prices):
            return "fixed_grid buy targets invalid"
    else:
        if stop <= price:
            return "structural stop below entry"
        if any(tp >= price for tp in prices) or prices != sorted(prices, reverse=True):
            return "fixed_grid sell targets invalid"

    if any(p["symbol"] == sig["symbol"] for p in open_positions):
        return "already holding position on symbol"
    if len(open_positions) >= MAX_OPEN_POSITIONS:
        return "max open positions reached"
    if sum(1 for p in open_positions if p["action"] == action) >= MAX_SAME_DIRECTION:
        return "max same-direction positions"

    sl_distance = abs(price - stop)
    if sl_distance <= 0:
        return "invalid stop distance"

    # cost guard: round-trip taker + entry slippage vs one R
    cost_pct = 2 * TAKER_FEE + SLIP_ENTRY
    if cost_pct * price / sl_distance > MAX_COST_FRACTION_OF_R:
        return "costs exceed 15% of risk (stop too tight)"

    atr = sig["atr_1h"] if sig["atr_1h"] > 0 else price * 0.01
    atr_ratio = atr / price
    leverage = auto_leverage(price, sl_distance, atr_ratio)

    # margin-mode sizing -> cluster risk cap.  balance cancels:
    #   actual_risk/balance = MARGIN_PER_TRADE * leverage * (sl_distance/price)
    # Only alt-vs-alt matters here; Strategy B never runs two positions.
    cluster_risk_frac = sum(p["risk_frac"] for p in open_positions)
    risk_frac = MARGIN_PER_TRADE * leverage * (sl_distance / price)
    if cluster_risk_frac + risk_frac > MAX_CLUSTER_RISK + 1e-12:
        return "cluster risk cap exceeded"

    # liquidation must sit strictly beyond the stop
    move = max(1.0 / max(leverage, 1.0) - MAINT_MARGIN_RATE, MAINT_MARGIN_RATE)
    liq = price * (1 - move) if action == "buy" else price * (1 + move)
    if action == "buy" and liq >= stop:
        return "liquidation before stop"
    if action == "sell" and liq <= stop:
        return "liquidation before stop"

    sig["_leverage"] = leverage
    sig["_risk_frac"] = risk_frac
    sig["_liq"] = liq
    return None


# ─────────────────── stage 2: portfolio simulation ───────────────────
class Portfolio:
    """Live desk state: one Strategy B slot, cooldowns, per-symbol history."""

    def __init__(self, sb, cfg: dict, costs: CostModel):
        self.sb = sb
        self.cfg = cfg
        self.costs = costs
        self.busy_until = None
        self.open_positions: list[dict] = []
        self.trades: list[dict] = []
        self.rejections: list[dict] = []
        self.strategy_cooldown_until = None
        self.symbol_cooldown: dict[str, pd.Timestamp] = {}
        self.symbol_history: dict[str, list[float]] = {}
        self.next_id = 1
        self.day_r: dict[str, float] = {}
        self.desk_paused_until = None
        self.loss_streak = 0

    def blocked_reason(self, sig: dict, t) -> str | None:
        if self.desk_paused_until is not None and t < self.desk_paused_until:
            return "desk_loss_guard"
        if self.strategy_cooldown_until is not None and t < self.strategy_cooldown_until:
            return "strategy_stop_loss_cooldown"
        until = self.symbol_cooldown.get(sig["symbol"])
        if until is not None and t < until:
            return "symbol_stop_loss_cooldown"
        if len(self.open_positions) >= MAX_STRATEGY_POSITIONS:
            return "strategy already has an open position"
        limit = self.cfg["daily_stop_r"]
        if limit and self.day_r.get(t.strftime("%Y-%m-%d"), 0.0) <= -limit:
            return "daily_drawdown_guard"
        # ScannerAgent._apply_strategy_b_profitability_rules: the model EV is
        # blended with this symbol's own realised expectancy once 8 trades
        # exist, and the blend can pull a candidate under B_MIN_EXPECTANCY_R.
        hist = self.symbol_history.get(sig["symbol"], [])
        ev = sig["model_ev_r"]
        if len(hist) >= self.cfg["empirical_min_trades"]:
            w = len(hist) / (len(hist) + 20.0)
            ev = (1.0 - w) * ev + w * (sum(hist) / len(hist))
        if ev < self.sb.MIN_EXPECTANCY_R:
            return "strategy_b_expectancy_below_min"
        if sig["level_quality"] < self.cfg["min_level"]:
            return "level_quality_below_floor"
        if sig["trigger_score"] < self.cfg["min_trigger"]:
            return "trigger_score_below_floor"
        return risk_gate(sig, self.open_positions)

    def enter(self, sig: dict, t, sym_bars: dict, idx: int) -> bool:
        """Resolve the whole trade at once.  Positions never interact except
        through the slot and the cooldowns, so a one-shot exit is exact — and
        it guarantees the shadow replay runs the identical engine."""
        res = simulate_exit(
            self.sb, sig["direction"], float(sym_bars["open"][idx]), sig["level"],
            sig["atr_1h"], sym_bars["high"], sym_bars["low"], sym_bars["close"],
            sym_bars["open"], sym_bars["times"], idx, costs=self.costs,
        )
        if res is None:
            return False
        trade = {
            "id": self.next_id,
            "symbol": sig["symbol"],
            "direction": sig["direction"],
            "leverage": sig.get("_leverage"),
            "signal_ts": sig["ts"].isoformat(),
            "signal_price": sig["price"],
            "level": sig["level"],
            "level_type": sig["level_type"],
            "level_quality": sig["level_quality"],
            "trigger_score": sig["trigger_score"],
            "rank_score": sig["rank_score"],
            "model_ev_r": sig["model_ev_r"],
            "btc_regime": sig["btc_regime"],
            "range_pos": sig["range_pos"],
            "dist_pct": sig["dist_pct"],
            "trend_4h": sig["trend_4h"],
            "atr_1h": sig["atr_1h"],
            "features": sig["features"],
        }
        for k, v in res.items():
            if k == "close_idx":
                continue
            trade[k] = v.isoformat() if isinstance(v, pd.Timestamp) else v
        self.next_id += 1
        self.trades.append(trade)

        closed_at = res["closed"]
        self.busy_until = closed_at
        r = trade["r"]
        self.symbol_history.setdefault(sig["symbol"], []).append(r)
        day = closed_at.strftime("%Y-%m-%d")
        self.day_r[day] = self.day_r.get(day, 0.0) + r
        if res["reason"] in STOP_LIKE:
            self.strategy_cooldown_until = closed_at + pd.Timedelta(
                minutes=STRATEGY_COOLDOWN_MIN)
            self.symbol_cooldown[sig["symbol"]] = closed_at + pd.Timedelta(
                hours=SYMBOL_COOLDOWN_HOURS)
        self.loss_streak = self.loss_streak + 1 if trade["net"] <= 0 else 0
        guard_h = self.cfg["desk_guard_hours"]
        if guard_h and self.loss_streak >= 4:
            self.desk_paused_until = closed_at + pd.Timedelta(hours=guard_h)
            self.loss_streak = 0
        return True

    def release_slot(self, t) -> None:
        if self.busy_until is not None and t > self.busy_until:
            self.busy_until = None
            self.open_positions = []


def simulate(signals_by_symbol: dict, bars: dict, timeline, sb, cfg: dict,
             costs: CostModel = DEFAULT_COSTS) -> Portfolio:
    """One clock, all pairs.  Entries use the PREVIOUS bar's close signal and
    fill at this bar's open; that same bar can already stop them out."""
    pf = Portfolio(sb, cfg, costs)

    by_ts: dict = {}
    for payload in signals_by_symbol.values():
        for s in payload["accepted"]:
            s["rank_score"] = round(
                (0.25 * s["level_quality"] + 0.35 * s["trigger_score"]) / 0.60, 4)
            by_ts.setdefault(s["ts"], []).append(s)

    prev_t = None
    for t in timeline:
        pf.release_slot(t)
        if prev_t is not None and pf.busy_until is None:
            candidates = sorted(
                by_ts.get(prev_t, []), key=lambda s: s["rank_score"], reverse=True)
            opened = 0
            for sig in candidates:
                if opened >= MAX_NEW_TRADES_PER_CYCLE:
                    sig.setdefault("outcome", "ranked_not_selected")
                    continue
                sym_bars = bars.get(sig["symbol"])
                idx = sym_bars["index"].get(t) if sym_bars else None
                if idx is None:
                    sig.setdefault("outcome", "no_bar")
                    continue
                reason = pf.blocked_reason(sig, t)
                if reason is not None:
                    sig.setdefault("outcome", "blocked")
                    sig.setdefault("block_reason", reason)
                    pf.rejections.append({
                        "ts": t.isoformat(), "symbol": sig["symbol"],
                        "direction": sig["direction"], "reason": reason,
                        "rank_score": sig["rank_score"],
                        "level_quality": sig["level_quality"],
                        "trigger_score": sig["trigger_score"],
                    })
                    continue
                pf.open_positions = [{
                    "symbol": sig["symbol"], "action": sig["action"],
                    "risk_frac": sig.get("_risk_frac", 0.0),
                }]
                if not pf.enter(sig, t, sym_bars, idx):
                    pf.open_positions = []
                    sig.setdefault("outcome", "blocked")
                    sig.setdefault("block_reason", "fresh_levels_invalid")
                    continue
                sig["outcome"] = "traded"
                opened += 1
        prev_t = t
    return pf


# ─────────────────── reporting ───────────────────
def stats(trades: list[dict], label: str, days: float | None = None) -> dict:
    nets = [t["net"] for t in trades]
    rs = [t["r"] for t in trades]
    wins = [n for n in nets if n > 0]
    losses = [n for n in nets if n <= 0]
    gross_win, gross_loss = sum(wins), abs(sum(losses))
    pf = (round(gross_win / gross_loss, 3) if gross_loss
          else (999.0 if gross_win else 0.0))
    equity, peak, max_dd = 0.0, 0.0, 0.0
    for r in rs:
        equity += r
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)
    return {
        "label": label,
        "trades": len(trades),
        "wins": len(wins),
        "win_rate": round(len(wins) / len(trades) * 100, 1) if trades else 0.0,
        "profit_factor": pf,
        "net_pnl": round(sum(nets), 2),
        "expectancy_r": round(float(np.mean(rs)), 4) if rs else 0.0,
        "total_r": round(float(np.sum(rs)), 3) if rs else 0.0,
        "max_drawdown_r": round(max_dd, 3),
        "avg_win_r": round(float(np.mean([r for r in rs if r > 0])), 4) if wins else 0.0,
        "avg_loss_r": round(float(np.mean([r for r in rs if r <= 0])), 4) if losses else 0.0,
        "trades_per_day": round(len(trades) / days, 3) if days else None,
        "reasons": {
            r: sum(1 for t in trades if t["reason"] == r)
            for r in sorted({t["reason"] for t in trades})
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=180)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--label", default="candidate")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", default=None)
    ap.add_argument("--cost-multiplier", type=float, default=1.0,
                    help="scale every fee and slippage (stress test)")
    ap.add_argument("--min-level", type=float,
                    default=float(os.getenv("B_MIN_LEVEL_SCORE", "0.0")),
                    help="candle-side floor on level quality before ranking")
    ap.add_argument("--min-trigger", type=float,
                    default=float(os.getenv("B_MIN_TRIGGER_SCORE", "0.0")),
                    help="candle-side floor on the 15m trigger before ranking")
    ap.add_argument("--daily-stop-r", type=float, default=0.0,
                    help="approximate the 3%%/day breaker in R (0 = off)")
    ap.add_argument("--desk-guard-hours", type=float, default=0.0,
                    help="pause N hours after 4 losses in a row (0 = off)")
    ap.add_argument("--empirical-min-trades", type=int, default=8)
    args = ap.parse_args()

    costs = (CostModel.scaled(args.cost_multiplier)
             if args.cost_multiplier != 1.0 else DEFAULT_COSTS)

    fetch_days = args.days + WARMUP_DAYS
    module_path = os.getenv("STRATEGY_B_PATH")
    sb = load_strategy_module()
    fingerprint = rules_fingerprint(sb)
    print(f"rules fingerprint: {fingerprint}", flush=True)

    btc = fetch_symbol(BENCHMARK_SYMBOL, fetch_days)
    if btc is None:
        print("no benchmark data — run scripts/prefetch_bt_data.py first")
        return 2
    end = btc.index[-1]
    start = end - pd.Timedelta(days=args.days)

    # ── stage 1 ──
    t0 = time.time()
    tasks = [(sym, fetch_days, module_path, fingerprint, start) for sym in UNIVERSE]
    if args.jobs > 1:
        with Pool(args.jobs) as pool:
            results = pool.map(precompute_symbol, tasks)
    else:
        results = [precompute_symbol(t) for t in tasks]
    signals_by_symbol = {sym: payload for sym, payload in results}
    n_signals = sum(len(v["accepted"]) for v in signals_by_symbol.values())
    n_rejects = sum(len(v["rejected"]) for v in signals_by_symbol.values())
    print(f"stage1: {n_signals} accepted / {n_rejects} rejected candidates "
          f"in {time.time() - t0:.0f}s", flush=True)

    # ── bars on one clock ──
    bars: dict[str, dict] = {}
    all_times: set = set()
    for sym in UNIVERSE:
        df = fetch_symbol(sym, fetch_days)
        if df is None:
            continue
        df = df[df.index >= start - pd.Timedelta(minutes=15)]
        bars[sym] = {
            "index": {ts: i for i, ts in enumerate(df.index)},
            "times": df.index,
            "open": df["open"].to_numpy(),
            "high": df["high"].to_numpy(),
            "low": df["low"].to_numpy(),
            "close": df["close"].to_numpy(),
        }
        all_times.update(df.index)
    timeline = pd.DatetimeIndex(sorted(all_times))
    timeline = timeline[timeline >= start]

    cfg = {
        "min_level": args.min_level,
        "min_trigger": args.min_trigger,
        "daily_stop_r": args.daily_stop_r,
        "desk_guard_hours": args.desk_guard_hours,
        "empirical_min_trades": args.empirical_min_trades,
    }
    t0 = time.time()
    pf = simulate(signals_by_symbol, bars, timeline, sb, cfg, costs)
    print(f"stage2: {len(pf.trades)} trades in {time.time() - t0:.0f}s", flush=True)

    trades = sorted(pf.trades, key=lambda t: t["opened"])
    closed = [t for t in trades if not t["open_at_end"]]

    fold_len = pd.Timedelta(days=args.days / args.folds)
    folds = []
    for k in range(args.folds):
        lo = start + k * fold_len
        hi = start + (k + 1) * fold_len
        ft = [t for t in closed if lo <= pd.Timestamp(t["opened"]) < hi]
        folds.append({
            "fold": k + 1, "from": str(lo), "to": str(hi),
            **stats(ft, f"fold{k + 1}", days=args.days / args.folds),
        })

    result = {
        "label": args.label,
        "rules_fingerprint": fingerprint,
        "days": args.days,
        "start": str(start),
        "end": str(end),
        "universe": UNIVERSE,
        "config": {
            **cfg,
            "cost_multiplier": args.cost_multiplier,
            "max_strategy_positions": MAX_STRATEGY_POSITIONS,
            "risk_usd": RISK_USD,
        },
        "raw_signals": n_signals,
        "raw_rejected_candidates": n_rejects,
        "total": stats(closed, args.label, days=args.days),
        "total_incl_open_at_end": stats(trades, args.label + "+open", days=args.days),
        "open_at_end": [t for t in trades if t["open_at_end"]],
        "folds": folds,
        "folds_non_negative": sum(1 for f in folds if f["total_r"] >= 0),
        "rejection_reasons": {
            r: sum(1 for x in pf.rejections if x["reason"] == r)
            for r in sorted({x["reason"] for x in pf.rejections})
        },
    }

    out = args.out or str(ROOT / f"bt_{args.label}.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump({**result, "all_trades": trades, "rejections": pf.rejections},
                  fh, indent=1, ensure_ascii=False, default=str)
    print(json.dumps(
        {k: v for k, v in result.items()
         if k not in ("universe", "open_at_end")},
        indent=1, ensure_ascii=False, default=str))
    print(f"\nwritten: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
