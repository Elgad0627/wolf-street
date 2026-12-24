import asyncio
import os
from datetime import datetime
from contextlib import asynccontextmanager

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from loguru import logger
from pydantic import BaseModel
import uvicorn

from utils.data_manager import DataManager, SYMBOLS
from utils.store import Store, DB_PATH
from utils.strategy_rules import parse_strategy_text
from utils.backtester import FlashBacktester, GATE_MIN_TRADES, GATE_MIN_PF
from utils.stats import playbook_stats
from utils.loss_streak import diagnose_recent_losses
from utils.strategy_version import (
    current_strategy_version,
    ensure_strategy_version_state,
    versioned_trades,
)
from utils.mood import build_fear_greed
from utils.crowd_chatter import CrowdChatter
from utils.llm_client import OpenRouterClient
from utils.bybit_executor import BybitExecutor
from utils.ai_pipeline import fallback_market_decision
from agents.chart_watcher    import ChartWatcherAgent
from agents.indicator_analyst import IndicatorAnalystAgent
from agents.news_analyst     import NewsAnalystAgent
from agents.risk_manager     import RiskManagerAgent
from agents.chief_trader     import ChiefTradingAgent
from agents.live_trader      import LiveTradingAgent
from agents.playbook_engine  import PlaybookEngine
from agents.gatekeeper       import GatekeeperAgent
from agents.scanner          import ScannerAgent
from agents.position_manager import PositionManager
from agents.raven             import RavenAgent

# ──────────────────────────────────────────────
# Live trading mode -- one exchange per process (see plan: mellow-seeking-pearl)
# ──────────────────────────────────────────────
LIVE_TRADING = os.getenv("LIVE_TRADING", "0") == "1"
LIVE_SYMBOLS = [s.strip() for s in os.getenv("LIVE_SYMBOLS", "BTC/USDT,ETH/USDT").split(",") if s.strip()]
CONFIGURED_SYMBOLS = LIVE_SYMBOLS or SYMBOLS
EXCLUDED_SYMBOLS = {
    s.strip().upper()
    for s in os.getenv("EXCLUDED_SYMBOLS", "BTC/USDT,ETH/USDT").split(",")
    if s.strip()
}
ACTIVE_SYMBOLS = [
    s for s in CONFIGURED_SYMBOLS
    if s.upper() not in EXCLUDED_SYMBOLS
]

# ──────────────────────────────────────────────
# Global Application State
# ──────────────────────────────────────────────
STATE = {
    "system_status":  "starting",
    "scan_count":     0,
    "scan_progress":  {"current": "-", "index": 0, "total": len(ACTIVE_SYMBOLS)},
    "balance":        10000.0,
    "total_pnl":      0.0,
    "win_rate":       0.0,
    "live_trading":   LIVE_TRADING,
    "critical_alerts": [],
    "desk_loss_guard": {"active": False},
    "ai_council": {"enabled": False},
    "market_decision": fallback_market_decision(
        "startup_waiting_for_ai_market_analysis", ACTIVE_SYMBOLS, "WAIT"
    ),
    "ai_trade_validations": [],
    "market_data":    {s: {} for s in ACTIVE_SYMBOLS},
    "signals":        [],
    "open_positions": [],
    "closed_trades":  [],
    "news_report":    {},
    "logs":           [],
    "data_health":    {"mode": "live", "stale_symbols": [], "news_available": None, "news_source": None},
    "equity_curve":   [{"time": datetime.now().strftime("%H:%M"), "balance": 10000.0, "equity": 10000.0}],
    "strategy": {
        "status": "idle",
        "raw": "",
        "action": "buy",
        "conditions": [],
        "symbols": [],
        "expires_at": None,
        "max_positions": None,
        "requested_leverage": None,
        "stop_loss_pct": None,
        "take_profit_pct": None,
        "allowed_regimes": [],
        "max_hold_hours": None,
        "expected_r": None,
        "entry_note": None,
        "structural_stop_note": None,
        "invalidation_note": None,
        "edge_contract": {"missing": [], "complete": False},
        "message": "Flash is waiting for a strategy.",
        "updated_at": None,
        "last_checked": None,
        "last_match": None,
        "matched_symbols": [],
        "backtest": None,
        "parser": "flash-v3",
    },
}


class StrategyRequest(BaseModel):
    prompt: str

# ──────────────────────────────────────────────
# In-Memory Log Sink
# ──────────────────────────────────────────────
class InMemoryLogSink:
    def write(self, message):
        STATE["logs"].append(message.strip())
        if len(STATE["logs"]) > 200:
            STATE["logs"].pop(0)

log_sink = InMemoryLogSink()
logger.add(log_sink.write, format="{time:HH:mm:ss} | {level: <8} | {message}")
logger.add(
    "trading_bot.log",
    rotation=os.getenv("LOG_ROTATION", "100 MB"),
    retention=os.getenv("LOG_RETENTION", "14 days"),
    compression="zip",
)


# ──────────────────────────────────────────────
# Component Initialization
# ──────────────────────────────────────────────
# Live mode gets its own database file -- paper and live histories/balances
# never intermix, and a stale paper balance can never leak into a live decision.
store             = Store(path=(DB_PATH.parent / "wolfstreet_live.db") if LIVE_TRADING else DB_PATH)
live_market_exchange = os.getenv("LIVE_MARKET_DATA_EXCHANGE", "bybit")
data_manager      = DataManager(
    exchange_id=live_market_exchange if LIVE_TRADING else "binanceusdm"
)
chart_watcher     = ChartWatcherAgent()
indicator_analyst = IndicatorAnalystAgent()
news_analyst      = NewsAnalystAgent()
risk_manager      = RiskManagerAgent()
playbook_engine   = PlaybookEngine()
position_manager  = PositionManager()

bybit_executor = None
if LIVE_TRADING:
    bybit_executor = BybitExecutor()
    if not bybit_executor.enabled:
        raise SystemExit(
            "LIVE_TRADING=1 but BYBIT_API_KEY/BYBIT_API_SECRET are not set in .env -- "
            "refusing to start live without a working exchange connection."
        )
    chief_trader = LiveTradingAgent(risk_manager, store=store, bybit_executor=bybit_executor)
    logger.warning("=" * 60)
    logger.warning("*** LIVE TRADING ENABLED -- REAL MONEY ON BYBIT ***" if not bybit_executor.testnet
                    else "*** LIVE TRADING ENABLED -- BYBIT TESTNET ***")
    logger.warning(f"Symbols: {', '.join(LIVE_SYMBOLS)}")
    logger.warning("=" * 60)
else:
    chief_trader = ChiefTradingAgent(risk_manager, store=store)

# Isolated DataManager: backtests never share the exchange client / rate
# limiter with the live scanner (backtests run in asyncio.to_thread).
backtester        = FlashBacktester(DataManager())
llm_client        = OpenRouterClient(store=store)
raven             = RavenAgent(store=store, backtester=backtester, llm_client=llm_client,
                               symbols=ACTIVE_SYMBOLS,
                               orderflow_source=bybit_executor if LIVE_TRADING else None)
crowd_chatter     = CrowdChatter(store, ACTIVE_SYMBOLS)

# Gatekeeper gets its own PAID pinned-model client when a key is configured —
# free-model roulette was answering ~0% of veto calls (both live B trades
# passed as no_valid_ai_response_fail_open, 14.07). Falls back to the shared
# free client when unset. GLM "thinking" is disabled: the veto JSON is tiny
# and reasoning tokens would burn credit for nothing.
_gk_key = os.getenv("GATEKEEPER_LLM_API_KEY", "").strip()
if _gk_key:
    gatekeeper_llm = OpenRouterClient(
        store=store,
        api_key=_gk_key,
        base_url=os.getenv("GATEKEEPER_LLM_BASE_URL", "https://api.z.ai/api/paas/v4"),
        pinned_models=[m.strip() for m in
                       os.getenv("GATEKEEPER_LLM_MODELS", "glm-4.5-air").split(",") if m.strip()],
        extra_body={"thinking": {"type": "disabled"}},
        name="GatekeeperLLM",
    )
else:
    gatekeeper_llm = llm_client
gatekeeper        = GatekeeperAgent(gatekeeper_llm)

# ── Restore persisted state (account, trades, strategy, equity) ──
if not LIVE_TRADING:
    chief_trader.restore_account()
position_manager.open_positions   = store.load_trades("open")
position_manager.closed_positions = store.load_trades("closed")
if LIVE_TRADING:
    chief_trader.reconcile_zero_pnl_history(position_manager.closed_positions)
ensure_strategy_version_state(store, STATE)
STATE["strategy_version"] = current_strategy_version()

saved_strategy = store.get_meta("strategy")
if saved_strategy:
    STATE["strategy"] = saved_strategy
saved_council = store.get_meta("ai_council")
if saved_council:
    STATE["ai_council"] = saved_council
saved_market_decision = store.get_meta("market_decision")
if saved_market_decision:
    STATE["market_decision"] = saved_market_decision
saved_validations = store.get_meta("ai_trade_validations")
if saved_validations:
    STATE["ai_trade_validations"] = saved_validations[-20:]

saved_equity = store.load_equity_tail(120)
if saved_equity:
    STATE["equity_curve"] = saved_equity

STATE["balance"]        = chief_trader.balance
STATE["total_pnl"]      = chief_trader.total_pnl
STATE["open_positions"] = position_manager.open_positions
STATE["closed_trades"]  = position_manager.closed_positions
if position_manager.open_positions or position_manager.closed_positions:
    logger.info(f"Restored {len(position_manager.open_positions)} open / "
                f"{len(position_manager.closed_positions)} closed positions from store")

# ── Startup reconciliation (live only) ──────────────────────────
# The process (or the whole machine) can be off for a while between runs.
# Anything restored above as "open" may have actually closed for real in
# the meantime (its own SL/TP fired, or something external happened) --
# reconcile every restored position against real Bybit state right now,
# before the scanner's normal 60s cadence would first get to it, so a
# stale/closed position is never silently trusted and startup always
# logs plainly what it found. A stale local clock after a long power-off
# is the single most common cause of the FIRST reconnect attempt failing
# (Bybit rejects the request timestamp) -- resync proactively here rather
# than waiting to hit that error organically.
if LIVE_TRADING and position_manager.open_positions:
    logger.info(f"[Startup] Reconciling {len(position_manager.open_positions)} restored "
                f"position(s) against real Bybit state...")
    try:
        bybit_executor._ex.load_time_difference()
    except Exception as e:
        logger.warning(f"[Startup] Time sync failed (will retry reactively on first use): {e}")
    for pos in list(position_manager.open_positions):
        try:
            ticker = data_manager.fetch_ticker(pos["symbol"])
            price = ticker["last"] if ticker else pos.get("entry_price", 0)
            closed = chief_trader.sync_position(pos, price)
        except Exception as e:
            logger.error(f"[Startup] Reconciliation crashed for #{pos.get('id')} "
                        f"{pos.get('symbol')} -- will retry in the normal scan loop: {e}")
            continue
        if closed:
            position_manager.close_position(closed)
            logger.warning(f"[Startup] {closed['symbol']} #{closed['id']} was ALREADY CLOSED "
                          f"while offline -- reason: {closed.get('close_reason')}, "
                          f"PnL: ${closed.get('pnl', 0):.2f}")
        else:
            logger.info(f"[Startup] {pos['symbol']} #{pos['id']} still open -- "
                       f"SL: {'ok' if pos.get('sl_order_id') else 'MISSING'}, "
                       f"TP: {'ok' if pos.get('tp2_order_id') else 'MISSING'}")
    STATE["balance"]        = chief_trader.balance
    STATE["open_positions"] = position_manager.open_positions
    STATE["closed_trades"]  = position_manager.closed_positions

scanner = ScannerAgent(
    data_manager, chart_watcher, indicator_analyst,
    news_analyst, chief_trader, position_manager, STATE,
    playbook_engine=playbook_engine, news_classifier=llm_client,
    live_mode=LIVE_TRADING, symbols=ACTIVE_SYMBOLS, raven=raven,
    ai_council=None, gatekeeper=gatekeeper,
)

def open_positions_for_api() -> list[dict]:
    rows = []
    for pos in position_manager.open_positions:
        row = dict(pos)
        unrealized = float(row.get("unrealized_pnl", row.get("pnl", 0)) or 0)
        locked = float(row.get("locked_pnl", row.get("realized_partial", 0)) or 0)
        total = round(unrealized + locked, 4)
        row["unrealized_pnl"] = round(unrealized, 4)
        row["locked_pnl"] = round(locked, 4)
        row["total_position_pnl"] = total
        base = float(row.get("margin") or row.get("value") or 0)
        if base > 0:
            row["total_position_pnl_pct"] = round(total / base * 100, 2)
        rows.append(row)
    return rows

# ──────────────────────────────────────────────
# Equity Curve Tracker (runs every 60s)
# ──────────────────────────────────────────────
async def track_equity():
    while True:
        await asyncio.sleep(60)
        balance = STATE["balance"]
        unrealized = sum(p.get("pnl", 0) for p in position_manager.open_positions)
        equity = round(balance + unrealized, 4)
        ts = datetime.now().strftime("%H:%M")
        STATE["equity_curve"].append({"time": ts, "balance": balance, "equity": equity})
        if len(STATE["equity_curve"]) > 120:
            STATE["equity_curve"].pop(0)
        store.add_equity_point(ts, balance, equity)

# ──────────────────────────────────────────────
# Raven Research Cycle — checks for a new UTC day every 5 minutes, runs
# once when it rolls over. Never trades; only proposes for human approval.
# ──────────────────────────────────────────────
async def raven_daily_cycle():
    await asyncio.sleep(30)  # let the first scan populate market_data first
    while True:
        try:
            await raven.maybe_run_daily(STATE)
        except Exception as e:
            logger.error(f"[Raven] Daily cycle failed: {e}")
        await asyncio.sleep(300)


async def raven_orderflow_monitor():
    """Continuously rotate through live books without granting trade entry."""
    if not LIVE_TRADING or not raven.orderflow_source:
        return
    try:
        interval = float(os.getenv("ORDERFLOW_MONITOR_INTERVAL_SEC", "1.25"))
    except ValueError:
        interval = 1.25
    interval = max(0.75, interval)
    await asyncio.sleep(1)
    index = 0
    while True:
        symbol = ACTIVE_SYMBOLS[index % len(ACTIVE_SYMBOLS)]
        result = await asyncio.to_thread(raven.monitor_order_flow, symbol)
        STATE["orderflow_monitor"] = result
        index += 1
        await asyncio.sleep(interval)

# ──────────────────────────────────────────────
# Psyche's crowd chatter -- optional, daily data, display only. The source
# asks each coin once per UTC day; the hourly wake-up only retries failures.
# ──────────────────────────────────────────────
async def crowd_chatter_cycle():
    while True:
        try:
            STATE["crowd_chatter"] = await asyncio.to_thread(crowd_chatter.refresh)
        except Exception as e:
            logger.error(f"[CrowdChatter] Refresh failed: {e}")
        await asyncio.sleep(3600)

# ──────────────────────────────────────────────
# FastAPI Application
# ──────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 60)
    logger.info("ANTIGRAVITY MULTI-AGENT TRADING SYSTEM — STARTING")
    logger.info(f"Monitoring {len(ACTIVE_SYMBOLS)} symbols across 3 timeframes")
    logger.info("=" * 60)
    tasks = [
        asyncio.create_task(scanner.start()),
        asyncio.create_task(track_equity()),
        asyncio.create_task(raven_daily_cycle()),
        asyncio.create_task(raven_orderflow_monitor()),
        asyncio.create_task(crowd_chatter_cycle()),
    ]
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        logger.info("Shutting down...")

app = FastAPI(title="Multi-Agent Trading System", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="web/static"), name="static")

# ──────────────────────────────────────────────
# API Endpoints
# ──────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def dashboard():
    with open(os.path.join("web", "static", "index.html"), "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

@app.get("/api/state")
async def get_state():
    fear_greed = build_fear_greed(STATE)
    # Offloaded to a thread: in live mode, .balance is cached for 30s but a
    # cache miss triggers a real (possibly retrying) Bybit call -- /api/state
    # is polled every ~2.5s by the UI and must never block on that.
    STATE["balance"] = await asyncio.to_thread(lambda: chief_trader.balance)
    used_margin = sum(p.get("margin", 0) for p in position_manager.open_positions)
    unrealized = sum(p.get("pnl", 0) for p in position_manager.open_positions)
    api_open_positions = open_positions_for_api()
    current_closed = versioned_trades(STATE["closed_trades"])
    current_wins = sum(1 for t in current_closed if (t.get("pnl", 0) or 0) > 0)
    current_losses = sum(1 for t in current_closed if (t.get("pnl", 0) or 0) <= 0)
    current_total = current_wins + current_losses
    current_win_rate = (current_wins / current_total) if current_total else 0.5
    return {
        "data_health":    STATE["data_health"],
        "margin": {
            "used": round(used_margin, 2),
            "free": round(STATE["balance"] - used_margin, 2),
        },
        "equity":         round(STATE["balance"] + unrealized, 2),
        "system_status":  STATE["system_status"],
        "scan_count":     STATE["scan_count"],
        "scan_progress":  STATE["scan_progress"],
        "balance":        STATE["balance"],
        "total_pnl":      STATE["total_pnl"],
        "strategy_version": current_strategy_version(),
        "win_rate":       round(current_win_rate * 100, 1),
        "wins":           current_wins,
        "losses":         current_losses,
        "signals":        STATE["signals"],
        "market_data":    STATE["market_data"],
        "open_positions": api_open_positions,
        "closed_trades":  STATE["closed_trades"][-50:],  # last 50
        "news_report":    STATE["news_report"],
        "equity_curve":   STATE["equity_curve"],
        "logs":           STATE["logs"][-100:],
        "position_summary": position_manager.get_summary(),
        "playbook_stats": STATE.get("playbook_stats",
                                    playbook_stats(position_manager.closed_positions)),
        "loss_streak":    diagnose_recent_losses(STATE["closed_trades"]),
        "desk_loss_guard": store.get_meta("desk_loss_guard", {"active": False}),
        "symbols":        ACTIVE_SYMBOLS,
        "strategy":       STATE["strategy"],
        "fear_greed":     fear_greed,
        "crowd_chatter":  STATE.get("crowd_chatter"),
        "raven":          raven.snapshot(),
        "ai_council":     STATE.get("ai_council", {"enabled": False}),
        "market_decision": STATE.get("market_decision"),
        "ai_trade_validations": STATE.get("ai_trade_validations", [])[-20:],
        "live_trading":   LIVE_TRADING,
        "live_paused":    store.get_meta("live_trading_paused", False) if LIVE_TRADING else False,
        "critical_alerts": store.load_critical_alerts()[-20:],
    }

# backtester is constructed earlier, in the Component Initialization block


async def _backtest_and_gate(strategy: dict):
    """Run the 90-day backtest and grant or deny trading rights."""
    symbols = strategy.get("symbols") or SYMBOLS
    try:
        report = await asyncio.to_thread(backtester.run, strategy, symbols, 90)
    except Exception as e:
        logger.error(f"[Flash] Backtest crashed: {e}")
        report = None

    current = STATE.get("strategy", {})
    if current.get("updated_at") != strategy.get("updated_at"):
        logger.info("[Flash] Backtest result discarded: strategy was replaced meanwhile")
        return

    if report is None:
        strategy["status"] = "signals_only"
        strategy["message"] = ("Historical data is unavailable, so the strategy is running in "
                               "signals-only mode without placing trades.")
    else:
        strategy["backtest"] = report
        missing_contract = (strategy.get("edge_contract") or {}).get("missing") or []
        expected_r = strategy.get("expected_r")
        expected_r_miss = expected_r is not None and report.get("expectancy_r", 0) < expected_r
        if missing_contract:
            strategy["status"] = "signals_only"
            strategy["message"] = (
                f"Backtest: {report['trades']} trades, PF {report['profit_factor']}, "
                f"expected R {report.get('expectancy_r', 0)}. The strategy contract is incomplete "
                f"({', '.join(missing_contract)}), so it remains signals-only without placing trades.")
        elif expected_r_miss:
            strategy["status"] = "signals_only"
            strategy["message"] = (
                f"Gate not passed: the strategy requires expected R ≥{expected_r}, "
                f"but the backtest returned {report.get('expectancy_r', 0)}R. "
                "The strategy remains signals-only without placing trades.")
        elif report["passed"]:
            strategy["status"] = "active"
            strategy["message"] = (
                f"Gate passed: {report['trades']} trades over {report['days']} days, "
                f"PF {report['profit_factor']}, net ${report['net_pnl']}, "
                f"DD ${report['max_drawdown']}. The strategy is active.")
        else:
            strategy["status"] = "signals_only"
            strategy["message"] = (
                f"Gate not passed ({report['trades']} trades, PF {report['profit_factor']}; "
                f"requires ≥{GATE_MIN_TRADES} trades and PF ≥{GATE_MIN_PF}). "
                f"The strategy remains signals-only without placing trades.")
    STATE["strategy"] = strategy
    store.set_meta("strategy", strategy)
    logger.info(f"[Flash] Gate verdict: {strategy['status']} — {strategy['message']}")


@app.post("/api/strategy")
async def set_strategy(req: StrategyRequest):
    strategy = parse_strategy_text(req.prompt)
    if not strategy["conditions"]:
        STATE["strategy"] = strategy
        store.set_meta("strategy", strategy)
        logger.warning("[Flash] Strategy saved as draft: no executable conditions found")
        return strategy

    strategy["status"] = "backtesting"
    strategy["message"] = "Flash is backtesting the strategy on 90 days of history with full costs..."
    STATE["strategy"] = strategy
    store.set_meta("strategy", strategy)
    logger.info(f"[Flash] Strategy parsed ({len(strategy['conditions'])} rule(s)) — backtest started")
    asyncio.create_task(_backtest_and_gate(strategy))
    return strategy


@app.get("/api/journal")
async def get_journal(symbol: str | None = None, limit: int = 100):
    """Decision journal: why the desk did (or did not) act, per symbol."""
    return {"entries": store.load_journal(symbol.replace("-", "/") if symbol else None,
                                          min(limit, 500))}

@app.get("/api/raven")
async def get_raven():
    """Raven's latest research: coin/playbook profiles, loss patterns, drift,
    and the proposal queue awaiting human approval."""
    return raven.snapshot()

class RavenDecisionRequest(BaseModel):
    action: str  # "approve" | "reject"

@app.post("/api/raven/proposals/{proposal_id}/decide")
async def decide_raven_proposal(proposal_id: int, req: RavenDecisionRequest):
    result = await raven.decide_proposal(proposal_id, req.action)
    if result is None:
        return {"error": "Proposal not found or invalid action"}
    return result

@app.post("/api/raven/run_now")
async def run_raven_now():
    """Manual trigger for the daily cycle (testing / impatience)."""
    await raven.maybe_run_daily(STATE, force=True)
    return raven.snapshot()

class LivePauseRequest(BaseModel):
    paused: bool

@app.post("/api/live/pause")
async def set_live_pause(req: LivePauseRequest):
    """Kill switch: blocks new live entries only. SL management, TP1
    detection, and manual close all keep running while paused, so any
    existing position stays protected."""
    store.set_meta("live_trading_paused", req.paused)
    logger.warning(f"[LiveTrader] Live trading {'PAUSED' if req.paused else 'RESUMED'} via kill switch")
    return {"live_trading": LIVE_TRADING, "paused": req.paused}

class LossGuardResumeRequest(BaseModel):
    resume: bool = True

@app.post("/api/loss-guard/resume")
async def resume_loss_guard(req: LossGuardResumeRequest):
    guard = store.get_meta("desk_loss_guard", {"active": False}) or {"active": False}
    if not req.resume:
        return {"desk_loss_guard": guard}
    guard["active"] = False
    guard["resolved_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    store.set_meta("desk_loss_guard", guard)
    store.set_meta("playbook_demotions", {})
    if LIVE_TRADING:
        store.set_meta("live_trading_paused", bool(guard.get("previous_live_paused", False)))
    store.add_critical_alert("Raven guard was manually resumed: new entries are allowed again.")
    STATE["desk_loss_guard"] = guard
    STATE["playbook_demotions"] = {}
    logger.warning("[Raven] Desk loss guard manually resumed")
    return {"desk_loss_guard": guard, "live_paused": store.get_meta("live_trading_paused", False)}

@app.get("/api/symbol/{symbol:path}")
async def get_symbol_data(symbol: str):
    """Detailed data for a single symbol (for chart popup)."""
    sym = symbol.replace("-", "/")
    return STATE["market_data"].get(sym, {"error": "Not found"})

@app.post("/api/close/{position_id}")
async def close_position_manually(position_id: int):
    """Manually close an open position at market price."""
    pos = next((p for p in position_manager.open_positions if p["id"] == position_id), None)
    if not pos:
        return {"error": "Position not found"}
    symbol = pos["symbol"]
    ticker = data_manager.fetch_ticker(symbol)
    if ticker is None or ticker.get("last", 0) <= 0:
        return {"error": f"No current price is available for {symbol}; close was rejected. Try again later."}
    price  = ticker["last"]
    # Offloaded to a thread: in live mode this places a real order on Bybit
    # and must not block the event loop (freezing /api/state and every
    # other open position's monitoring) for the request's duration.
    closed = await asyncio.to_thread(chief_trader.close_position, pos, price, "manual_close")
    if closed is None:
        return {"error": "The exchange did not confirm the close; the position remains open. Check critical alerts."}
    position_manager.close_position(closed)
    STATE["balance"] = chief_trader.balance
    STATE["closed_trades"] = position_manager.closed_positions
    STATE["open_positions"] = position_manager.open_positions
    return {"status": "closed", "pnl": closed.get("pnl", 0)}

if __name__ == "__main__":
    web_host = os.getenv("WEB_HOST", "127.0.0.1").strip() or "127.0.0.1"
    try:
        web_port = int(os.getenv("WEB_PORT", "8000"))
    except ValueError:
        web_port = 8000
    uvicorn.run(app, host=web_host, port=web_port, reload=False)
