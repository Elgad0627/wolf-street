"""Compact AI-readable market brief for trade validation.

The brief is deliberately descriptive, not authoritative: it gives an LLM the
same structured situation the deterministic desk sees, while execution rights
remain in Strategy B, RiskManager, and the trader agents.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any


TIMEFRAMES = ("4h", "1h", "15m")


def _num(value: Any, digits: int = 6) -> float | int | None:
    try:
        if value is None:
            return None
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    if out.is_integer():
        return int(out)
    return round(out, digits)


def _text(value: Any, limit: int = 240) -> str | None:
    if value is None:
        return None
    out = str(value).strip()
    return out[:limit] if out else None


def _drop_none(row: dict) -> dict:
    return {k: v for k, v in row.items() if v is not None and v != [] and v != {}}


def _compact_trade(trade: dict | None) -> dict:
    trade = trade or {}
    return _drop_none({
        "id": trade.get("id"),
        "symbol": trade.get("symbol"),
        "action": trade.get("action"),
        "source": trade.get("source"),
        "playbook": trade.get("playbook"),
        "status": trade.get("status"),
        "entry_price": _num(trade.get("entry_price")),
        "sl": _num(trade.get("sl")),
        "tp": _num(trade.get("tp")),
        "margin": _num(trade.get("margin"), 4),
        "risk_amount": _num(trade.get("risk_amount"), 4),
        "pnl": _num(trade.get("pnl"), 4),
        "close_reason": trade.get("close_reason"),
        "mood_at_entry": trade.get("mood_at_entry"),
    })


def _compact_headlines(headlines: list | None, limit: int = 5) -> list[dict]:
    out = []
    for item in (headlines or [])[:limit]:
        if isinstance(item, dict):
            title = _text(item.get("title"), 180)
            if title:
                out.append(_drop_none({
                    "title": title,
                    "sentiment": _num(item.get("sentiment"), 4),
                }))
        else:
            title = _text(item, 180)
            if title:
                out.append({"title": title})
    return out


def _timeframe_context(chart: dict | None, indicators: dict | None) -> dict:
    chart = chart or {}
    indicators = indicators or {}
    out = {}
    for tf in TIMEFRAMES:
        c = chart.get(tf) or {}
        i = indicators.get(tf) or {}
        macd = i.get("macd") or {}
        boll = i.get("bollinger") or {}
        stoch = i.get("stochastic") or {}
        out[tf] = _drop_none({
            "trend": c.get("trend"),
            "chart_score": _num(c.get("score"), 4),
            "price": _num(c.get("price")),
            "support": _num(c.get("support")),
            "resistance": _num(c.get("resistance")),
            "sr_position": _num(c.get("sr_position"), 4),
            "volume_ratio": _num(c.get("volume_ratio"), 4),
            "breakout": c.get("breakout"),
            "rsi": _num(i.get("rsi"), 2),
            "rsi_signal": i.get("rsi_signal"),
            "rsi_divergence": i.get("rsi_divergence"),
            "macd_signal": macd.get("signal_label"),
            "macd_histogram": _num(macd.get("histogram"), 6),
            "bollinger_signal": boll.get("signal"),
            "bollinger_pct_b": _num(boll.get("pct_b"), 4),
            "bollinger_width": _num(boll.get("width"), 4),
            "stochastic_k": _num(stoch.get("k"), 2),
            "stochastic_signal": stoch.get("signal"),
            "atr": _num(i.get("atr"), 8),
        })
    return out


def _liquidity_context(liquidity: dict | None) -> dict:
    liquidity = liquidity or {}
    highs = liquidity.get("swing_highs") or []
    lows = liquidity.get("swing_lows") or []
    return _drop_none({
        "nearest_recent_swing_highs": highs[-3:],
        "nearest_recent_swing_lows": lows[-3:],
        "equal_high_zone": liquidity.get("equal_high_zone"),
        "equal_low_zone": liquidity.get("equal_low_zone"),
    })


def _risk_context(risk_preview: dict | None) -> dict:
    risk_preview = risk_preview or {}
    return _drop_none({
        "status": risk_preview.get("status"),
        "reason": risk_preview.get("reason"),
        "leverage": _num(risk_preview.get("leverage"), 2),
        "position_size": _num(risk_preview.get("position_size"), 8),
        "position_value": _num(risk_preview.get("position_value"), 4),
        "margin": _num(risk_preview.get("margin"), 4),
        "risk_amount": _num(risk_preview.get("risk_amount"), 4),
        "rr_ratio": _num(risk_preview.get("rr_ratio"), 4),
        "stop_loss": _num(risk_preview.get("stop_loss")),
        "take_profit": _num(risk_preview.get("take_profit")),
        "tp1": _num(risk_preview.get("tp1")),
        "tp2": _num(risk_preview.get("tp2")),
        "tp3": _num(risk_preview.get("tp3")),
        "liq_price": _num(risk_preview.get("liq_price")),
        "cluster": risk_preview.get("cluster"),
    })


def _orderflow_context(orderflow: dict | None) -> dict:
    orderflow = orderflow or {}
    metrics = orderflow.get("metrics") or {}
    return _drop_none({
        "verdict": orderflow.get("verdict"),
        "score": _num(orderflow.get("score"), 4),
        "confidence_delta": _num(orderflow.get("confidence_delta"), 4),
        "confidence_before": _num(orderflow.get("confidence_before"), 4),
        "confidence_after": _num(orderflow.get("confidence_after"), 4),
        "reason": orderflow.get("reason"),
        "spread_pct": _num(metrics.get("spread_pct"), 4),
        "bid_depth_usdt": _num(metrics.get("bid_depth_usdt"), 2),
        "ask_depth_usdt": _num(metrics.get("ask_depth_usdt"), 2),
        "book_imbalance": _num(metrics.get("book_imbalance"), 4),
        "trade_flow": _num(metrics.get("trade_flow"), 4),
    })


def _candidate_context(candidate: dict | None) -> dict:
    candidate = candidate or {}
    return _drop_none({
        "symbol": candidate.get("symbol"),
        "action": candidate.get("action"),
        "direction": candidate.get("direction"),
        "source": candidate.get("source"),
        "playbook": candidate.get("playbook"),
        "exit_model": candidate.get("exit_model"),
        "confidence": _num(candidate.get("confidence"), 4),
        "score": _num(candidate.get("score"), 4),
        "trend_4h": candidate.get("trend_4h"),
        "confirmed_4h": candidate.get("confirmed_4h"),
        "level": _num(candidate.get("level")),
        "level_type": candidate.get("level_type"),
        "dist_pct": _num(candidate.get("dist_pct"), 4),
        "range_pos": _num(candidate.get("range_pos"), 4),
        "stop_price": _num(candidate.get("stop_price")),
        "stop_pct": _num(candidate.get("stop_pct"), 4),
        "tp_grid": candidate.get("tp_grid"),
        "raven_orderflow": _orderflow_context(candidate.get("raven_orderflow")),
    })


def build_market_brief(*, candidate: dict, state: dict | None,
                       risk_preview: dict | None = None,
                       news_report: dict | None = None,
                       news_headlines: list | None = None,
                       chart: dict | None = None,
                       indicators: dict | None = None,
                       liquidity: dict | None = None) -> dict:
    """Return a bounded JSON snapshot for LLM trade validation."""
    state = state or {}
    closed_tail = state.get("closed_trades", [])[-8:]
    open_positions = state.get("open_positions", [])
    balance = _num(state.get("balance"), 4)
    equity = None
    if balance is not None:
        unrealized = sum(_num(p.get("pnl"), 4) or 0 for p in open_positions if isinstance(p, dict))
        equity = round(float(balance) + unrealized, 4)

    news_report = news_report or {}
    return _drop_none({
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "purpose": "Help AI veto only clearly bad Strategy B candidates; AI cannot open trades or edit order parameters.",
        "allowed_ai_outputs": ["ALLOW", "VETO", "WAIT"],
        "account": _drop_none({
            "live_trading": state.get("live_trading"),
            "balance": balance,
            "equity_estimate": equity,
            "open_position_count": len(open_positions),
            "win_rate": _num(state.get("win_rate"), 2),
            "total_pnl": _num(state.get("total_pnl"), 4),
        }),
        "candidate": _candidate_context(candidate),
        "risk": _risk_context(risk_preview),
        "market_context": _timeframe_context(chart, indicators),
        "liquidity": _liquidity_context(liquidity),
        "news": _drop_none({
            "available": news_report.get("available"),
            "sentiment": _num(news_report.get("sentiment", news_report.get("score")), 4),
            "impact": news_report.get("impact"),
            "top_headline": _text(news_report.get("top_headline"), 220),
            "headlines": _compact_headlines(news_headlines),
        }),
        "portfolio": _drop_none({
            "open_positions": [_compact_trade(p) for p in open_positions[:5] if isinstance(p, dict)],
            "recent_closed_trades": [_compact_trade(t) for t in closed_tail if isinstance(t, dict)],
            "desk_loss_guard": state.get("desk_loss_guard", {}),
        }),
        "memory": _drop_none({
            "strategy_version": state.get("strategy_version"),
            "playbook_stats": state.get("playbook_stats"),
            "market_decision": state.get("market_decision"),
        }),
    })
