"""Single AI veto filter for Strategy B.

The gatekeeper is deliberately asymmetric: it can only veto a candidate that
the deterministic Strategy B engine already produced. If OpenRouter, a model,
or JSON validation fails, the trade passes through (fail-open).
"""
import json
import os
from datetime import datetime, timezone

from loguru import logger


VERDICTS = {"ALLOW", "VETO", "WAIT"}


def _clamp(value, lo: float = 0.0, hi: float = 1.0) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return lo
    return max(lo, min(hi, v))


def _short_text(value, limit: int = 360) -> str:
    return str(value or "").strip()[:limit]


def _validate_gatekeeper_response(parsed) -> dict | None:
    if not isinstance(parsed, dict):
        return None
    verdict = str(parsed.get("verdict", "ALLOW")).upper()
    if verdict in {"APPROVE", "APPROVE_TRADE", "PASS", "OK"}:
        verdict = "ALLOW"
    if verdict in {"REJECT", "REJECT_TRADE", "BLOCK", "DENY"}:
        verdict = "VETO"
    if verdict not in VERDICTS:
        verdict = "ALLOW"
    flags = parsed.get("risk_flags", [])
    if not isinstance(flags, list):
        flags = []
    return {
        "verdict": verdict,
        "confidence": round(_clamp(parsed.get("confidence"), 0.0, 1.0), 3),
        "reason": _short_text(parsed.get("reason")),
        "risk_flags": [_short_text(flag, 120) for flag in flags[:6]],
    }


class GatekeeperAgent:
    def __init__(self, llm_client):
        self.llm = llm_client
        self.enabled = os.getenv("GATEKEEPER_ENABLED", "1") == "1"
        self.min_veto_confidence = float(os.getenv("GATEKEEPER_MIN_VETO_CONFIDENCE", "0.65"))
        self.max_models = int(os.getenv("GATEKEEPER_MAX_MODELS", "2"))

    def health(self) -> dict:
        return {
            "enabled": self.enabled and bool(self.llm and self.llm.enabled),
            "mode": "veto_only_fail_open",
            "min_veto_confidence": self.min_veto_confidence,
            "max_models": self.max_models,
        }

    async def allow(self, candidate: dict, context: dict | None = None) -> dict:
        if not self.enabled:
            return self._allow("gatekeeper_disabled", fail_open=True)
        context = context or {}
        sanity = self._build_sanity_check(candidate, context)
        hard_veto = self._hard_veto(candidate, sanity)
        if hard_veto:
            logger.info(f"[Gatekeeper] HARD VETO {candidate.get('symbol')} "
                        f"{candidate.get('action')} reason={hard_veto}")
            return {
                "allowed": False,
                "decision": "VETO",
                "fail_open": False,
                "confidence": 1.0,
                "reason": hard_veto,
                "risk_flags": [hard_veto],
                "sanity_check": sanity,
            }

        if not self.llm or not getattr(self.llm, "enabled", False):
            return self._allow("llm_unavailable_fail_open", fail_open=True)
        if not hasattr(self.llm, "call_json"):
            return self._allow("llm_contract_missing_fail_open", fail_open=True)

        system = (
            "You are a single AI veto filter for a crypto futures Strategy B candidate. "
            "The deterministic strategy already checked: 1H swing-level bounce, fresh touch, "
            "rejection candle, 4H level confirmation, and 4H trend alignment. You cannot "
            "open trades, change direction, change leverage, or edit prices. You may only "
            "veto obviously bad entries. Treat market_brief as your main tool: it is the "
            "desk's compact, structured snapshot of candidate, risk, multi-timeframe market "
            "context, liquidity, news, portfolio, recent trades, and current guard rails. "
            "Before answering, quickly verify: "
            "1) candidate direction matches Strategy B's 4H trend claim; "
            "2) 4H/1H/15m chart context is not clearly opposite to the trade; "
            "3) news is not strongly adverse to the trade; "
            "4) risk, open positions, recent closed trades, and desk loss guard do not show "
            "an obvious reason to skip. Neutral or unavailable news is NOT a veto. "
            "Strongly bullish news is adverse to SHORT; strongly bearish news is adverse to LONG. "
            "VETO only for a clear bad idea: stale news shock, clear fakeout, late entry into "
            "liquidity, broken structure, abnormal volatility, or contradictory market context. "
            "If unsure or news is neutral, ALLOW. Output ONLY JSON with keys: verdict(ALLOW|VETO|WAIT), "
            "confidence(0..1), reason, risk_flags(array)."
        )
        llm_context = {
            "market_brief": context.get("market_brief") or {},
            "news_report": context.get("news_report") or {},
            "risk_preview": context.get("risk_preview") or {},
            "desk_loss_guard": context.get("desk_loss_guard") or {},
        }
        user = json.dumps({
            "now_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "candidate": candidate,
            "sanity_check": sanity,
            "context": llm_context,
        }, ensure_ascii=False)

        try:
            response = await self.llm.call_json(
                task="strategy_b_gatekeeper",
                system=system,
                user=user,
                schema_validator=_validate_gatekeeper_response,
                tier="capable",
                max_models=self.max_models,
            )
        except Exception as e:
            logger.warning(f"[Gatekeeper] fail-open after LLM error: {e}")
            return self._allow("llm_exception_fail_open", fail_open=True)

        if not response:
            return self._allow("no_valid_ai_response_fail_open", fail_open=True)

        if (response["verdict"] == "VETO"
                and response["confidence"] >= self.min_veto_confidence):
            logger.info(f"[Gatekeeper] VETO {candidate.get('symbol')} "
                        f"{candidate.get('action')} conf={response['confidence']} "
                        f"reason={response['reason']}")
            return {
                "allowed": False,
                "decision": "VETO",
                "fail_open": False,
                "confidence": response["confidence"],
                "reason": response["reason"] or "ai_veto",
                "risk_flags": response["risk_flags"],
                "sanity_check": sanity,
            }

        reason = response["reason"] or f"ai_{response['verdict'].lower()}"
        logger.info(f"[Gatekeeper] ALLOW {candidate.get('symbol')} "
                    f"{candidate.get('action')} conf={response['confidence']} "
                    f"reason={reason}")
        return self._allow(reason, confidence=response["confidence"],
                           risk_flags=response["risk_flags"], sanity_check=sanity)

    def _allow(self, reason: str, fail_open: bool = False,
               confidence: float = 0.0, risk_flags: list | None = None,
               sanity_check: dict | None = None) -> dict:
        return {
            "allowed": True,
            "decision": "ALLOW",
            "fail_open": fail_open,
            "confidence": round(confidence, 3),
            "reason": reason,
            "risk_flags": risk_flags or [],
            "sanity_check": sanity_check or {},
        }

    def _build_sanity_check(self, candidate: dict, context: dict) -> dict:
        action = str(candidate.get("action") or "").lower()
        direction = "LONG" if action == "buy" else "SHORT" if action == "sell" else "HOLD"
        news = context.get("news_report") or {}
        news_score = _clamp(news.get("sentiment", news.get("score", 0.0)), -1.0, 1.0)
        news_impact = str(news.get("impact") or "unknown")
        if news_score > 0.15:
            news_bias = "bullish"
        elif news_score < -0.15:
            news_bias = "bearish"
        else:
            news_bias = "neutral"

        chart = context.get("chart") or {}
        chart_trends = {
            tf: {
                "trend": (chart.get(tf) or {}).get("trend"),
                "score": (chart.get(tf) or {}).get("score"),
            }
            for tf in ("4h", "1h", "15m")
        }
        opposite = []
        aligned = []
        for tf, row in chart_trends.items():
            trend = row.get("trend")
            if direction == "LONG":
                if trend == "bearish":
                    opposite.append(tf)
                elif trend == "bullish":
                    aligned.append(tf)
            elif direction == "SHORT":
                if trend == "bullish":
                    opposite.append(tf)
                elif trend == "bearish":
                    aligned.append(tf)

        trend_4h = str(candidate.get("trend_4h") or "").upper()
        strategy_alignment = (
            (direction == "LONG" and trend_4h == "UP")
            or (direction == "SHORT" and trend_4h == "DOWN")
        )
        news_adverse = (
            (direction == "LONG" and news_bias == "bearish" and news_score <= -0.3)
            or (direction == "SHORT" and news_bias == "bullish" and news_score >= 0.3)
        )
        return {
            "direction": direction,
            "strategy_4h_trend": trend_4h,
            "strategy_alignment": strategy_alignment,
            "chart_trends": chart_trends,
            "aligned_timeframes": aligned,
            "opposite_timeframes": opposite,
            "news_available": bool(news.get("available", False)),
            "news_score": round(news_score, 4),
            "news_impact": news_impact,
            "news_bias": news_bias,
            "news_adverse": news_adverse,
            "top_headline": _short_text(news.get("top_headline"), 180),
        }

    def _hard_veto(self, candidate: dict, sanity: dict) -> str | None:
        direction = sanity.get("direction")
        if direction not in {"LONG", "SHORT"}:
            return "invalid_trade_direction"
        if not sanity.get("strategy_alignment"):
            return "strategy_b_direction_not_aligned_with_4h_trend"
        if sanity.get("news_adverse"):
            return (
                f"strong_adverse_news_for_{direction.lower()}: "
                f"{sanity.get('news_impact')} {sanity.get('top_headline')}"
            )
        opposite = sanity.get("opposite_timeframes") or []
        aligned = sanity.get("aligned_timeframes") or []
        if (os.getenv("GATEKEEPER_VETO_UNCONFIRMED_4H_OPPOSITION", "1") == "1"
                and "4h" in opposite and not aligned):
            return f"chart_context_strongly_against_{direction.lower()}_{','.join(opposite)}"
        return None
