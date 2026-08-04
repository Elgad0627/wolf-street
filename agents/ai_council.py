"""AI Council — several OpenRouter models debate the current market.

The council is advisory and defensive:
- it never opens a trade;
- it never sets leverage or prices;
- it may recommend stand-down or veto a conflicting entry when enabled;
- every model must answer strict JSON, then a deterministic reducer builds
  one consensus for the rest of the bot.
"""
import json
import os
import asyncio
from collections import Counter
from datetime import datetime, timezone

from loguru import logger
from utils.ai_pipeline import market_allows_action, market_decision_from_consensus


PERSONAS = [
    ("macro_news", "Macro/news trader: weigh headlines, liquidity mood, regulatory and ETF flows."),
    ("technical", "Technical analyst: focus on 4h/1h/15m structure, trend, range, fakeout risk."),
    ("risk", "Risk manager: focus on stop clusters, panic/euphoria, whether today is a no-trade day."),
    ("contrarian", "Contrarian trader: challenge consensus, look for traps, crowded direction and squeeze risk."),
    ("strategist", "Strategy selector: choose the safest playbook family for today, or stand down."),
]

BIAS_MAP = {
    "bull": "bullish", "bullish": "bullish", "long": "bullish", "buy": "bullish",
    "bear": "bearish", "bearish": "bearish", "short": "bearish", "sell": "bearish",
    "neutral": "neutral", "flat": "neutral", "range": "neutral",
    "risk_off": "risk_off", "stand_down": "risk_off", "no_trade": "risk_off",
}
PLAYBOOKS = {"trend_pullback", "breakout", "range_fade", "flash_strategy", "none"}
PERMISSIONS = {"normal", "cautious", "stand_down"}
VERDICTS = {"APPROVE_TRADE", "REJECT_TRADE", "WAIT", "NEED_MORE_CONFIRMATION"}
DIRECTIONS = {"buy", "sell", "hold"}
MARKET_MODES = {"ONLY_LONG", "ONLY_SHORT", "NO_TRADE", "WAIT"}


def _clamp(value, lo: float, hi: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return lo
    return max(lo, min(hi, v))


def _short_text(value, limit: int = 240) -> str:
    text = str(value or "").strip()
    return text[:limit]


def _validate_vote(parsed) -> dict | None:
    if not isinstance(parsed, dict):
        return None
    bias = BIAS_MAP.get(str(parsed.get("market_bias", "neutral")).lower(), "neutral")
    playbook = str(parsed.get("preferred_playbook", "none")).lower()
    if playbook not in PLAYBOOKS:
        playbook = "none"
    permission = str(parsed.get("trade_permission", "cautious")).lower()
    if permission not in PERMISSIONS:
        permission = "cautious"
    market_mode = str(parsed.get("market_mode", "")).upper()
    if market_mode not in MARKET_MODES:
        market_mode = ""
    avoid = parsed.get("avoid_conditions", [])
    if not isinstance(avoid, list):
        avoid = []
    return {
        "persona": _short_text(parsed.get("persona"), 40),
        "market_bias": bias,
        "confidence": round(_clamp(parsed.get("confidence", 0.0), 0.0, 1.0), 3),
        "news_score": round(_clamp(parsed.get("news_score", 0.0), -1.0, 1.0), 3),
        "trade_permission": permission,
        "market_mode": market_mode,
        "preferred_playbook": playbook,
        "thesis": _short_text(parsed.get("thesis"), 360),
        "invalidation": _short_text(parsed.get("invalidation"), 240),
        "avoid_conditions": [_short_text(x, 120) for x in avoid[:5]],
    }


def _validate_trade_vote(parsed) -> dict | None:
    if not isinstance(parsed, dict):
        return None
    verdict = str(parsed.get("verdict", "REJECT_TRADE")).upper()
    if verdict == "APPROVE":
        verdict = "APPROVE_TRADE"
    if verdict in {"REJECT", "SKIP", "PIVOT", "REVERSE"}:
        verdict = "REJECT_TRADE"
    if verdict not in VERDICTS:
        verdict = "REJECT_TRADE"
    direction = str(parsed.get("suggested_direction", "hold")).lower()
    if direction not in DIRECTIONS:
        direction = "hold"
    risks = parsed.get("risk_flags", [])
    if not isinstance(risks, list):
        risks = []
    return {
        "persona": _short_text(parsed.get("persona"), 40),
        "verdict": verdict,
        "confidence": round(_clamp(parsed.get("confidence", 0.0), 0.0, 1.0), 3),
        "suggested_direction": direction,
        "reason": _short_text(parsed.get("reason"), 420),
        "risk_flags": [_short_text(x, 140) for x in risks[:6]],
        "invalidation": _short_text(parsed.get("invalidation"), 240),
    }


def _mode(values: list[str]) -> str | None:
    clean = [v for v in values if v]
    if not clean:
        return None
    return Counter(clean).most_common(1)[0][0]


class AICouncilAgent:
    def __init__(self, llm_client):
        self.llm = llm_client
        self.enabled = os.getenv("AI_COUNCIL_ENABLED", "1") == "1"
        self.can_veto = os.getenv("AI_COUNCIL_CAN_VETO", "1") == "1"
        self.max_models = int(os.getenv("AI_COUNCIL_MAX_MODELS", "5"))
        self.seat_attempts = int(os.getenv("AI_COUNCIL_ATTEMPTS_PER_SEAT", "4"))
        self.min_trade_votes = int(os.getenv("AI_COUNCIL_MIN_TRADE_VOTES", "2"))
        # Free reasoning models routinely take 20-40s per answer; a 30s cap
        # on a whole 4-attempt fallback chain meant most seats timed out
        # before their second attempt even started (11.07: 5/45 calls ok).
        self.call_timeout = float(os.getenv("AI_COUNCIL_CALL_TIMEOUT_SEC", "20"))
        self.seat_timeout = float(os.getenv("AI_COUNCIL_SEAT_TIMEOUT_SEC", "75"))

    def health(self) -> dict:
        return {
            "enabled": self.enabled and bool(self.llm and self.llm.enabled),
            "can_veto": self.can_veto,
            "max_models": self.max_models,
            "seat_attempts": self.seat_attempts,
        }

    def _seat_models(self, models: list[str], idx: int) -> list[str]:
        if not models:
            return []
        rotated = models[idx:] + models[:idx]
        return rotated[:max(1, self.seat_attempts)]

    async def _call_role_json(self, *, task: str, idx: int, models: list[str],
                              system: str, user: str, schema_validator,
                              timeout: float) -> dict:
        persona_id, _ = PERSONAS[idx % len(PERSONAS)]
        seat_models = self._seat_models(models, idx)
        if hasattr(self.llm, "call_json_model_fallback"):
            packed = await self.llm.call_json_model_fallback(
                task=task,
                models=seat_models,
                system=system,
                user=user,
                schema_validator=schema_validator,
                timeout=timeout,
                max_attempts=self.seat_attempts,
            )
            vote = packed.get("result")
            if vote:
                vote["model"] = packed.get("model")
                vote["persona"] = vote["persona"] or persona_id
                vote["attempts"] = packed.get("attempts", [])
            return {
                "persona": persona_id,
                "vote": vote,
                "attempts": packed.get("attempts", []),
                "error": packed.get("error"),
            }

        attempts = []
        for model in seat_models:
            vote = await self.llm.call_json_model(
                task=task,
                model=model,
                system=system,
                user=user,
                schema_validator=schema_validator,
                timeout=timeout,
            )
            attempts.append({"model": model, "ok": bool(vote), "reason": "ok" if vote else "failed"})
            if vote:
                vote["model"] = model
                vote["persona"] = vote["persona"] or persona_id
                vote["attempts"] = attempts
                return {"persona": persona_id, "vote": vote, "attempts": attempts, "error": None}
        return {"persona": persona_id, "vote": None, "attempts": attempts, "error": "no_valid_model"}

    async def deliberate(self, news: list | None, news_report: dict,
                         market_snapshot: dict, loss_streak: dict | None,
                         strategy: dict | None, symbols: list | None = None,
                         min_confidence: int = 60) -> dict | None:
        if not self.enabled or not self.llm or not self.llm.enabled:
            return None

        max_candidates = max(self.max_models * self.seat_attempts, self.max_models)
        models = await self.llm.model_pool(tier="capable", max_models=max_candidates)
        if not models:
            return {
                "enabled": True,
                "can_veto": self.can_veto,
                "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "models_used": [],
                "models_requested": [],
                "partial": True,
                "votes": [],
                "consensus": None,
                "error": "no_models_available",
            }

        system = (
            "You are one member of a crypto trading council. You do NOT place trades. "
            "You choose the global search direction for the next 4 hours, but you do "
            "not place trades. "
            "Use only the provided headlines, market snapshot, loss streak, and strategy. "
            "Be skeptical after consecutive losses. Output ONLY JSON with keys: "
            "persona, market_bias(bullish|bearish|neutral|risk_off), confidence(0..1), "
            "news_score(-1..1), trade_permission(normal|cautious|stand_down), "
            "market_mode(ONLY_LONG|ONLY_SHORT|NO_TRADE|WAIT), "
            "preferred_playbook(trend_pullback|breakout|range_fade|flash_strategy|none), "
            "thesis, invalidation, avoid_conditions(array). Use ONLY_SHORT when the "
            "market is tradeable to the downside; use NO_TRADE only when new entries "
            "should be forbidden in both directions. If loss_streak.desk_loss_guard.active "
            "is false, do not describe the desk loss guard as active; treat that loss "
            "streak as risk context only, especially when acknowledged_by_manual_resume "
            "is true. Pay attention to now_utc and the age fields: a loss streak with "
            "stale=true or age_hours above ~48 is HISTORY from days ago, not a current "
            "condition — never use an old streak or old trades to justify NO_TRADE or "
            "stand_down today. Judge today's market on today's data."
        )
        context = {
            "now_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "news": news or [],
            "news_report": news_report or {},
            "market_snapshot": market_snapshot or {},
            "loss_streak": loss_streak or {},
            "active_strategy": strategy or {},
        }

        async def call_one(idx: int):
            persona_id, persona_prompt = PERSONAS[idx % len(PERSONAS)]
            user = json.dumps({
                "your_persona": persona_id,
                "persona_instruction": persona_prompt,
                "context": context,
            }, ensure_ascii=False)
            try:
                return await asyncio.wait_for(
                    self._call_role_json(
                        task=f"ai_council_{persona_id}",
                        idx=idx,
                        models=models,
                        system=system,
                        user=user,
                        schema_validator=_validate_vote,
                        timeout=self.call_timeout,
                    ),
                    timeout=self.seat_timeout,
                )
            except asyncio.TimeoutError:
                logger.warning(f"[AI Council] {persona_id} fallback chain timed out")
                return {"persona": persona_id, "vote": None, "attempts": [], "error": "timeout"}

        seat_count = min(self.max_models, len(models))
        raw_votes = await asyncio.gather(
            *(call_one(idx) for idx in range(seat_count)),
            return_exceptions=True,
        )
        role_results = [r for r in raw_votes if isinstance(r, dict)]
        votes = [r["vote"] for r in role_results if isinstance(r.get("vote"), dict)]
        votes = self._sanitize_resumed_loss_guard_votes(votes, loss_streak)
        seat_failures = [
            {"persona": r.get("persona"), "error": r.get("error"), "attempts": r.get("attempts", [])}
            for r in role_results if not isinstance(r.get("vote"), dict)
        ]

        if not votes:
            return {
                "enabled": True,
                "can_veto": self.can_veto,
                "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "models_used": [],
                "models_requested": models[:self.max_models],
                "model_candidates": models,
                "partial": True,
                "votes": [],
                "consensus": None,
                "seat_failures": seat_failures,
                "error": "no_valid_votes",
            }

        consensus = self._consensus(votes)
        market_decision = market_decision_from_consensus(
            consensus, symbols=symbols or [], min_confidence=min_confidence
        )
        result = {
            "enabled": True,
            "can_veto": self.can_veto,
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "models_used": [v["model"] for v in votes],
            "models_requested": models[:self.max_models],
            "model_candidates": models,
            "partial": len(votes) < seat_count,
            "votes": votes,
            "consensus": consensus,
            "market_decision": market_decision,
            "seat_failures": seat_failures,
        }
        logger.info(f"[AI MarketDecision] mode={market_decision['mode']} "
                    f"confidence={market_decision['confidence']} "
                    f"valid_until={market_decision['valid_until']} "
                    f"reason={market_decision['reason']}")
        logger.info(f"[AI Council] consensus={consensus['market_bias']} "
                    f"permission={consensus['trade_permission']} "
                    f"agreement={consensus['agreement']}")
        return result

    def _sanitize_resumed_loss_guard_votes(self, votes: list[dict],
                                           loss_streak: dict | None) -> list[dict]:
        """Manual resume — or plain old age — means the loss streak is risk
        context, not a hard global no-trade veto. LLMs often repeat "guard
        active"/"consecutive losses" from the streak text, so enforce the
        operator's resume (and the passage of time) deterministically."""
        guard = (loss_streak or {}).get("desk_loss_guard") or {}
        if guard.get("active"):
            return votes
        if not (guard.get("acknowledged_by_manual_resume") or (loss_streak or {}).get("stale")):
            return votes

        triggers = (
            "desk_loss_guard", "desk loss guard", "loss guard",
            "guard active", "consecutive losing", "consecutive losses",
            "loss streak",
        )
        cleaned = []
        for vote in votes:
            vote = dict(vote)
            text = " ".join([
                str(vote.get("thesis") or ""),
                " ".join(str(x) for x in (vote.get("avoid_conditions") or [])),
            ]).lower()
            if any(trigger in text for trigger in triggers):
                if vote.get("trade_permission") == "stand_down":
                    vote["trade_permission"] = "cautious"
                if vote.get("market_mode") == "NO_TRADE":
                    vote["market_mode"] = "WAIT"
                if vote.get("market_bias") == "risk_off":
                    vote["market_bias"] = "neutral"
                vote["avoid_conditions"] = [
                    c for c in (vote.get("avoid_conditions") or [])
                    if not any(trigger in str(c).lower() for trigger in triggers)
                ]
                vote["thesis"] = (
                    f"{vote.get('thesis') or ''} Manual resume acknowledged: "
                    "the old loss guard is not an active hard block."
                ).strip()
            cleaned.append(vote)
        return cleaned

    async def validate_trade_candidate(self, candidate: dict, context: dict) -> dict | None:
        """Pre-trade validation for one concrete scanner candidate."""
        market_decision = (context or {}).get("market_decision")
        if market_decision:
            allowed, reason = market_allows_action(
                market_decision, candidate.get("symbol"), candidate.get("action")
            )
            if not allowed:
                return self._deterministic_trade_decision(candidate, "REJECT_TRADE", reason, 0.0)
            # NOTE: no deterministic reject on risk_level here. NO_TRADE is
            # already enforced by market_allows_action above; auto-rejecting
            # every HIGH-risk WAIT made WAIT indistinguishable from NO_TRADE
            # and the committee below never got to judge a single candidate
            # (audit 11.07: 234 candidates died this way, zero reached a vote).
            # risk_level stays visible to the committee via the context.

        try:
            rr = float(candidate.get("rr_ratio") or 0)
        except (TypeError, ValueError):
            rr = 0
        min_rr = float(os.getenv("AI_TRADE_MIN_RR", "1.2"))
        if rr and rr < min_rr:
            return self._deterministic_trade_decision(
                candidate, "REJECT_TRADE", f"risk_reward_below_{min_rr}", 0.0
            )

        min_candidate_conf = float(os.getenv("AI_TRADE_MIN_CANDIDATE_CONFIDENCE", "0.55"))
        try:
            candidate_conf = float(candidate.get("confidence") or 0)
        except (TypeError, ValueError):
            candidate_conf = 0
        if candidate_conf and candidate_conf < min_candidate_conf:
            return self._deterministic_trade_decision(
                candidate, "NEED_MORE_CONFIRMATION", "candidate_confidence_too_low", candidate_conf
            )

        if not self.enabled or not self.llm or not self.llm.enabled:
            return None
        max_candidates = max(self.max_models * self.seat_attempts, self.max_models)
        models = await self.llm.model_pool(tier="capable", max_models=max_candidates)
        if not models:
            return {
                "enabled": True,
                "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "models_requested": [],
                "models_used": [],
                "partial": True,
                "votes": [],
                "verdict": {
                    "decision": "REJECT_TRADE",
                    "reason": "no_models_available",
                    "approve_votes": 0,
                    "reject_votes": 0,
                    "wait_votes": 0,
                    "need_more_votes": 0,
                    "suggested_direction": "hold",
                    "confidence": 0.0,
                    "discussion": [],
                },
                "error": "no_models_available",
            }

        system = (
            "You are one member of a pre-trade validation committee for crypto futures. "
            "A scanner has proposed ONE trade candidate that is allowed by the global "
            "AI MarketDecision. WAIT means there is no global directional bias, so judge "
            "only this concrete setup. Your job is to attack this concrete entry "
            "before money is spent. Check news, trend, levels, liquidity pools, stop-hunt "
            "risk, risk/reward, volatility, and whether the entry is late or unsafe. "
            "You cannot place trades. Output ONLY JSON with keys: persona, "
            "verdict(APPROVE_TRADE|REJECT_TRADE|WAIT|NEED_MORE_CONFIRMATION), confidence(0..1), "
            "suggested_direction(buy|sell|hold), reason, risk_flags(array), invalidation. "
            "APPROVE_TRADE only if the candidate itself is strong. REJECT_TRADE if it should "
            "be skipped. WAIT or NEED_MORE_CONFIRMATION if the idea needs more evidence. "
            "Never tell agents to search the opposite direction; only the global "
            "MarketDecision may change search direction. Use context.now_utc and "
            "context.days_since_last_trade to age the trade history: losses from days "
            "ago are lessons, not a reason to reject today's independent setup."
        )

        async def call_one(idx: int):
            persona_id, persona_prompt = PERSONAS[idx % len(PERSONAS)]
            user = json.dumps({
                "your_persona": persona_id,
                "persona_instruction": persona_prompt,
                "candidate": candidate,
                "context": context,
            }, ensure_ascii=False)
            try:
                return await asyncio.wait_for(
                    self._call_role_json(
                        task=f"pretrade_validation_{persona_id}",
                        idx=idx,
                        models=models,
                        system=system,
                        user=user,
                        schema_validator=_validate_trade_vote,
                        timeout=self.call_timeout,
                    ),
                    timeout=self.seat_timeout,
                )
            except asyncio.TimeoutError:
                logger.warning(f"[PreTrade AI] {persona_id} fallback chain timed out")
                return {"persona": persona_id, "vote": None, "attempts": [], "error": "timeout"}

        seat_count = min(self.max_models, len(models))
        raw_votes = await asyncio.gather(
            *(call_one(idx) for idx in range(seat_count)),
            return_exceptions=True,
        )
        role_results = [r for r in raw_votes if isinstance(r, dict)]
        votes = [r["vote"] for r in role_results if isinstance(r.get("vote"), dict)]
        seat_failures = [
            {"persona": r.get("persona"), "error": r.get("error"), "attempts": r.get("attempts", [])}
            for r in role_results if not isinstance(r.get("vote"), dict)
        ]
        if not votes:
            return {
                "enabled": True,
                "candidate_id": candidate.get("id"),
                "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
                "models_requested": models[:self.max_models],
                "model_candidates": models,
                "models_used": [],
                "partial": True,
                "votes": [],
                "seat_failures": seat_failures,
                "verdict": {
                    "decision": "REJECT_TRADE",
                    "reason": "no_valid_votes",
                    "approve_votes": 0,
                    "reject_votes": 0,
                    "wait_votes": 0,
                    "need_more_votes": 0,
                    "suggested_direction": "hold",
                    "confidence": 0.0,
                    "discussion": [],
                },
                "error": "no_valid_votes",
            }
        verdict = self._trade_verdict(votes)
        result = {
            "enabled": True,
            "candidate_id": candidate.get("id"),
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "models_requested": models[:self.max_models],
            "model_candidates": models,
            "models_used": [v["model"] for v in votes],
            "partial": len(votes) < seat_count,
            "votes": votes,
            "seat_failures": seat_failures,
            "verdict": verdict,
        }
        logger.info(f"[PreTrade AI] {candidate.get('symbol')} {candidate.get('action')} "
                    f"-> {verdict['decision']} ({verdict['approve_votes']}A/"
                    f"{verdict['reject_votes']}R/{verdict.get('wait_votes', 0)}W/"
                    f"{verdict.get('need_more_votes', 0)}M)")
        return result

    def _deterministic_trade_decision(self, candidate: dict, decision: str,
                                      reason: str, confidence: float) -> dict:
        return {
            "enabled": True,
            "candidate_id": candidate.get("id"),
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "models_requested": [],
            "models_used": [],
            "partial": False,
            "votes": [],
            "verdict": {
                "decision": decision if decision in VERDICTS else "REJECT_TRADE",
                "reason": reason,
                "confidence": round(_clamp(confidence, 0.0, 1.0), 3),
                "suggested_direction": "hold",
                "approve_votes": 0,
                "reject_votes": 0 if decision == "APPROVE_TRADE" else 1,
                "wait_votes": 1 if decision == "WAIT" else 0,
                "need_more_votes": 1 if decision == "NEED_MORE_CONFIRMATION" else 0,
                "vote_count": 0,
                "risk_flags": [reason],
                "discussion": [f"deterministic_gate: {reason}"],
            },
        }

    def _trade_verdict(self, votes: list[dict]) -> dict:
        counts = Counter(v["verdict"] for v in votes)
        approve = counts.get("APPROVE_TRADE", 0)
        reject = counts.get("REJECT_TRADE", 0)
        wait = counts.get("WAIT", 0)
        need_more = counts.get("NEED_MORE_CONFIRMATION", 0)
        direction = _mode([v.get("suggested_direction") for v in votes
                           if v.get("suggested_direction") != "hold"]) or "hold"
        confidence = round(sum(v["confidence"] for v in votes) / len(votes), 3)

        # Effective quorum adapts to how many seats actually answered: with
        # free models failing most calls, demanding a fixed 2 votes turned
        # every partial outage into an automatic REJECT + cooldown. One real,
        # content-based vote beats zero — the engine and risk manager have
        # already fully gated this candidate before it got here.
        quorum = min(self.min_trade_votes, len(votes))
        partial_quorum = len(votes) < self.min_trade_votes
        if approve >= quorum and approve > reject and approve >= wait and approve >= need_more:
            decision = "APPROVE_TRADE"
            reason = "committee_approved_candidate"
        elif need_more >= quorum and need_more >= wait:
            decision = "NEED_MORE_CONFIRMATION"
            reason = "committee_needs_more_confirmation"
        elif wait >= quorum:
            decision = "WAIT"
            reason = "committee_wait"
        else:
            decision = "REJECT_TRADE"
            reason = "committee_rejected_candidate"
        if partial_quorum:
            reason += f" (partial_quorum {len(votes)}/{self.min_trade_votes})"

        risk_flags = []
        reasons = []
        for vote in votes:
            reasons.append(f"{vote['persona']}: {vote['verdict']} - {vote['reason']}")
            risk_flags.extend(vote.get("risk_flags", []))

        return {
            "decision": decision,
            "reason": reason,
            "confidence": confidence,
            "suggested_direction": direction,
            "approve_votes": approve,
            "reject_votes": reject,
            "wait_votes": wait,
            "need_more_votes": need_more,
            "vote_count": len(votes),
            "risk_flags": list(dict.fromkeys(risk_flags))[:10],
            "discussion": reasons[:10],
        }

    def _consensus(self, votes: list[dict]) -> dict:
        voted_mode = _mode([v.get("market_mode") for v in votes if v.get("market_mode")])
        if voted_mode in {"ONLY_LONG", "ONLY_SHORT"}:
            signed_mode = {"ONLY_LONG": 1.0, "ONLY_SHORT": -1.0}
            mode_votes = [v for v in votes if v.get("market_mode") == voted_mode]
            confidence_weight = sum(v["confidence"] for v in mode_votes) or len(mode_votes)
            score = signed_mode[voted_mode]
            bias = "bullish" if voted_mode == "ONLY_LONG" else "bearish"
            permission = "normal" if any(v["trade_permission"] == "normal" for v in mode_votes) else "cautious"
            agreement = round(confidence_weight / (sum(v["confidence"] for v in votes) or len(votes)), 3)
            risk_off_votes = sum(1 for v in votes if v["market_bias"] == "risk_off")
            playbook = _mode([
                v["preferred_playbook"] for v in mode_votes if v["preferred_playbook"] != "none"
            ]) or "none"
            theses = [v["thesis"] for v in mode_votes if v["thesis"]]
            avoid = []
            for vote in votes:
                avoid.extend(vote.get("avoid_conditions", []))
            return {
                "market_bias": bias,
                "score": round(score, 3),
                "agreement": agreement,
                "trade_permission": permission,
                "market_mode": voted_mode,
                "preferred_playbook": playbook,
                "summary": theses[0] if theses else "No thesis.",
                "avoid_conditions": list(dict.fromkeys(avoid))[:8],
                "risk_off_votes": risk_off_votes,
                "vote_count": len(votes),
            }

        signed = {"bullish": 1.0, "bearish": -1.0, "neutral": 0.0, "risk_off": 0.0}
        weighted = sum(signed[v["market_bias"]] * v["confidence"] for v in votes)
        weight = sum(v["confidence"] for v in votes) or len(votes)
        score = weighted / weight
        risk_off_votes = sum(1 for v in votes
                             if v["market_bias"] == "risk_off"
                             or v["trade_permission"] == "stand_down")
        if risk_off_votes >= max(2, len(votes) // 2):
            bias = "risk_off"
            permission = "stand_down"
        elif score > 0.25:
            bias = "bullish"
            permission = "normal"
        elif score < -0.25:
            bias = "bearish"
            permission = "normal"
        else:
            bias = "neutral"
            permission = "cautious"

        if any(v["trade_permission"] == "stand_down" for v in votes) and abs(score) < 0.35:
            permission = "stand_down" if risk_off_votes >= 2 else "cautious"

        playbook = "none" if permission == "stand_down" else (_mode([
            v["preferred_playbook"] for v in votes if v["preferred_playbook"] != "none"
        ]) or "none")
        agreement = round(abs(score), 3)
        theses = [v["thesis"] for v in votes if v["thesis"]]
        avoid = []
        for vote in votes:
            avoid.extend(vote.get("avoid_conditions", []))
        return {
            "market_bias": bias,
            "score": round(score, 3),
            "agreement": agreement,
            "trade_permission": permission,
            "market_mode": voted_mode,
            "preferred_playbook": playbook,
            "summary": theses[0] if theses else "No thesis.",
            "avoid_conditions": list(dict.fromkeys(avoid))[:8],
            "risk_off_votes": risk_off_votes,
            "vote_count": len(votes),
        }

    def vetoes(self, decision: dict, council: dict | None) -> bool:
        if not self.can_veto or not council:
            return False
        consensus = council.get("consensus") or {}
        action = decision.get("action")
        if action not in {"buy", "sell"}:
            return False
        permission = consensus.get("trade_permission")
        bias = consensus.get("market_bias")
        agreement = float(consensus.get("agreement") or 0)
        risk_off_votes = int(consensus.get("risk_off_votes") or 0)
        vote_count = int(consensus.get("vote_count") or 0)
        if permission == "stand_down" and (risk_off_votes >= 2 or risk_off_votes >= max(1, vote_count // 2)):
            return True
        if action == "buy" and bias == "bearish" and agreement >= 0.45:
            return True
        if action == "sell" and bias == "bullish" and agreement >= 0.45:
            return True
        return False
