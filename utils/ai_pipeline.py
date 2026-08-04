from datetime import datetime, timedelta, timezone


MARKET_MODES = {"ONLY_LONG", "ONLY_SHORT", "NO_TRADE", "WAIT"}
TRADE_DECISIONS = {"APPROVE_TRADE", "REJECT_TRADE", "WAIT", "NEED_MORE_CONFIRMATION"}
APPROVED_TRADE_DECISION = "APPROVE_TRADE"
MARKET_DECISION_TTL_HOURS = 4
# A NO_TRADE verdict is the single most restrictive state the desk has: it
# blocks every candidate on every symbol. Free-model councils reach it far
# too easily (one scared nano-model vote), so it must expire quickly and be
# re-earned, while directional/WAIT decisions may live the full TTL.
MARKET_DECISION_NO_TRADE_TTL_HOURS = 1
MARKET_DECISION_SCHEMA_VERSION = 2


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_text(dt: datetime | None = None) -> str:
    return (dt or utc_now()).strftime("%Y-%m-%d %H:%M:%S")


def parse_utc(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def action_to_mode(action: str | None) -> str | None:
    if action == "buy":
        return "ONLY_LONG"
    if action == "sell":
        return "ONLY_SHORT"
    return None


def action_to_direction(action: str | None) -> str:
    if action == "buy":
        return "LONG"
    if action == "sell":
        return "SHORT"
    return "HOLD"


def normalize_symbol(symbol: str | None) -> str:
    return str(symbol or "").replace("/", "").replace("-", "").upper()


def decision_ttl_hours(mode: str | None) -> int:
    return MARKET_DECISION_NO_TRADE_TTL_HOURS if mode == "NO_TRADE" \
        else MARKET_DECISION_TTL_HOURS


def fallback_market_decision(reason: str, symbols: list | None = None,
                             mode: str = "WAIT") -> dict:
    now = utc_now()
    clean_mode = mode if mode in MARKET_MODES else "WAIT"
    valid_until = now + timedelta(hours=decision_ttl_hours(clean_mode))
    return {
        "mode": clean_mode,
        "schema_version": MARKET_DECISION_SCHEMA_VERSION,
        "generated_at": utc_text(now),
        "valid_until": utc_text(valid_until),
        "reason": reason,
        "confidence": 0 if clean_mode in {"WAIT", "NO_TRADE"} else 100,
        "allowed_symbols": list(symbols or []),
        # A fallback WAIT is an infrastructure state (council down/expired),
        # not a market judgement — it must NOT read as HIGH risk, otherwise
        # every LLM outage silently turns into a trading ban downstream.
        "risk_level": "HIGH" if clean_mode == "NO_TRADE" else "MEDIUM",
        "notes": "AI market analysis forbids new entries; agents may monitor only."
                 if clean_mode == "NO_TRADE" else (
                     "No global directional bias; concrete candidates still require pre-trade validation."
                     if clean_mode == "WAIT" else ""
                 ),
    }


def market_decision_from_consensus(consensus: dict | None, symbols: list | None = None,
                                   min_confidence: int = 60) -> dict:
    consensus = consensus or {}
    confidence = round(float(consensus.get("agreement") or 0) * 100)
    bias = consensus.get("market_bias")
    permission = consensus.get("trade_permission")
    risk_off_votes = int(consensus.get("risk_off_votes") or 0)
    voted_mode = consensus.get("market_mode")

    if voted_mode in {"ONLY_LONG", "ONLY_SHORT", "NO_TRADE", "WAIT"}:
        mode = voted_mode
        if mode == "NO_TRADE":
            risk_level = "HIGH"
        elif mode == "WAIT":
            risk_level = "MEDIUM"
        elif permission == "normal":
            risk_level = "LOW"
        else:
            risk_level = "MEDIUM"
    elif permission == "stand_down" or bias == "risk_off":
        mode = "NO_TRADE"
        risk_level = "HIGH"
    elif bias == "bullish":
        mode = "ONLY_LONG"
        risk_level = "MEDIUM" if risk_off_votes else "LOW"
    elif bias == "bearish":
        mode = "ONLY_SHORT"
        risk_level = "MEDIUM" if risk_off_votes else "LOW"
    else:
        mode = "WAIT"
        risk_level = "MEDIUM"

    # Low confidence means "no strong global view" — that is WAIT (judge each
    # candidate individually), never NO_TRADE. A total trading ban has to be
    # a confident, content-based call (stand_down / risk_off above), not the
    # default outcome of a weak or half-failed council.
    if confidence < min_confidence and mode != "WAIT":
        if mode == "NO_TRADE" and (permission == "stand_down" or bias == "risk_off"):
            pass  # confident-enough risk-off signal by content, keep the ban
        else:
            mode = "WAIT"
            risk_level = "MEDIUM"

    now = utc_now()
    return {
        "mode": mode,
        "schema_version": MARKET_DECISION_SCHEMA_VERSION,
        "generated_at": utc_text(now),
        "valid_until": utc_text(now + timedelta(hours=decision_ttl_hours(mode))),
        "reason": consensus.get("summary") or f"AI consensus: {bias or 'unknown'}",
        "confidence": confidence,
        "allowed_symbols": list(symbols or []),
        "risk_level": risk_level,
        "notes": "; ".join(consensus.get("avoid_conditions") or [])[:500],
    }


def market_decision_is_valid(decision: dict | None, now: datetime | None = None) -> bool:
    if not isinstance(decision, dict):
        return False
    if decision.get("mode") not in MARKET_MODES:
        return False
    if decision.get("schema_version") != MARKET_DECISION_SCHEMA_VERSION:
        return False
    valid_until = parse_utc(decision.get("valid_until"))
    return bool(valid_until and (now or utc_now()) < valid_until)


def market_allows_action(decision: dict | None, symbol: str, action: str) -> tuple[bool, str]:
    if not market_decision_is_valid(decision):
        return False, "market_decision_missing_or_expired"
    mode = decision.get("mode")
    if mode == "NO_TRADE":
        return False, f"market_mode_{mode.lower()}"
    allowed_symbols = decision.get("allowed_symbols") or []
    if allowed_symbols and normalize_symbol(symbol) not in {normalize_symbol(s) for s in allowed_symbols}:
        return False, "symbol_not_allowed_by_ai"
    if mode == "WAIT":
        return True, "neutral_market_wait"
    required = action_to_mode(action)
    if required != mode:
        return False, "candidate_against_market_decision"
    return True, "allowed"


def trade_approved(decision: dict | None) -> bool:
    if not isinstance(decision, dict):
        return False
    raw = decision.get("ai_validation") or decision.get("trade_decision") or {}
    return raw.get("decision") == APPROVED_TRADE_DECISION
