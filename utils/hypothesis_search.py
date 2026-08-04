"""
Strategy hypothesis search — generates candidate condition combinations from
the SAME fixed vocabulary as strategy_rules.py, verifies each one round-trips
through the real parser (parse_strategy_text) before it ever touches the
backtester, and gates every candidate through the SAME walk-forward
backtest FlashBacktester already uses for manual Flash strategies. LLM
assistance (P7) only ever proposes WHICH combination to try next — it can
never skip verification or the backtest gate, and random search always
works as a fallback with zero LLM dependency.

Round-trip constraints (parse_strategy_text only supports these — see
utils/strategy_rules.py): RSI/ADX/volume_ratio/stochastic_k/bb_pct/macd_hist
conditions may repeat at different timeframes (repeatable regex), but
price_vs_ema, macd, bb_signal, stochastic_signal, and rsi_divergence may
each appear AT MOST ONCE per strategy text (a single regex match each), and
ema_cross's timeframe is always hardcoded to "4h" regardless of what the
text says. random_candidate() respects this by construction (each metric
name drawn at most once per candidate); build_and_verify() re-derives the
truth from the actual parser output rather than trusting the candidate's
own claims.
"""
import asyncio
import json

import numpy as np

from utils.strategy_rules import TIMEFRAMES, parse_strategy_text

RSI_OVERSOLD_RANGE = (20, 40)
RSI_OVERBOUGHT_RANGE = (60, 80)
STOCH_OVERSOLD_RANGE = (10, 30)
STOCH_OVERBOUGHT_RANGE = (70, 90)
BB_PCT_LOW_RANGE = (0.0, 0.25)
BB_PCT_HIGH_RANGE = (0.75, 1.0)
ADX_TREND_RANGE = (20, 35)
VOLUME_RATIO_RANGE = (1.2, 2.5)
EMA_PERIODS = (9, 21, 50, 200)
CONDITION_VOCABULARY = ("rsi", "price_vs_ema", "macd", "ema_cross",
                        "adx", "volume_ratio", "stochastic_k", "bb_pct",
                        "macd_hist", "bb_signal", "stochastic_signal", "rsi_divergence")


def random_candidate(rng: np.random.Generator, action: str | None = None) -> dict:
    """One randomly-composed, direction-consistent hypothesis: 1-3 conditions
    drawn from the fixed vocabulary. Direction consistency (e.g. RSI
    oversold + price above EMA50 for a buy) avoids wasting backtest budget
    on internally-contradictory combinations that would rarely fire."""
    action = action or str(rng.choice(["buy", "sell"]))
    bullish = action == "buy"

    n = int(rng.integers(1, 4))  # 1..3 conditions
    chosen = [str(m) for m in rng.choice(CONDITION_VOCABULARY, size=n, replace=False)]

    conditions = []
    for metric in chosen:
        if metric == "rsi":
            tf = str(rng.choice(list(TIMEFRAMES)))
            if bullish:
                op, value = "lt", round(float(rng.uniform(*RSI_OVERSOLD_RANGE)), 1)
            else:
                op, value = "gt", round(float(rng.uniform(*RSI_OVERBOUGHT_RANGE)), 1)
            conditions.append({"metric": "rsi", "timeframe": tf, "operator": op, "value": value})
        elif metric == "price_vs_ema":
            tf = str(rng.choice(list(TIMEFRAMES)))
            period = int(rng.choice(EMA_PERIODS))
            conditions.append({"metric": "price_vs_ema", "timeframe": tf, "period": period,
                              "relation": "above" if bullish else "below"})
        elif metric == "macd":
            tf = str(rng.choice(list(TIMEFRAMES)))
            conditions.append({"metric": "macd", "timeframe": tf,
                              "relation": "bullish" if bullish else "bearish"})
        elif metric == "ema_cross":
            conditions.append({"metric": "ema_cross", "timeframe": "4h",
                              "relation": "golden_cross" if bullish else "death_cross"})
        elif metric == "adx":
            tf = str(rng.choice(list(TIMEFRAMES)))
            value = round(float(rng.uniform(*ADX_TREND_RANGE)), 1)
            conditions.append({"metric": "adx", "timeframe": tf, "operator": "gt", "value": value})
        elif metric == "volume_ratio":
            tf = str(rng.choice(list(TIMEFRAMES)))
            value = round(float(rng.uniform(*VOLUME_RATIO_RANGE)), 2)
            conditions.append({"metric": "volume_ratio", "timeframe": tf, "operator": "gt", "value": value})
        elif metric == "stochastic_k":
            tf = str(rng.choice(list(TIMEFRAMES)))
            if bullish:
                op, value = "lt", round(float(rng.uniform(*STOCH_OVERSOLD_RANGE)), 1)
            else:
                op, value = "gt", round(float(rng.uniform(*STOCH_OVERBOUGHT_RANGE)), 1)
            conditions.append({"metric": "stochastic_k", "timeframe": tf, "operator": op, "value": value})
        elif metric == "bb_pct":
            tf = str(rng.choice(list(TIMEFRAMES)))
            if bullish:
                op, value = "lt", round(float(rng.uniform(*BB_PCT_LOW_RANGE)), 2)
            else:
                op, value = "gt", round(float(rng.uniform(*BB_PCT_HIGH_RANGE)), 2)
            conditions.append({"metric": "bb_pct", "timeframe": tf, "operator": op, "value": value})
        elif metric == "macd_hist":
            tf = str(rng.choice(list(TIMEFRAMES)))
            op = "gt" if bullish else "lt"
            conditions.append({"metric": "macd_hist", "timeframe": tf, "operator": op, "value": 0.0})
        elif metric == "bb_signal":
            tf = str(rng.choice(list(TIMEFRAMES)))
            relation = "at_lower_band" if bullish else "at_upper_band"
            conditions.append({"metric": "bb_signal", "timeframe": tf, "relation": relation})
        elif metric == "stochastic_signal":
            tf = str(rng.choice(list(TIMEFRAMES)))
            relation = str(rng.choice(["oversold", "bullish_cross"])) if bullish \
                else str(rng.choice(["overbought", "bearish_cross"]))
            conditions.append({"metric": "stochastic_signal", "timeframe": tf, "relation": relation})
        elif metric == "rsi_divergence":
            tf = str(rng.choice(list(TIMEFRAMES)))
            relation = "bullish_divergence" if bullish else "bearish_divergence"
            conditions.append({"metric": "rsi_divergence", "timeframe": tf, "relation": relation})

    return {"action": action, "conditions": conditions}


_OP_WORDS = {"lt": "<", "lte": "<=", "gt": ">", "gte": ">="}


def render_strategy_text(candidate: dict) -> str:
    """Render a candidate into English strategy text that parse_strategy_text
    will parse back into exactly these conditions."""
    parts = []
    for c in candidate["conditions"]:
        if c["metric"] == "rsi":
            parts.append(f"RSI({c['timeframe']}) {_OP_WORDS[c['operator']]} {c['value']}")
        elif c["metric"] == "price_vs_ema":
            word = "above" if c["relation"] == "above" else "below"
            parts.append(f"price {word} EMA{c.get('period', 50)}({c['timeframe']})")
        elif c["metric"] == "macd":
            word = "bullish" if c["relation"] == "bullish" else "bearish"
            parts.append(f"MACD({c['timeframe']}) {word}")
        elif c["metric"] == "ema_cross":
            parts.append("golden cross" if c["relation"] == "golden_cross" else "death cross")
        elif c["metric"] == "adx":
            parts.append(f"ADX({c['timeframe']}) {_OP_WORDS[c['operator']]} {c['value']}")
        elif c["metric"] == "volume_ratio":
            parts.append(f"Volume({c['timeframe']}) {_OP_WORDS[c['operator']]} {c['value']}")
        elif c["metric"] == "stochastic_k":
            parts.append(f"Stoch %K({c['timeframe']}) {_OP_WORDS[c['operator']]} {c['value']}")
        elif c["metric"] == "bb_pct":
            parts.append(f"%B({c['timeframe']}) {_OP_WORDS[c['operator']]} {c['value']}")
        elif c["metric"] == "macd_hist":
            parts.append(f"MACD histogram({c['timeframe']}) {_OP_WORDS[c['operator']]} {c['value']}")
        elif c["metric"] == "bb_signal":
            word = {"squeeze": "squeeze", "at_lower_band": "at lower band",
                    "at_upper_band": "at upper band"}[c["relation"]]
            parts.append(f"Bollinger({c['timeframe']}) {word}")
        elif c["metric"] == "stochastic_signal":
            word = {"oversold": "oversold", "overbought": "overbought",
                    "bullish_cross": "bullish cross",
                    "bearish_cross": "bearish cross"}[c["relation"]]
            parts.append(f"Stoch({c['timeframe']}) {word}")
        elif c["metric"] == "rsi_divergence":
            word = "bullish" if c["relation"] == "bullish_divergence" else "bearish"
            parts.append(f"RSI divergence({c['timeframe']}) {word}")

    text = " AND ".join(parts)
    if candidate.get("action") == "sell":
        text += " — short"
    return text


_NUMERIC_METRICS_SCHEMA = {"rsi", "adx", "volume_ratio", "stochastic_k", "bb_pct", "macd_hist"}


def _valid_condition(c) -> bool:
    """Anti-hallucination gate: the LLM's proposed condition must be a
    well-formed member of the exact fixed vocabulary, or it's discarded —
    never partially trusted, never 'fixed up'."""
    if not isinstance(c, dict):
        return False
    metric, tf = c.get("metric"), c.get("timeframe")
    if metric in _NUMERIC_METRICS_SCHEMA:
        return (tf in TIMEFRAMES and c.get("operator") in {"lt", "lte", "gt", "gte"}
                and isinstance(c.get("value"), (int, float)))
    if metric == "price_vs_ema":
        return (tf in TIMEFRAMES and c.get("relation") in {"above", "below"}
                and c.get("period") in EMA_PERIODS)
    if metric == "macd":
        return tf in TIMEFRAMES and c.get("relation") in {"bullish", "bearish"}
    if metric == "ema_cross":
        return c.get("relation") in {"golden_cross", "death_cross"}
    if metric == "bb_signal":
        return tf in TIMEFRAMES and c.get("relation") in {"squeeze", "at_upper_band", "at_lower_band"}
    if metric == "stochastic_signal":
        return (tf in TIMEFRAMES
                and c.get("relation") in {"oversold", "overbought", "bullish_cross", "bearish_cross"})
    if metric == "rsi_divergence":
        return tf in TIMEFRAMES and c.get("relation") in {"bullish_divergence", "bearish_divergence"}
    return False


def _hypothesis_list_schema(parsed) -> list[dict] | None:
    """Validates + clamps the LLM's proposed JSON array of candidates.
    Malformed items are dropped individually rather than failing the whole
    batch — one bad idea shouldn't waste the other good ones."""
    if not isinstance(parsed, list):
        return None
    candidates = []
    for item in parsed:
        if not isinstance(item, dict) or item.get("action") not in ("buy", "sell"):
            continue
        raw_conditions = item.get("conditions")
        if not isinstance(raw_conditions, list):
            continue
        conditions = [c for c in raw_conditions if _valid_condition(c)][:3]
        if not conditions:
            continue
        for c in conditions:
            if c["metric"] in ("rsi", "stochastic_k"):
                c["value"] = max(0.0, min(100.0, float(c["value"])))
            elif c["metric"] == "bb_pct":
                c["value"] = max(0.0, min(1.0, float(c["value"])))
            elif c["metric"] in ("adx", "volume_ratio"):
                c["value"] = max(0.0, float(c["value"]))
            elif c["metric"] == "ema_cross":
                c["timeframe"] = "4h"   # the parser hardcodes this regardless — normalize now
            elif c["metric"] == "price_vs_ema" and c.get("period") not in EMA_PERIODS:
                c["period"] = 50
        candidates.append({"action": item["action"], "conditions": conditions})
    return candidates or None


def conditions_fingerprint(conditions: list[dict]) -> tuple:
    return tuple(sorted(
        (c["metric"], c.get("timeframe"), c.get("operator"), c.get("relation"),
         c.get("value"), c.get("period"))
        for c in conditions
    ))


def build_and_verify(candidate: dict) -> dict | None:
    """Render -> re-parse through the REAL parser -> verify the conditions
    that come back match what was intended. Returns the RE-PARSED dict (the
    one whose text is exactly what a human would see and could paste into
    /api/strategy), never the original candidate — that's what guarantees
    'approved' reproduces exactly what was backtested."""
    text = render_strategy_text(candidate)
    if not text or not candidate["conditions"]:
        return None
    reparsed = parse_strategy_text(text)
    if reparsed["action"] != candidate["action"]:
        return None
    if conditions_fingerprint(reparsed["conditions"]) != conditions_fingerprint(candidate["conditions"]):
        return None
    return reparsed


class HypothesisSearch:
    def __init__(self, backtester, llm_client=None):
        self.backtester = backtester
        self.llm = llm_client

    def random_batch(self, n: int, seed: int | None = None) -> list[dict]:
        """Always available — zero LLM dependency. Verified, deduplicated
        candidates (may return fewer than n if generation/verification
        yields duplicates)."""
        rng = np.random.default_rng(seed)
        seen = set()
        batch = []
        attempts = 0
        while len(batch) < n and attempts < n * 5:
            attempts += 1
            verified = build_and_verify(random_candidate(rng))
            if verified is None:
                continue
            fingerprint = conditions_fingerprint(verified["conditions"]) + (verified["action"],)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            batch.append(verified)
        return batch

    async def llm_batch(self, coin_playbook_profile: dict, n: int) -> list[dict]:
        """LLM proposes which combinations to try — a single call (not
        self-consistency: "propose diverse creative ideas" has no ground
        truth two models should converge on, unlike a factual judgment).
        The LLM is a hypothesis generator only; it is never trusted
        directly. Every proposal is: (1) schema-validated and clamped to
        CONDITION_VOCABULARY, (2) round-tripped through the REAL parser via
        build_and_verify — exactly like a random candidate. Grounded only
        in the real coin_playbook_profile table, never asked to recall
        market facts from training data."""
        if not self.llm:
            return []
        profile_records = [
            {"symbol": symbol, "playbook": playbook, **record}
            for (symbol, playbook), record in (coin_playbook_profile or {}).items()
        ]

        system = (
            "You are a trading strategy researcher. Propose NEW combinations of "
            "technical indicator conditions worth testing, using ONLY the "
            "primitives listed below. A separate backtester decides whether an "
            "idea is actually good -- you only propose, informed by the "
            "performance data given.\n\n"
            "Primitives (use ONLY these, no others):\n"
            '- {"metric": "rsi", "timeframe": "15m"|"1h"|"4h", '
            '"operator": "lt"|"lte"|"gt"|"gte", "value": 0-100}\n'
            '- {"metric": "adx", "timeframe": "15m"|"1h"|"4h", '
            '"operator": "lt"|"lte"|"gt"|"gte", "value": number (trend strength, typically 0-60)}\n'
            '- {"metric": "volume_ratio", "timeframe": "15m"|"1h"|"4h", '
            '"operator": "lt"|"lte"|"gt"|"gte", "value": number (1.0 = average volume)}\n'
            '- {"metric": "stochastic_k", "timeframe": "15m"|"1h"|"4h", '
            '"operator": "lt"|"lte"|"gt"|"gte", "value": 0-100}\n'
            '- {"metric": "bb_pct", "timeframe": "15m"|"1h"|"4h", '
            '"operator": "lt"|"lte"|"gt"|"gte", "value": 0-1 (Bollinger %B)}\n'
            '- {"metric": "macd_hist", "timeframe": "15m"|"1h"|"4h", '
            '"operator": "lt"|"lte"|"gt"|"gte", "value": number (0 = zero line)}\n'
            '- {"metric": "price_vs_ema", "timeframe": "15m"|"1h"|"4h", '
            '"period": 9|21|50|200, "relation": "above"|"below"}\n'
            '- {"metric": "macd", "timeframe": "15m"|"1h"|"4h", '
            '"relation": "bullish"|"bearish"}\n'
            '- {"metric": "ema_cross", "timeframe": "4h", '
            '"relation": "golden_cross"|"death_cross"}\n'
            '- {"metric": "bb_signal", "timeframe": "15m"|"1h"|"4h", '
            '"relation": "squeeze"|"at_upper_band"|"at_lower_band"}\n'
            '- {"metric": "stochastic_signal", "timeframe": "15m"|"1h"|"4h", '
            '"relation": "oversold"|"overbought"|"bullish_cross"|"bearish_cross"}\n'
            '- {"metric": "rsi_divergence", "timeframe": "15m"|"1h"|"4h", '
            '"relation": "bullish_divergence"|"bearish_divergence"}\n\n'
            f"Respond with ONLY a JSON array of up to {n} objects, each shaped "
            '{"action": "buy"|"sell", "conditions": [1-3 primitives above]}. '
            "No markdown, no explanation, no fields beyond what's shown."
        )
        user = json.dumps({"per_symbol_playbook_performance": profile_records}, ensure_ascii=False)

        proposed = await self.llm.call_json("hypothesis_generation", system, user,
                                            _hypothesis_list_schema, tier="capable", max_models=2)
        if not proposed:
            return []

        verified, seen = [], set()
        for candidate in proposed[:n]:
            v = build_and_verify(candidate)
            if v is None:
                continue
            fingerprint = conditions_fingerprint(v["conditions"]) + (v["action"],)
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            verified.append(v)
        return verified

    async def search(self, symbols: list[str], coin_playbook_profile: dict,
                     n_candidates: int = 6) -> list[dict]:
        """LLM candidates first (if available), topped up with random
        search so the loop never depends on the LLM to produce results.
        Each verified candidate is walk-forward backtested; only passing
        ones are returned."""
        llm_candidates = await self.llm_batch(coin_playbook_profile, n_candidates) if self.llm else []
        remaining = max(0, n_candidates - len(llm_candidates))
        random_candidates = self.random_batch(remaining) if remaining else []

        passing = []
        for strategy, source in [(s, "llm") for s in llm_candidates] + \
                                [(s, "random") for s in random_candidates]:
            wf = await asyncio.to_thread(self.backtester.run_walk_forward, strategy, symbols)
            if wf and wf.get("passed"):
                passing.append({
                    "strategy_text": strategy["raw"],
                    "strategy": strategy,
                    "walk_forward": wf,
                    "source": source,
                })
        return passing
