"""
Rules for building the global MarketDecision (audit 11.07.2026):

- Low confidence means "no strong global view" -> WAIT, never NO_TRADE.
  The old rule (confidence<60 -> NO_TRADE) let a single scared free-model
  vote freeze the whole desk for 4 hours.
- NO_TRADE, the most restrictive state, expires in 1 hour and must be
  re-earned; directional/WAIT decisions live the full 4 hours.
- A fallback WAIT (council down/expired) is an infrastructure state, not a
  market judgement -> risk MEDIUM, so it can't be used as a trading ban.
"""
from datetime import timedelta

from utils.ai_pipeline import (
    fallback_market_decision,
    market_decision_from_consensus,
    parse_utc,
)


def consensus(bias="neutral", agreement=0.3, permission="cautious",
              market_mode=None, risk_off_votes=0):
    return {
        "market_bias": bias,
        "agreement": agreement,
        "trade_permission": permission,
        "market_mode": market_mode,
        "risk_off_votes": risk_off_votes,
        "summary": "test",
        "avoid_conditions": [],
    }


def ttl_hours(decision):
    delta = parse_utc(decision["valid_until"]) - parse_utc(decision["generated_at"])
    return delta / timedelta(hours=1)


def test_low_confidence_bullish_becomes_wait_not_no_trade():
    decision = market_decision_from_consensus(
        consensus(bias="bullish", agreement=0.3), min_confidence=60
    )
    assert decision["mode"] == "WAIT"
    assert decision["risk_level"] == "MEDIUM"


def test_low_confidence_voted_no_trade_downgrades_to_wait():
    decision = market_decision_from_consensus(
        consensus(bias="bearish", agreement=0.3, permission="normal",
                  market_mode="NO_TRADE"),
        min_confidence=60,
    )
    assert decision["mode"] == "WAIT"


def test_confident_stand_down_keeps_no_trade():
    decision = market_decision_from_consensus(
        consensus(bias="risk_off", agreement=0.3, permission="stand_down",
                  market_mode="NO_TRADE", risk_off_votes=3),
        min_confidence=60,
    )
    assert decision["mode"] == "NO_TRADE"
    assert decision["risk_level"] == "HIGH"


def test_confident_directional_mode_survives():
    decision = market_decision_from_consensus(
        consensus(bias="bullish", agreement=0.8, permission="normal",
                  market_mode="ONLY_LONG"),
        min_confidence=60,
    )
    assert decision["mode"] == "ONLY_LONG"


def test_no_trade_ttl_is_one_hour_others_four():
    no_trade = market_decision_from_consensus(
        consensus(bias="risk_off", agreement=0.9, permission="stand_down",
                  market_mode="NO_TRADE"),
        min_confidence=60,
    )
    wait = market_decision_from_consensus(consensus(), min_confidence=60)
    assert ttl_hours(no_trade) == 1
    assert ttl_hours(wait) == 4


def test_fallback_wait_is_medium_risk_but_fallback_no_trade_stays_high():
    wait = fallback_market_decision("council_down", ["BTC/USDT"], "WAIT")
    ban = fallback_market_decision("explicit_ban", ["BTC/USDT"], "NO_TRADE")
    assert wait["risk_level"] == "MEDIUM"
    assert ban["risk_level"] == "HIGH"
    assert ttl_hours(ban) == 1
