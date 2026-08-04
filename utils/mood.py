"""Psyche's market-mood gauge—a formula over current state, not a model."""


def build_fear_greed(state: dict) -> dict:
    news_sentiment = state.get("news_report", {}).get("sentiment", 0) or 0
    signals = state.get("signals", [])
    buys = sum(1 for sig in signals if sig.get("action") == "buy")
    sells = sum(1 for sig in signals if sig.get("action") == "sell")
    pnl_bias = ((state.get("balance", 10000.0) - 10000.0) / 10000.0) * 120
    value = 50 + news_sentiment * 25 + (buys - sells) * 2.5 + pnl_bias
    value = int(max(0, min(100, round(value))))

    if value < 20:
        label = "Panic"
        line = "The market is panicking. Psyche is looking for cautious counter-signals."
    elif value < 40:
        label = "Fear"
        line = "Fear is elevated. Barry keeps position sizes small."
    elif value > 80:
        label = "Euphoria"
        line = "Euphoria. The Director asks the desk to take profit without heroics."
    elif value > 60:
        label = "Greed"
        line = "Greed is rising. Psyche warns about overheating."
    else:
        label = "Neutral"
        line = "The market is calm. The team is waiting for confirmation."

    return {"value": value, "label": label, "sentiment": round(news_sentiment, 4), "line": line}
