from agents.base_agent import BaseAgent
from loguru import logger


class NewsAnalystAgent(BaseAgent):
    """
    Analyzes news sentiment and maps it to a [-1.0, 1.0] score.
    Attempts real RSS parsing, falls back to simulated headlines.
    """
    def __init__(self):
        super().__init__("NewsAnalyst")

    def analyze(self, news_list: list | None) -> dict:
        if news_list is None:
            # Source unreachable: report honestly, contribute nothing, no veto rights
            return {"score": 0.0, "sentiment": 0.0, "impact": "unavailable",
                    "available": False, "bullish_count": 0, "bearish_count": 0,
                    "top_headline": "News source unavailable; sentiment analysis is disabled",
                    "headlines_analyzed": 0}
        if not news_list:
            return {"score": 0.0, "sentiment": 0.0, "impact": "neutral",
                    "available": True, "bullish_count": 0, "bearish_count": 0,
                    "top_headline": "No news available", "headlines_analyzed": 0}

        sentiments = [n.get('sentiment', 0.0) for n in news_list]
        avg = sum(sentiments) / len(sentiments)

        bullish_count = sum(1 for s in sentiments if s > 0.15)
        bearish_count = sum(1 for s in sentiments if s < -0.15)

        impact = "neutral"
        if avg > 0.3:
            impact = "strongly_positive"
        elif avg > 0.1:
            impact = "positive"
        elif avg < -0.3:
            impact = "strongly_negative"
        elif avg < -0.1:
            impact = "negative"

        # Extremes override — strong fear or euphoria
        if any(s < -0.7 for s in sentiments):
            avg = min(avg, -0.5)
            impact = "panic"
        elif any(s > 0.7 for s in sentiments):
            avg = max(avg, 0.5)
            impact = "euphoria"

        top = max(news_list, key=lambda n: abs(n.get('sentiment', 0)))
        top_headline = top.get('title', '')

        return {
            "score": round(avg, 4),
            "sentiment": round(avg, 4),
            "impact": impact,
            "available": True,
            "bullish_count": bullish_count,
            "bearish_count": bearish_count,
            "top_headline": top_headline,
            "headlines_analyzed": len(news_list),
        }
