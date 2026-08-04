"""
Position Manager — tracks open and closed paper-trading positions.
"""
from loguru import logger
from datetime import datetime


class PositionManager:
    def __init__(self):
        self.open_positions   = []
        self.closed_positions = []

    def add_position(self, trade: dict):
        trade["opened_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.open_positions.append(trade)
        logger.info(f"[PositionManager] Position #{trade['id']} opened: "
                    f"{trade['action'].upper()} {trade['symbol']}")

    def close_position(self, trade: dict):
        # Trader agents stamp closed_at before persisting to the DB; keep theirs
        trade.setdefault("closed_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        self.open_positions = [p for p in self.open_positions if p["id"] != trade["id"]]
        self.closed_positions.append(trade)
        logger.info(f"[PositionManager] Position #{trade['id']} closed: "
                    f"PnL ${trade.get('pnl', 0):.2f}")

    def get_summary(self) -> dict:
        total_unrealized = sum(p.get("pnl", 0) for p in self.open_positions)
        total_realized   = sum(p.get("pnl", 0) for p in self.closed_positions)
        wins  = sum(1 for p in self.closed_positions if p.get("pnl", 0) > 0)
        losses= sum(1 for p in self.closed_positions if p.get("pnl", 0) <= 0)
        return {
            "open_count":       len(self.open_positions),
            "closed_count":     len(self.closed_positions),
            "unrealized_pnl":   round(total_unrealized, 4),
            "realized_pnl":     round(total_realized, 4),
            "wins":             wins,
            "losses":           losses,
        }
