import os

import httpx
from loguru import logger


def notify_telegram(message: str) -> bool:
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return False

    try:
        response = httpx.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": message[:3900]},
            timeout=5.0,
        )
        response.raise_for_status()
        logger.info("[Telegram] notification sent")
        return True
    except Exception as e:
        logger.warning(f"[Telegram] notification failed: {e}")
        return False
