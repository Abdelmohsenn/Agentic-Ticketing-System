from __future__ import annotations

import logging

import httpx

logger = logging.getLogger(__name__)


def _get_page_access_token() -> str:
    from app.core.config import get_settings

    return get_settings().fb_page_access_token or ""


async def send_message(recipient_id: str, text: str) -> None:
    access_token = _get_page_access_token()
    if not access_token:
        raise RuntimeError("fb_page_access_token is not configured")

    url = "https://graph.facebook.com/v21.0/me/messages"
    payload = {"recipient": {"id": recipient_id}, "message": {"text": text}}

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.post(url, params={"access_token": access_token}, json=payload)
    except httpx.HTTPError as exc:
        logger.exception("Messenger send_message request failed")
        raise RuntimeError("Failed to send Messenger message") from exc

    if response.is_error:
        logger.error("Messenger send_message error response: %s", response.text)
        raise RuntimeError(f"Messenger API returned {response.status_code}")

    logger.info("Messenger reply sent successfully to %s", recipient_id)
