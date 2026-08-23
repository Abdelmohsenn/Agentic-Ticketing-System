"""
client.py (whatsapp channel)

Thin wrapper around the WhatsApp Cloud API (Graph API) for sending
outbound text messages.
"""

import logging

import httpx

from app.channels.whatsapp.config import WhatsAppSettings

logger = logging.getLogger(__name__)


class WhatsAppClient:
    def __init__(self, settings: WhatsAppSettings):
        self._settings = settings
        self._client = httpx.Client(
            base_url=f"https://graph.facebook.com/{settings.api_version}",
            headers={"Authorization": f"Bearer {settings.access_token}"},
            timeout=30.0,
        )

    def send_text(self, to: str, body: str) -> None:
        response = self._client.post(
            f"/{self._settings.phone_number_id}/messages",
            json={
                "messaging_product": "whatsapp",
                "to": to,
                "type": "text",
                "text": {"body": body},
            },
        )
        # Graph explains itself in the body. raise_for_status only ever says
        # "400 Bad Request", which is not enough to tell a blocked recipient
        # from an expired token.
        if response.is_error:
            logger.error("WhatsApp send to %s failed: %s", to, response.text)
        response.raise_for_status()


def get_whatsapp_client(settings: WhatsAppSettings) -> WhatsAppClient:
    return WhatsAppClient(settings)
