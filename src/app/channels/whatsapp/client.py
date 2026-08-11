"""
client.py (whatsapp channel)

Thin wrapper around the WhatsApp Cloud API (Graph API) for sending
outbound text messages.
"""

import httpx

from app.channels.whatsapp.config import WhatsAppSettings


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
        response.raise_for_status()


def get_whatsapp_client(settings: WhatsAppSettings) -> WhatsAppClient:
    return WhatsAppClient(settings)
