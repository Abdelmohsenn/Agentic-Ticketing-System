"""
routes.py (whatsapp channel)

FastAPI router exposing the WhatsApp Cloud API webhook:
  - GET  /webhooks/whatsapp  -> verification handshake (Meta setup step)
  - POST /webhooks/whatsapp  -> incoming message notifications
"""

import logging

from fastapi import APIRouter, BackgroundTasks, Query, Request, Response

from app.channels.whatsapp.adapter import handle_webhook_payload
from app.channels.whatsapp.client import get_whatsapp_client
from app.channels.whatsapp.config import get_whatsapp_settings
from app.channels.whatsapp.security import is_valid_signature

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/webhooks/whatsapp", tags=["whatsapp"])


@router.get("")
def verify_webhook(
    hub_mode: str | None = Query(default=None, alias="hub.mode"),
    hub_verify_token: str | None = Query(default=None, alias="hub.verify_token"),
    hub_challenge: str | None = Query(default=None, alias="hub.challenge"),
) -> Response:
    settings = get_whatsapp_settings()

    if hub_mode == "subscribe" and hub_verify_token == settings.verify_token and hub_challenge:
        return Response(content=hub_challenge, media_type="text/plain")

    return Response(status_code=403)


@router.post("")
async def receive_webhook(request: Request, background_tasks: BackgroundTasks) -> Response:
    settings = get_whatsapp_settings()
    raw_body = await request.body()

    signature_header = request.headers.get("x-hub-signature-256")
    if not is_valid_signature(raw_body, signature_header, settings.app_secret):
        logger.warning("Rejected webhook request with invalid signature")
        return Response(status_code=403)

    payload = await request.json()
    client = get_whatsapp_client(settings)

    # Reply to Meta immediately; do the RAG/LLM work in the background so
    # the webhook doesn't time out and trigger a duplicate delivery.
    background_tasks.add_task(handle_webhook_payload, payload, client)

    return Response(status_code=200)
