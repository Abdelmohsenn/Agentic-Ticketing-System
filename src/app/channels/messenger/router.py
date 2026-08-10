from __future__ import annotations

import json
import logging
import os

from fastapi import APIRouter, HTTPException, Query, Request
from starlette.responses import PlainTextResponse

from app.agent.agent import build_agent
from .client import send_message
from .security import verify_signature

logger = logging.getLogger(__name__)
router = APIRouter()


def _get_setting(name: str) -> str:
    try:
        from app.core.config import settings  # type: ignore

        return getattr(settings, name, "") or ""
    except Exception:
        return os.getenv(name, "")


@router.get("/webhooks/messenger")
async def verify_webhook(
    hub_mode: str | None = Query(default=None, alias="hub.mode"),
    hub_challenge: str | None = Query(default=None, alias="hub.challenge"),
    hub_verify_token: str | None = Query(default=None, alias="hub.verify_token"),
):
    verify_token = _get_setting("fb_verify_token")
    if hub_mode != "subscribe" or hub_verify_token != verify_token or hub_challenge is None:
        raise HTTPException(status_code=403, detail="Invalid verification token")

    try:
        int(hub_challenge)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid challenge") from exc

    return PlainTextResponse(hub_challenge)


@router.post("/webhooks/messenger")
async def messenger_webhook(request: Request):
    raw_body = await request.body()
    signature_header = request.headers.get("X-Hub-Signature-256")
    app_secret = _get_setting("fb_app_secret")

    if app_secret and signature_header:
        if not verify_signature(raw_body, signature_header, app_secret):
            logger.warning("Messenger signature verification failed")
            raise HTTPException(status_code=403, detail="Invalid signature")
    else:
        logger.info("Skipping Messenger signature verification for local/dev test")

    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON payload") from exc

    for entry in payload.get("entry", []):
        for messaging_event in entry.get("messaging", []):
            sender_id = messaging_event.get("sender", {}).get("id")
            message_text = messaging_event.get("message", {}).get("text")
            if not sender_id or not message_text:
                continue

            logger.info("Incoming Messenger message from %s: %s", sender_id, message_text)

            try:
                agent = build_agent()
                response = agent.invoke({"input": message_text})
                if isinstance(response, dict):
                    reply_text = response.get("output") or response.get("content") or str(response)
                else:
                    reply_text = str(response)
            except Exception:
                logger.exception("Messenger agent invocation failed")
                reply_text = "Sorry, I could not process that message right now."

            try:
                await send_message(recipient_id=sender_id, text=reply_text)
            except Exception:
                logger.exception("Messenger reply send failed")

    return {"status": "ok"}