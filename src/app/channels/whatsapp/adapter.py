"""
adapter.py (whatsapp channel)

Turns a WhatsApp Cloud API webhook payload into RAG-generated replies
sent back to the originating WhatsApp user.
"""

import logging
from collections import deque
from dataclasses import dataclass

from app.auth.caller import Caller, resolve_caller
from app.auth.otp_service import verify_by_phone
from app.channels.whatsapp.client import WhatsAppClient
from app.channels.whatsapp.rag_answer import answer_question
from app.core.container import get_container

logger = logging.getLogger(__name__)

UNSUPPORTED_MESSAGE_REPLY = "Sorry, I can only understand text messages right now."
ERROR_REPLY = "Sorry, something went wrong on our end. Please try again shortly."

# Meta retries webhook deliveries on timeout/non-2xx; this bounded cache
# keeps us from answering (and re-sending) the same message twice.
_MAX_SEEN_IDS = 2000
_seen_message_ids: deque[str] = deque(maxlen=_MAX_SEEN_IDS)
_seen_message_id_set: set[str] = set()


def _remember_message_id(message_id: str) -> bool:
    """Returns True if this is the first time we've seen message_id."""
    if message_id in _seen_message_id_set:
        return False
    if len(_seen_message_ids) == _MAX_SEEN_IDS:
        oldest = _seen_message_ids[0]
        _seen_message_id_set.discard(oldest)
    _seen_message_ids.append(message_id)
    _seen_message_id_set.add(message_id)
    return True


@dataclass(frozen=True)
class IncomingMessage:
    wa_id: str
    message_id: str
    text: str | None
    message_type: str


def extract_incoming_messages(payload: dict) -> list[IncomingMessage]:
    messages: list[IncomingMessage] = []

    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            value = change.get("value", {})
            for raw_message in value.get("messages", []):
                message_type = raw_message.get("type", "")
                text = None
                if message_type == "text":
                    text = raw_message.get("text", {}).get("body")

                messages.append(
                    IncomingMessage(
                        wa_id=raw_message.get("from", ""),
                        message_id=raw_message.get("id", ""),
                        text=text,
                        message_type=message_type,
                    )
                )

    return messages


async def _generate_reply(text: str, session_id: str, caller: Caller | None = None) -> str:
    """Produce a chatbot reply for an incoming WhatsApp text message.

    Delegates to the RAG/LLM pipeline in rag_answer.answer_question. This
    runs inside a FastAPI BackgroundTask (after the webhook has already
    returned 200 to Meta), so any failure here would otherwise vanish
    silently -- it's caught and logged, and a generic apology is sent to
    the user instead of leaving them without a reply.
    """
    try:
        return await answer_question(text, session_id=session_id, caller=caller)
    except Exception:
        logger.exception("Failed to generate chatbot reply")
        return ERROR_REPLY


async def handle_webhook_payload(payload: dict, client: WhatsAppClient) -> None:
    for message in extract_incoming_messages(payload):
        if not message.wa_id or not message.message_id:
            continue

        if not _remember_message_id(message.message_id):
            logger.info("Skipping already-processed message %s", message.message_id)
            continue

        if message.message_type != "text" or not message.text:
            client.send_text(message.wa_id, UNSUPPORTED_MESSAGE_REPLY)
            continue

        # The number WhatsApp delivered is one Meta already tied to a SIM, so a
        # match against ITI's records is proof enough on its own -- no code is
        # sent. Done before the reply so the agent sees an already-verified
        # thread and skips asking for a National ID.
        caller = await resolve_caller(message.wa_id)
        await _verify_from_number(message.wa_id)

        # Logged per message, not once per chat: verification is re-granted on
        # every turn, and a number that stops matching (record edited, TTL
        # policy changed) should show up the moment it happens rather than at
        # whatever point the chat started.
        logger.info(
            "WhatsApp message from %s: %s",
            message.wa_id,
            f"VERIFIED as {caller.national_id}" if caller.is_known else "NOT VERIFIED (number not on record)",
        )

        reply = await _generate_reply(message.text, session_id=message.wa_id, caller=caller)
        client.send_text(message.wa_id, reply)


async def _verify_from_number(wa_id: str) -> str | None:
    """Verify this chat from the sender's number, when it is on ITI's records.

    Returns the national id it matched, or None when the number is unknown or
    the lookup failed.

    Best effort. An unknown number simply leaves the chat unverified, and the
    normal National ID + OTP flow takes over. A database failure must not cost
    the user their message either, so it is logged and the reply goes ahead
    without verification -- which is why the failure path returns None rather
    than re-raising.
    """
    try:
        async with get_container().session() as session:
            return await verify_by_phone(session, thread_id=wa_id, phone=wa_id)
    except Exception:
        logger.exception("Could not verify WhatsApp sender %s by number", wa_id)
        return None
