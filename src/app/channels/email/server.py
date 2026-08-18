"""
server.py (email channel)

Runnable entry point for the email channel: polls the Gmail inbox over IMAP
and answers every new message with the ITI Assistant.

Run it as:
    uv run python src/app/channels/email/server.py

Unlike the WhatsApp and Messenger channels there is no webhook and no HTTP
server here -- Gmail does not push, so this is a poll loop rather than a
FastAPI app.

Needs SENDER_EMAIL and SENDER_PASSWORD in .env (the password must be a Gmail
App Password). IMAP_SERVER, IMAP_PORT, SMTP_SERVER, SMTP_PORT and
CHECK_INTERVAL_SECONDS all have working Gmail defaults in Settings.

Ctrl+C to stop.
"""

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[3]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import asyncio
import logging

from app.assistant import ITI_Assistant
from app.channels.email.handler import EmailService

logger = logging.getLogger(__name__)


async def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    service = EmailService()
    if not service.sender_email or not service.sender_password:
        print(
            "SENDER_EMAIL and SENDER_PASSWORD must be set in .env. "
            "SENDER_PASSWORD has to be a Gmail App Password."
        )
        return 1
    
    assistant = ITI_Assistant(is_mail=True)

    print(f"Email channel listening on {service.sender_email}. Ctrl+C to stop.")
    await service.listen_for_new_emails(assistant)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(main()))
    except KeyboardInterrupt:
        print("\nStopped.")
