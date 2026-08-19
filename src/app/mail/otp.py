"""Sending an OTP email over Gmail SMTP.

This module only sends. It does not make the code, store it, or decide when it
expires. That is the OTP service's job, so the rules live in one place.

smtplib is blocking, so the send runs in `asyncio.to_thread`. Calling it
directly would stall the whole event loop for the length of a network round
trip, which is the same trap the embedding code hits.
"""

from __future__ import annotations

import asyncio
import html
import logging
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class MailNotConfiguredError(RuntimeError):
    """SENDER_EMAIL or SENDER_PASSWORD is missing from the environment."""


def _build_message(*, sender: str, receiver: str, code: str, ttl_minutes: int) -> MIMEMultipart:
    body = (
        f"Your OTP code is: {code}\n\n"
        f"This code expires in {ttl_minutes} minutes. Do not share it with anyone.\n\n"
        "If you did not ask for this code, ignore this email.\n\n"
        "This is an automated message, please do not reply."
    )

    html_body = f"""<!DOCTYPE html>
<html>
  <body style="font-family:Arial,Helvetica,sans-serif;line-height:1.5;color:#222;">
    <p>Your OTP code is:</p>
    <p style="font-size:28px;letter-spacing:4px;font-weight:bold;">{html.escape(code)}</p>
    <p>This code expires in {ttl_minutes} minutes. Do not share it with anyone.</p>
    <p>If you did not ask for this code, ignore this email.</p>
    <p style="color:#666;font-size:13px;">This is an automated message, please do not reply.</p>
  </body>
</html>
"""
    msg = MIMEMultipart("alternative")
    msg["From"] = f"ITI Ticketing System - No Reply <{sender}>"
    msg["To"] = receiver
    msg["Subject"] = "[ITI Ticketing System] Your verification code"
    msg.attach(MIMEText(body, "plain", "utf-8"))
    msg.attach(MIMEText(html_body, "html", "utf-8"))
    return msg


def _send_blocking(*, sender: str, password: str, server: str, port: int, msg: MIMEMultipart):
    """The blocking half. Runs in a worker thread, never on the event loop."""
    with smtplib.SMTP(server, port, timeout=10) as smtp:
        smtp.starttls()
        smtp.login(sender, password)
        smtp.sendmail(sender, msg["To"], msg.as_string())


async def send_otp_email(receiver_email: str, code: str, *, ttl_minutes: int) -> bool:
    """Email one code. Returns True if Gmail accepted it.

    Never raises on a delivery problem. The caller has already stored the code,
    and a failed send is a normal outcome it has to report to the user, not a
    crash. `MailNotConfiguredError` is the exception: that is a deployment
    mistake, not a delivery failure, so it is worth surfacing loudly.
    """
    settings = get_settings()
    sender = settings.sender_email
    password = settings.sender_password

    if not sender or not password:
        raise MailNotConfiguredError(
            "SENDER_EMAIL and SENDER_PASSWORD must be set to send an OTP. "
            "SENDER_PASSWORD has to be a Gmail App Password."
        )

    msg = _build_message(sender=sender, receiver=receiver_email, code=code, ttl_minutes=ttl_minutes)

    try:
        await asyncio.to_thread(
            _send_blocking,
            sender=sender,
            password=password,
            server=settings.smtp_server,
            port=settings.smtp_port,
            msg=msg,
        )
    except smtplib.SMTPAuthenticationError:
        # Almost always a normal account password where an App Password is
        # required, so say that rather than just "auth failed".
        logger.error(
            "OTP send rejected: SMTP login failed. SENDER_PASSWORD must be a "
            "Gmail App Password, not the account password."
        )
        return False
    except Exception:
        # Never log the code itself, and never log the recipient in full.
        logger.exception("OTP send failed for %s", mask_email(receiver_email))
        return False

    logger.info("OTP sent to %s", mask_email(receiver_email))
    return True


def mask_email(address: str) -> str:
    """m****ed@gmail.com — enough for a user to recognise their own inbox,
    not enough to hand someone else's address to an attacker.

    First character and last two, because one character was too little: the
    email channel tells a user which address a national ID is registered
    under, and they have to recognise it well enough to switch to it. "m*****"
    matches half their addresses.

    Short locals fall back to hiding everything after the first character.
    Revealing the last two of a three-letter name gives away the whole thing.
    """
    local, sep, domain = address.partition("@")
    if not sep or not local:
        return "***"

    if len(local) < 5:
        return f"{local[0]}{'*' * max(len(local) - 1, 1)}@{domain}"

    return f"{local[0]}{'*' * (len(local) - 3)}{local[-2:]}@{domain}"
