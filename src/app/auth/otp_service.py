"""Identity verification by emailed code.

The flow this exists for:

    1. Someone claims a national id and asks about their tickets, or asks to
       open one.
    2. If that id is on file we mail a code to the address we already hold for
       it. We never ask which email to use. The whole point is that the address
       comes from our records, not from the person claiming the identity.
    3. They paste the code back. If it matches we mark the chat verified.
    4. Ticket tools refuse to act until the chat is verified.

We tell the truth about whether an id is on file, and we never claim a code was
sent when none was. That does let someone probe ids to learn which are real,
which is a deliberate trade: the alternative was telling a legitimate user with
a typo that a code was on its way, and leaving them waiting for nothing.

Every rule lives here. The repository stores rows, this module decides what
they mean. Both entry points return a result object rather than raising,
because "wrong code" and "expired" are normal answers a chat has to relay, not
errors.

Time is passed in as `now` so tests can move the clock instead of sleeping.
"""

from __future__ import annotations

import logging
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import Enum

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.phone import phone_key
from app.mail.otp import mask_email, send_otp_email
from app.repositories import otp as otp_repo
from app.repositories import users as user_repo

logger = logging.getLogger(__name__)

_NO_RECORD = "This national ID has no record with us."

_NO_EMAIL_ON_FILE = (
    "We have a record for this ID but no email address on it, so we cannot "
    "send a verification code. Please contact ITI support."
)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def generate_code(length: int | None = None) -> str:
    """A numeric code. Uses `secrets`, not `random`.

    `random` is a Mersenne Twister: watch enough output and you can predict the
    rest. That is fine for shuffling and wrong for anything guarding an account.
    """
    digits = length if length is not None else get_settings().otp_length
    return "".join(str(secrets.randbelow(10)) for _ in range(digits))


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


class RequestOutcome(str, Enum):
    SENT = "sent"
    COOLDOWN = "cooldown"
    DAILY_CAP = "daily_cap"
    SEND_FAILED = "send_failed"
    UNKNOWN_USER = "unknown_user"
    NO_EMAIL_ON_FILE = "no_email_on_file"


@dataclass(frozen=True)
class RequestResult:
    outcome: RequestOutcome
    message: str
    masked_email: str | None = None
    retry_after_seconds: int | None = None

    @property
    def sent(self) -> bool:
        return self.outcome is RequestOutcome.SENT


class VerifyOutcome(str, Enum):
    OK = "ok"
    WRONG_CODE = "wrong_code"
    EXPIRED = "expired"
    TOO_MANY_ATTEMPTS = "too_many_attempts"
    NO_ACTIVE_CODE = "no_active_code"


@dataclass(frozen=True)
class VerifyResult:
    outcome: VerifyOutcome
    message: str
    attempts_left: int | None = None
    verified_until: datetime | None = None

    @property
    def ok(self) -> bool:
        return self.outcome is VerifyOutcome.OK


# ---------------------------------------------------------------------------
# Requesting a code
# ---------------------------------------------------------------------------


async def request_otp(
    session: AsyncSession,
    *,
    national_id: str,
    now: datetime | None = None,
) -> RequestResult:
    """Mail a fresh code to the address already on that national id's record.

    The caller never supplies the address. If it did, an impostor would simply
    give their own, receive the code, and pass. Verification only means anything
    when the destination comes from a source the claimant does not control.
    """
    settings = get_settings()
    now = now or _utc_now()

    user = await user_repo.get_user(session, national_id)
    if user is None:
        logger.info("OTP requested for a national id with no record")
        return RequestResult(RequestOutcome.UNKNOWN_USER, _NO_RECORD)

    if not user.email:
        logger.warning("OTP requested for %s but no email is on file", national_id)
        return RequestResult(RequestOutcome.NO_EMAIL_ON_FILE, _NO_EMAIL_ON_FILE)

    return await _issue_code(
        session, national_id=national_id, email=user.email, now=now, s=settings
    )


async def _issue_code(
    session: AsyncSession,
    *,
    national_id: str,
    email: str,
    now: datetime,
    s,
) -> RequestResult:
    """Cooldown, daily cap, generate, store, send. Shared by the first send and
    the automatic resend after an expiry.

    Both limits matter more now that we no longer ask for the email. Anyone who
    knows a national id can make us mail its owner, so without a cap we are a
    free way to flood a stranger's inbox, and our Gmail account gets suspended
    for it.
    """
    previous = await otp_repo.get_latest_code(session, national_id)
    if previous is not None:
        waited = (now - previous.created_at).total_seconds()
        if waited < s.otp_resend_cooldown_seconds:
            remaining = int(s.otp_resend_cooldown_seconds - waited)
            return RequestResult(
                RequestOutcome.COOLDOWN,
                f"A code was just sent. Please wait {remaining} seconds before asking again.",
                masked_email=mask_email(email),
                retry_after_seconds=remaining,
            )

    sent_today = await otp_repo.count_codes_since(
        session, national_id, since=now - timedelta(days=1)
    )
    if sent_today >= s.otp_max_per_day:
        logger.warning("OTP daily cap reached for %s", national_id)
        return RequestResult(
            RequestOutcome.DAILY_CAP,
            "Too many verification codes have been requested for this ID today. "
            "Please try again tomorrow, or contact ITI support.",
            masked_email=mask_email(email),
        )

    # Kill any older code first, so a resend does not leave two working codes.
    await otp_repo.invalidate_codes(session, national_id, at=now)

    code = generate_code(s.otp_length)
    await otp_repo.create_code(
        session,
        national_id=national_id,
        code=code,
        sent_to=email,
        expires_at=now + timedelta(minutes=s.otp_ttl_minutes),
    )

    delivered = await send_otp_email(email, code, ttl_minutes=s.otp_ttl_minutes)
    if not delivered:
        # The row exists but nobody can read the code, so retire it rather than
        # leaving a live code that will never be used.
        await otp_repo.invalidate_codes(session, national_id, at=now)
        return RequestResult(
            RequestOutcome.SEND_FAILED,
            "We could not send the verification email just now. Please try again in a moment.",
            masked_email=mask_email(email),
        )

    return RequestResult(
        RequestOutcome.SENT,
        f"A {s.otp_length}-digit code has been sent to the email associated with "
        f"your records, {mask_email(email)}. Please paste it here. "
        f"It expires in {s.otp_ttl_minutes} minutes.",
        masked_email=mask_email(email),
    )


# ---------------------------------------------------------------------------
# Checking a code
# ---------------------------------------------------------------------------


async def verify_otp(
    session: AsyncSession,
    *,
    thread_id: str,
    national_id: str,
    code: str,
    now: datetime | None = None,
) -> VerifyResult:
    """Check a code and, if it is right, mark this chat verified."""
    settings = get_settings()
    now = now or _utc_now()

    live = await otp_repo.get_latest_live_code(session, national_id)
    if live is None:
        return VerifyResult(
            VerifyOutcome.NO_ACTIVE_CODE,
            "There is no code waiting for you. Ask for a new one to continue.",
        )

    if now >= live.expires_at:
        return await _handle_expired(session, national_id=national_id, now=now, s=settings)

    if live.wrong_attempts >= settings.otp_max_attempts:
        await otp_repo.invalidate_codes(session, national_id, at=now)
        return VerifyResult(
            VerifyOutcome.TOO_MANY_ATTEMPTS,
            "Too many wrong attempts, so that code has been cancelled. "
            "Ask for a new one to try again.",
            attempts_left=0,
        )

    # compare_digest, not ==, so the time taken does not leak how much of the
    # code was right.
    if not secrets.compare_digest(live.code, code.strip()):
        used = await otp_repo.record_attempt(session, live.otp_id)
        left = max(settings.otp_max_attempts - used, 0)

        if left == 0:
            await otp_repo.invalidate_codes(session, national_id, at=now)
            return VerifyResult(
                VerifyOutcome.TOO_MANY_ATTEMPTS,
                "That code was wrong and you have no attempts left, so it has "
                "been cancelled. Ask for a new one.",
                attempts_left=0,
            )

        return VerifyResult(
            VerifyOutcome.WRONG_CODE,
            f"That code is not right. You have {left} attempt(s) left.",
            attempts_left=left,
        )

    await otp_repo.consume_code(session, live.otp_id, at=now)
    verified_until = now + timedelta(minutes=settings.otp_verified_ttl_minutes)
    await otp_repo.grant_verification(
        session,
        thread_id=thread_id,
        national_id=national_id,
        verified_until=verified_until,
    )

    return VerifyResult(
        VerifyOutcome.OK,
        "Thank you, your identity is verified. How can I help with your tickets?",
        verified_until=verified_until,
    )


async def _handle_expired(
    session: AsyncSession, *, national_id: str, now: datetime, s
) -> VerifyResult:
    """Expired codes get replaced automatically, which is what the flow asks
    for. The cooldown inside `_issue_code` is what stops someone triggering an
    endless stream of emails by guessing late on purpose."""
    await otp_repo.invalidate_codes(session, national_id, at=now)

    user = await user_repo.get_user(session, national_id)
    if user is None or not user.email:
        return VerifyResult(
            VerifyOutcome.EXPIRED,
            "That code has expired. Please ask for a new one.",
        )

    resend = await _issue_code(session, national_id=national_id, email=user.email, now=now, s=s)
    if not resend.sent:
        return VerifyResult(
            VerifyOutcome.EXPIRED,
            f"That code has expired. {resend.message}",
        )

    return VerifyResult(
        VerifyOutcome.EXPIRED,
        f"That code has expired. We have sent a new one to {resend.masked_email}. "
        f"Please send it within {s.otp_ttl_minutes} minutes.",
    )


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------


async def is_verified(
    session: AsyncSession,
    *,
    thread_id: str,
    national_id: str,
    now: datetime | None = None,
) -> bool:
    """Whether this chat may see this user's data right now.

    Ticket tools must call this themselves. Leaving it to the model is not a
    control: told confidently enough that it already checked, a model will
    happily carry on and hand over someone else's tickets.
    """
    now = now or _utc_now()

    grant = await otp_repo.get_verification(session, thread_id=thread_id, national_id=national_id)
    if grant is None:
        return False

    return now < grant.verified_until


async def verify_by_phone(session: AsyncSession, *, thread_id: str, phone: str) -> str | None:
    """Verify a chat from the number it arrived on, with no code.

    WhatsApp and voice both hand us a number the transport already
    authenticated, and that number is on the ITI record as `mobile_no`. Sending
    a code to the very channel the message came from would prove nothing that
    holding the line does not already prove -- so a recognised number is
    verified outright.

    Returns the national id when the number is on record, None otherwise. None
    is not a failure: it means the normal National ID + OTP flow still applies.

    The same TTL as a passed code, from one setting, so there is a single answer
    to "how long does verification last" rather than one per channel.
    """
    if phone_key(phone) is None:
        return None

    user = await user_repo.get_user_by_phone(session, phone)
    if user is None:
        return None

    verified_until = datetime.now(UTC) + timedelta(minutes=get_settings().otp_verified_ttl_minutes)
    await otp_repo.grant_verification(
        session,
        thread_id=thread_id,
        national_id=user.user_national_id,
        verified_until=verified_until,
    )

    logger.info("Thread %s verified by phone for %s", thread_id, user.user_national_id)
    return user.user_national_id
