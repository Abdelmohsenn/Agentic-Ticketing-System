"""OTP repository.

Two tables, two clocks:

    otp_codes          a code we emailed. Dies in minutes.
    otp_verifications  a chat that passed a code. Lasts much longer.

This module only stores and fetches rows. It does not decide whether a code has
expired, how many attempts are too many, or how long being verified lasts.
Those are rules, and they live in the OTP service, so all the policy sits in one
readable place instead of being spread across queries here.

Same contract as the other repositories: session first, flush never commit,
constraint failures come back as domain errors.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from sqlalchemy import func, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import OtpCodeTable, OtpVerificationTable
from app.repositories.errors import (
    FOREIGN_KEY_VIOLATION,
    UserNotFoundError,
    sqlstate,
)

# Newest first, on the timestamp alone. There used to be an otp_id tiebreak
# here, because two rows written in one transaction share a now() value and
# would otherwise come back in arbitrary order. otp_id is a random UUID now and
# cannot break that tie, so the fix moved into the column itself: created_at
# defaults to clock_timestamp(), which advances within a transaction. Order the
# tiebreak protected is preserved; see the note on the model.
_NEWEST_FIRST = (OtpCodeTable.created_at.desc(),)


# ---------------------------------------------------------------------------
# Codes
# ---------------------------------------------------------------------------


async def create_code(
    session: AsyncSession,
    *,
    national_id: str,
    code: str,
    sent_to: str,
    expires_at: datetime,
) -> OtpCodeTable:
    """Store a code we just emailed.

    Raises `UserNotFoundError` if the national id has no row. We do not invent a
    stub user, same reason as tickets: an unknown owner means something went
    wrong upstream and inventing data hides it.
    """
    row = OtpCodeTable(
        user_national_id=national_id,
        code=code,
        sent_to=sent_to,
        expires_at=expires_at,
    )

    # add and flush both inside the savepoint. Adding first would let a failed
    # flush kill the outer transaction and leave the caller's session dead.
    try:
        async with session.begin_nested():
            session.add(row)
            await session.flush()
    except IntegrityError as exc:
        if sqlstate(exc) == FOREIGN_KEY_VIOLATION:
            raise UserNotFoundError(national_id) from exc
        raise

    return row


async def get_latest_code(session: AsyncSession, national_id: str) -> OtpCodeTable | None:
    """The most recent code for this user, used or not, expired or not.

    Used for the resend cooldown, which cares about when we last sent
    something, not whether it still works.
    """
    stmt = (
        select(OtpCodeTable)
        .where(OtpCodeTable.user_national_id == national_id)
        .order_by(*_NEWEST_FIRST)
        .limit(1)
    )
    return (await session.execute(stmt)).scalar_one_or_none()


async def get_latest_live_code(session: AsyncSession, national_id: str) -> OtpCodeTable | None:
    """The most recent code that has not been used or cancelled yet.

    Expiry is deliberately not filtered here. An expired code and no code at all
    need different messages to the user, so the service must be able to tell
    them apart. Filtering by expiry here would collapse both into None.
    """
    stmt = (
        select(OtpCodeTable)
        .where(
            OtpCodeTable.user_national_id == national_id,
            OtpCodeTable.consumed_at.is_(None),
        )
        .order_by(*_NEWEST_FIRST)
        .limit(1)
    )
    return (await session.execute(stmt)).scalar_one_or_none()


async def count_codes_since(session: AsyncSession, national_id: str, *, since: datetime) -> int:
    """How many codes we have sent this user since the given moment.

    Counts every code, used or not, because the cost being capped is the email
    we sent, not whether anyone read it.
    """
    stmt = (
        select(func.count())
        .select_from(OtpCodeTable)
        .where(
            OtpCodeTable.user_national_id == national_id,
            OtpCodeTable.created_at >= since,
        )
    )
    return (await session.execute(stmt)).scalar_one()


async def record_attempt(session: AsyncSession, otp_id: uuid.UUID) -> int:
    """Count one wrong guess. Returns the new total.

    Done as a single UPDATE rather than read, add one, write. Two guesses
    arriving at once would otherwise both read the same number and write the
    same number back, losing a count and widening the guess limit.
    """
    stmt = (
        update(OtpCodeTable)
        .where(OtpCodeTable.otp_id == otp_id)
        .values(wrong_attempts=OtpCodeTable.wrong_attempts + 1)
        .returning(OtpCodeTable.wrong_attempts)
    )
    total = (await session.execute(stmt)).scalar_one()
    await session.flush()
    return total


async def consume_code(session: AsyncSession, otp_id: uuid.UUID, *, at: datetime) -> bool:
    """Mark a code used so it cannot work twice.

    Returns False if it was already consumed. The WHERE clause does the check,
    so two requests racing on the same code cannot both win.
    """
    stmt = (
        update(OtpCodeTable)
        .where(OtpCodeTable.otp_id == otp_id, OtpCodeTable.consumed_at.is_(None))
        .values(consumed_at=at)
    )
    result = await session.execute(stmt)
    await session.flush()
    return result.rowcount == 1


async def invalidate_codes(session: AsyncSession, national_id: str, *, at: datetime) -> int:
    """Cancel every live code for this user. Returns how many were cancelled.

    Called before issuing a new code, so a user only ever has one working code.
    Without this an old code stays valid after a resend.
    """
    stmt = (
        update(OtpCodeTable)
        .where(
            OtpCodeTable.user_national_id == national_id,
            OtpCodeTable.consumed_at.is_(None),
        )
        .values(consumed_at=at)
    )
    result = await session.execute(stmt)
    await session.flush()
    return result.rowcount


# ---------------------------------------------------------------------------
# Verifications
# ---------------------------------------------------------------------------


async def grant_verification(
    session: AsyncSession,
    *,
    thread_id: str,
    national_id: str,
    verified_until: datetime,
) -> OtpVerificationTable:
    """Mark this chat as verified for this user until the given time.

    An upsert, so verifying again in the same chat extends the window instead of
    failing on the unique constraint or leaving two rows to disagree.
    """
    stmt = pg_insert(OtpVerificationTable).values(
        thread_id=thread_id,
        user_national_id=national_id,
        verified_until=verified_until,
    )
    stmt = stmt.on_conflict_do_update(
        constraint="uq_otp_verifications_thread_user",
        set_={
            "verified_until": stmt.excluded.verified_until,
            "verified_at": stmt.excluded.verified_at,
        },
    ).returning(OtpVerificationTable)

    try:
        async with session.begin_nested():
            row = (await session.execute(stmt)).scalar_one()
            await session.flush()
    except IntegrityError as exc:
        if sqlstate(exc) == FOREIGN_KEY_VIOLATION:
            raise UserNotFoundError(national_id) from exc
        raise

    return row


async def get_verification(
    session: AsyncSession, *, thread_id: str, national_id: str
) -> OtpVerificationTable | None:
    """The verification row for this chat and user, expired or not.

    Expiry is left to the service, same reason as `get_latest_live_code`.
    """
    stmt = select(OtpVerificationTable).where(
        OtpVerificationTable.thread_id == thread_id,
        OtpVerificationTable.user_national_id == national_id,
    )
    return (await session.execute(stmt)).scalar_one_or_none()


async def revoke_verification(session: AsyncSession, *, thread_id: str, national_id: str) -> bool:
    """Drop a verification early. Returns False if there was nothing to drop."""
    row = await get_verification(session, thread_id=thread_id, national_id=national_id)
    if row is None:
        return False

    await session.delete(row)
    await session.flush()
    return True
