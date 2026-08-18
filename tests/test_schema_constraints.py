"""Schema-level guarantees, tested against real Postgres.

These deliberately bypass the repository layer and, in most cases, the ORM as
well. The ORM will happily emulate a cascade in Python by loading children and
deleting them one by one — which means an ORM-level test passes even if
`ON DELETE CASCADE` was never applied to the table. Every cascade test here
issues raw SQL so it is the *database* being asserted on, not SQLAlchemy.

Trimmed when tickets, chats, messages and chat_summaries were dropped. What is
left covers `users`, which we no longer write to but still read on every OTP,
and the two OTP tables. The new `inquiries` and `user_summaries` tables are not
covered yet — that lands with the test suite rewrite.
"""

from __future__ import annotations

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import OtpCodeTable, UserTable
from app.repositories.errors import (
    FOREIGN_KEY_VIOLATION,
    NOT_NULL_VIOLATION,
    UNIQUE_VIOLATION,
    sqlstate,
)
from tests.helpers import MISSING_NATIONAL_ID, make_otp_code, make_user


async def _expect_integrity_error(session: AsyncSession, row: object) -> IntegrityError:
    """Add `row`, flush inside a savepoint, and return the IntegrityError.

    The savepoint keeps the session usable afterwards, so a test can make
    several assertions in sequence.
    """
    with pytest.raises(IntegrityError) as exc_info:
        async with session.begin_nested():
            session.add(row)
            await session.flush()

    return exc_info.value


async def _count(session: AsyncSession, table: str) -> int:
    return (await session.execute(text(f"SELECT count(*) FROM {table}"))).scalar_one()


# ---------------------------------------------------------------------------
# NOT NULL
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("column", ["first_name", "last_name", "mobile_no"])
async def test_users_required_columns_reject_null(session: AsyncSession, column: str) -> None:
    row = make_user()
    setattr(row, column, None)

    exc = await _expect_integrity_error(session, row)
    assert sqlstate(exc) == NOT_NULL_VIOLATION
    assert column in str(exc.orig)


async def test_users_grad_date_is_optional(session: AsyncSession) -> None:
    """The one nullable column on users — asserted so a future NOT NULL is a
    deliberate decision rather than an accident."""
    row = make_user(grad_date=None)
    session.add(row)
    await session.flush()

    assert row.grad_date is None


# ---------------------------------------------------------------------------
# Uniqueness
# ---------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore::sqlalchemy.exc.SAWarning")
async def test_users_primary_key_is_unique(session: AsyncSession, user: UserTable) -> None:
    duplicate = make_user(user.user_national_id, mobile_no="+201150009999")

    exc = await _expect_integrity_error(session, duplicate)
    assert sqlstate(exc) == UNIQUE_VIOLATION


async def test_users_mobile_no_is_unique(session: AsyncSession, user: UserTable) -> None:
    """Covered by the uq_users_mobile_no constraint added in a1c4e7b93d20."""
    duplicate = make_user("29905052345678", mobile_no=user.mobile_no)

    exc = await _expect_integrity_error(session, duplicate)
    assert sqlstate(exc) == UNIQUE_VIOLATION
    assert "uq_users_mobile_no" in str(exc.orig)


# ---------------------------------------------------------------------------
# Foreign keys
# ---------------------------------------------------------------------------


async def test_otp_codes_require_an_existing_user(session: AsyncSession) -> None:
    row = make_otp_code(MISSING_NATIONAL_ID)

    exc = await _expect_integrity_error(session, row)
    assert sqlstate(exc) == FOREIGN_KEY_VIOLATION


# ---------------------------------------------------------------------------
# Cascades — raw SQL, so it is the database being asserted on
# ---------------------------------------------------------------------------


async def test_deleting_a_user_cascades_to_their_otp_rows(
    session: AsyncSession,
    user: UserTable,
    otp_code: OtpCodeTable,
) -> None:
    assert await _count(session, "otp_codes") == 1

    await session.execute(
        text("DELETE FROM users WHERE user_national_id = :nid"),
        {"nid": user.user_national_id},
    )
    await session.flush()

    assert await _count(session, "otp_codes") == 0


# ---------------------------------------------------------------------------
# Column widths
# ---------------------------------------------------------------------------


STRING_TOO_LONG = "22001"


async def test_national_id_longer_than_14_is_rejected(
    session: AsyncSession,
) -> None:
    """varchar(14) — Postgres errors rather than silently truncating."""
    row = make_user("1" * 15)

    with pytest.raises(DBAPIError) as exc_info:
        async with session.begin_nested():
            session.add(row)
            await session.flush()

    assert sqlstate(exc_info.value) == STRING_TOO_LONG


async def test_mobile_no_longer_than_15_is_rejected(session: AsyncSession) -> None:
    row = make_user(mobile_no="+" + "9" * 16)

    with pytest.raises(DBAPIError) as exc_info:
        async with session.begin_nested():
            session.add(row)
            await session.flush()

    assert sqlstate(exc_info.value) == STRING_TOO_LONG


# ---------------------------------------------------------------------------
# Server defaults
# ---------------------------------------------------------------------------


async def test_otp_primary_keys_default_to_a_uuid(
    session: AsyncSession, otp_code: OtpCodeTable
) -> None:
    """gen_random_uuid() fills the key, so nothing app-side has to."""
    import uuid

    assert isinstance(otp_code.otp_id, uuid.UUID)


async def test_otp_created_at_advances_within_one_transaction(
    session: AsyncSession, user: UserTable
) -> None:
    """created_at uses clock_timestamp(), not now().

    "Newest code for this user" orders on created_at alone now that the key is
    a random UUID and cannot break a tie. now() returns the transaction start
    time, so two codes written together would tie and the older one could come
    back as the newest.
    """
    first = make_otp_code(user.user_national_id, code="111111")
    session.add(first)
    await session.flush()

    second = make_otp_code(user.user_national_id, code="222222")
    session.add(second)
    await session.flush()

    await session.refresh(first)
    await session.refresh(second)

    assert first.created_at != second.created_at
