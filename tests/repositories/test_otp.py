"""OTP repository tests.

The repository stores and fetches. It does not enforce expiry or attempt
limits, so these tests check that an expired code still comes back and that the
caller is left to judge it. Tests for the rules themselves belong with the OTP
service once it exists.
"""

from __future__ import annotations

from datetime import timedelta

import pytest
from sqlalchemy import text

from app.models import OtpCodeTable, UserTable
from app.repositories import otp as otp_repo
from app.repositories import users as user_repo
from app.repositories.errors import UserNotFoundError
from tests.helpers import (
    EMAIL,
    MISSING_NATIONAL_ID,
    NATIONAL_ID,
    make_otp_code,
    utc_now,
)

THREAD = "web-session-1"


# ---------------------------------------------------------------------------
# create_code
# ---------------------------------------------------------------------------


async def test_create_code_stores_the_row(session, user: UserTable):
    row = await otp_repo.create_code(
        session,
        national_id=user.user_national_id,
        code="482913",
        sent_to=EMAIL,
        expires_at=utc_now() + timedelta(minutes=5),
    )

    assert row.otp_id is not None
    assert row.code == "482913"
    assert row.sent_to == EMAIL
    assert row.attempts == 0
    assert row.consumed_at is None


async def test_create_code_for_unknown_user_is_rejected(session):
    """A code for a user who does not exist must not be stored.

    An unresolvable owner means identity resolution went wrong upstream. The
    ticket repository refuses the same way rather than inventing a stub user.
    """
    with pytest.raises(UserNotFoundError):
        await otp_repo.create_code(
            session,
            national_id=MISSING_NATIONAL_ID,
            code="482913",
            sent_to=EMAIL,
            expires_at=utc_now() + timedelta(minutes=5),
        )


async def test_session_survives_a_rejected_code(session, user: UserTable):
    """The savepoint must leave the session usable after the failure.

    If create_code added the row outside begin_nested, the failed flush would
    deactivate the outer transaction and this second call would blow up too.
    """
    with pytest.raises(UserNotFoundError):
        await otp_repo.create_code(
            session,
            national_id=MISSING_NATIONAL_ID,
            code="111111",
            sent_to=EMAIL,
            expires_at=utc_now() + timedelta(minutes=5),
        )

    row = await otp_repo.create_code(
        session,
        national_id=user.user_national_id,
        code="222222",
        sent_to=EMAIL,
        expires_at=utc_now() + timedelta(minutes=5),
    )
    assert row.otp_id is not None


# ---------------------------------------------------------------------------
# Reading codes back
# ---------------------------------------------------------------------------


async def test_no_codes_returns_none(session, user: UserTable):
    assert await otp_repo.get_latest_code(session, user.user_national_id) is None
    assert await otp_repo.get_latest_live_code(session, user.user_national_id) is None


async def test_latest_code_wins_when_timestamps_tie(session, user: UserTable):
    """Three codes written in one transaction share a created_at.

    Postgres now() is the time the transaction started, so server_default gives
    all three the same value. Ordering on created_at alone would return an
    arbitrary row. The newest must still win.
    """
    for code in ("111111", "222222", "333333"):
        session.add(make_otp_code(user.user_national_id, code=code))
    await session.flush()

    latest = await otp_repo.get_latest_code(session, user.user_national_id)
    assert latest is not None
    assert latest.code == "333333"


async def test_live_code_ignores_consumed_ones(session, user: UserTable):
    used = make_otp_code(user.user_national_id, code="111111")
    session.add(used)
    await session.flush()
    await otp_repo.consume_code(session, used.otp_id, at=utc_now())

    assert await otp_repo.get_latest_live_code(session, user.user_national_id) is None
    # Still the newest overall, consumed or not.
    latest = await otp_repo.get_latest_code(session, user.user_national_id)
    assert latest is not None and latest.code == "111111"


async def test_expired_code_is_still_returned(session, user: UserTable):
    """Expiry is the service's call, not the repository's.

    An expired code and no code at all need different messages to the user, so
    filtering expiry here would collapse both cases into None.
    """
    dead = make_otp_code(user.user_national_id, expires_in=timedelta(minutes=-1))
    session.add(dead)
    await session.flush()

    found = await otp_repo.get_latest_live_code(session, user.user_national_id)
    assert found is not None
    assert found.expires_at < utc_now()


async def test_codes_do_not_leak_between_users(
    session, user: UserTable, other_user: UserTable
):
    session.add(make_otp_code(user.user_national_id, code="111111"))
    await session.flush()

    assert await otp_repo.get_latest_code(session, other_user.user_national_id) is None


# ---------------------------------------------------------------------------
# Attempts and consumption
# ---------------------------------------------------------------------------


async def test_record_attempt_counts_up(session, otp_code: OtpCodeTable):
    assert await otp_repo.record_attempt(session, otp_code.otp_id) == 1
    assert await otp_repo.record_attempt(session, otp_code.otp_id) == 2
    assert await otp_repo.record_attempt(session, otp_code.otp_id) == 3


async def test_a_code_can_only_be_consumed_once(session, otp_code: OtpCodeTable):
    """Second use must fail, or a leaked code works forever."""
    assert await otp_repo.consume_code(session, otp_code.otp_id, at=utc_now()) is True
    assert await otp_repo.consume_code(session, otp_code.otp_id, at=utc_now()) is False


async def test_invalidate_cancels_every_live_code(session, user: UserTable):
    """Resending must kill the old code, otherwise both keep working."""
    for code in ("111111", "222222"):
        session.add(make_otp_code(user.user_national_id, code=code))
    await session.flush()

    cancelled = await otp_repo.invalidate_codes(
        session, user.user_national_id, at=utc_now()
    )

    assert cancelled == 2
    assert await otp_repo.get_latest_live_code(session, user.user_national_id) is None


async def test_invalidate_leaves_other_users_alone(
    session, user: UserTable, other_user: UserTable
):
    session.add(make_otp_code(user.user_national_id, code="111111"))
    session.add(make_otp_code(other_user.user_national_id, code="222222"))
    await session.flush()

    await otp_repo.invalidate_codes(session, user.user_national_id, at=utc_now())

    survivor = await otp_repo.get_latest_live_code(session, other_user.user_national_id)
    assert survivor is not None and survivor.code == "222222"


async def test_invalidate_with_nothing_live_returns_zero(session, user: UserTable):
    assert (
        await otp_repo.invalidate_codes(session, user.user_national_id, at=utc_now())
        == 0
    )


# ---------------------------------------------------------------------------
# Verifications
# ---------------------------------------------------------------------------


async def test_grant_verification_stores_the_window(session, user: UserTable):
    until = utc_now() + timedelta(minutes=30)

    row = await otp_repo.grant_verification(
        session,
        thread_id=THREAD,
        national_id=user.user_national_id,
        verified_until=until,
    )

    assert row.thread_id == THREAD
    assert row.verified_until == until


async def test_verifying_twice_updates_one_row(session, user: UserTable):
    """The same chat verifying again must extend the window, not add a row.

    Two rows for one chat could disagree about when verification ends.
    """
    first = utc_now() + timedelta(minutes=5)
    second = utc_now() + timedelta(minutes=60)

    await otp_repo.grant_verification(
        session,
        thread_id=THREAD,
        national_id=user.user_national_id,
        verified_until=first,
    )
    await otp_repo.grant_verification(
        session,
        thread_id=THREAD,
        national_id=user.user_national_id,
        verified_until=second,
    )

    count = await session.scalar(
        text("SELECT count(*) FROM otp_verifications WHERE thread_id = :t"),
        {"t": THREAD},
    )
    assert count == 1

    row = await otp_repo.get_verification(
        session, thread_id=THREAD, national_id=user.user_national_id
    )
    assert row is not None and row.verified_until == second


async def test_verification_is_per_chat(session, user: UserTable):
    """Verifying in one chat must not verify another one."""
    await otp_repo.grant_verification(
        session,
        thread_id=THREAD,
        national_id=user.user_national_id,
        verified_until=utc_now() + timedelta(minutes=30),
    )

    other = await otp_repo.get_verification(
        session, thread_id="whatsapp-session-9", national_id=user.user_national_id
    )
    assert other is None


async def test_grant_verification_for_unknown_user_is_rejected(session):
    with pytest.raises(UserNotFoundError):
        await otp_repo.grant_verification(
            session,
            thread_id=THREAD,
            national_id=MISSING_NATIONAL_ID,
            verified_until=utc_now() + timedelta(minutes=30),
        )


async def test_expired_verification_is_still_returned(session, user: UserTable):
    """Same split as codes: the service decides whether the window has passed."""
    await otp_repo.grant_verification(
        session,
        thread_id=THREAD,
        national_id=user.user_national_id,
        verified_until=utc_now() - timedelta(minutes=1),
    )

    row = await otp_repo.get_verification(
        session, thread_id=THREAD, national_id=user.user_national_id
    )
    assert row is not None
    assert row.verified_until < utc_now()


async def test_revoke_verification_reports_whether_it_removed_anything(
    session, user: UserTable
):
    await otp_repo.grant_verification(
        session,
        thread_id=THREAD,
        national_id=user.user_national_id,
        verified_until=utc_now() + timedelta(minutes=30),
    )

    assert (
        await otp_repo.revoke_verification(
            session, thread_id=THREAD, national_id=user.user_national_id
        )
        is True
    )
    assert (
        await otp_repo.revoke_verification(
            session, thread_id=THREAD, national_id=user.user_national_id
        )
        is False
    )


# ---------------------------------------------------------------------------
# Cascades. Raw SQL on purpose: SQLAlchemy emulates cascades in Python, so an
# ORM-level delete would pass even with the database constraint missing.
# ---------------------------------------------------------------------------


async def test_deleting_a_user_removes_their_otp_rows(session, user: UserTable):
    national_id = user.user_national_id
    session.add(make_otp_code(national_id))
    await otp_repo.grant_verification(
        session,
        thread_id=THREAD,
        national_id=national_id,
        verified_until=utc_now() + timedelta(minutes=30),
    )
    await session.flush()
    session.expunge_all()

    await session.execute(
        text("DELETE FROM users WHERE user_national_id = :nid"), {"nid": national_id}
    )

    codes = await session.scalar(
        text("SELECT count(*) FROM otp_codes WHERE user_national_id = :nid"),
        {"nid": national_id},
    )
    grants = await session.scalar(
        text("SELECT count(*) FROM otp_verifications WHERE user_national_id = :nid"),
        {"nid": national_id},
    )
    assert codes == 0
    assert grants == 0


# ---------------------------------------------------------------------------
# The users.email column
# ---------------------------------------------------------------------------


async def test_email_is_optional(session):
    """Nullable on purpose. Old rows have none and not every ITI record has one.

    A user without an email cannot be sent a code, which the service has to
    report rather than crash on.
    """
    created = await user_repo.create_user(
        session,
        national_id="30001019876543",
        first_name="Sara",
        last_name="Ali",
        mobile_no="+201150000077",
    )
    assert created.email is None


async def test_create_user_stores_an_email(session):
    created = await user_repo.create_user(
        session,
        national_id="30001019876544",
        first_name="Sara",
        last_name="Ali",
        mobile_no="+201150000078",
        email="sara.ali@example.com",
    )
    assert created.email == "sara.ali@example.com"


async def test_email_can_be_added_later(session, user: UserTable):
    """The realistic path: rows exist first, emails get backfilled."""
    await user_repo.update_user(
        session, user.user_national_id, email="new.address@example.com"
    )

    refreshed = await user_repo.get_user(session, user.user_national_id)
    assert refreshed is not None
    assert refreshed.email == "new.address@example.com"


async def test_two_users_may_share_an_email(session, user: UserTable):
    """Not unique by design. A shared family inbox is real, and a code is bound
    to the national id rather than the address it was mailed to."""
    second = await user_repo.create_user(
        session,
        national_id="30001019876545",
        first_name="Mona",
        last_name="Ali",
        mobile_no="+201150000079",
        email=EMAIL,
    )

    assert second.email == user.email == EMAIL


async def test_national_id_still_has_to_be_unique(session, user: UserTable):
    """Guard against the email column loosening the primary key by accident.

    The user is expunged first so the duplicate is caught by Postgres, not by
    SQLAlchemy's identity map. Without that, the session already holds a row
    with this primary key, and it complains before any SQL is sent. The test
    would then pass even if the database had no constraint at all, which is the
    same reason the cascade tests here use raw SQL.
    """
    from app.repositories.errors import DuplicateUserError

    session.expunge(user)

    with pytest.raises(DuplicateUserError):
        await user_repo.create_user(
            session,
            national_id=NATIONAL_ID,
            first_name="Impostor",
            last_name="Person",
            mobile_no="+201150000088",
            email="impostor@example.com",
        )
