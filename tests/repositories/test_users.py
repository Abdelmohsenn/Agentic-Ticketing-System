"""Behaviour of app.repositories.users."""

from __future__ import annotations

from datetime import date

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import UserSummaryTable, UserTable
from app.repositories import users
from app.repositories.errors import DuplicateUserError, UserNotFoundError
from tests.helpers import MISSING_NATIONAL_ID, NATIONAL_ID, OTHER_NATIONAL_ID


async def test_create_user_persists(session: AsyncSession) -> None:
    created = await users.create_user(
        session,
        national_id=NATIONAL_ID,
        first_name="Nour",
        last_name="Hassan",
        mobile_no="+201150000001",
    )

    assert created.user_national_id == NATIONAL_ID

    fetched = await users.get_user(session, NATIONAL_ID)
    assert fetched is not None
    assert fetched.first_name == "Nour"
    assert fetched.grad_date is None


async def test_create_user_with_grad_date(session: AsyncSession) -> None:
    created = await users.create_user(
        session,
        national_id=NATIONAL_ID,
        first_name="Nour",
        last_name="Hassan",
        mobile_no="+201150000001",
        grad_date=date(2025, 7, 1),
    )

    assert created.grad_date == date(2025, 7, 1)


async def test_get_user_returns_none_when_absent(session: AsyncSession) -> None:
    assert await users.get_user(session, MISSING_NATIONAL_ID) is None


async def test_get_user_or_raise_raises(session: AsyncSession) -> None:
    with pytest.raises(UserNotFoundError) as exc:
        await users.get_user_or_raise(session, MISSING_NATIONAL_ID)

    assert exc.value.national_id == MISSING_NATIONAL_ID


async def test_get_user_by_mobile(session: AsyncSession, user: UserTable) -> None:
    found = await users.get_user_by_mobile(session, user.mobile_no)
    assert found is not None
    assert found.user_national_id == user.user_national_id

    assert await users.get_user_by_mobile(session, "+209999999999") is None


async def test_user_exists(session: AsyncSession, user: UserTable) -> None:
    assert await users.user_exists(session, user.user_national_id) is True
    assert await users.user_exists(session, MISSING_NATIONAL_ID) is False


async def test_list_users_orders_and_paginates(
    session: AsyncSession, user: UserTable, other_user: UserTable
) -> None:
    all_rows = await users.list_users(session)
    assert [u.user_national_id for u in all_rows] == sorted([NATIONAL_ID, OTHER_NATIONAL_ID])

    first_page = await users.list_users(session, limit=1)
    assert len(first_page) == 1

    second_page = await users.list_users(session, limit=1, offset=1)
    assert len(second_page) == 1
    assert first_page[0].user_national_id != second_page[0].user_national_id


async def test_update_user_patches_only_given_fields(
    session: AsyncSession, user: UserTable
) -> None:
    original_last_name = user.last_name

    updated = await users.update_user(session, user.user_national_id, first_name="Nourhan")

    assert updated.first_name == "Nourhan"
    assert updated.last_name == original_last_name


async def test_update_user_raises_when_absent(session: AsyncSession) -> None:
    with pytest.raises(UserNotFoundError):
        await users.update_user(session, MISSING_NATIONAL_ID, first_name="Ghost")


@pytest.mark.filterwarnings("ignore::sqlalchemy.exc.SAWarning")
async def test_create_user_rejects_duplicate_national_id(
    session: AsyncSession, user: UserTable
) -> None:
    """SAWarning is expected: we deliberately build a second instance with a
    primary key already in the identity map."""
    with pytest.raises(DuplicateUserError):
        await users.create_user(
            session,
            national_id=user.user_national_id,
            first_name="Someone",
            last_name="Else",
            mobile_no="+201150009999",
        )


async def test_create_user_rejects_duplicate_mobile(session: AsyncSession, user: UserTable) -> None:
    with pytest.raises(DuplicateUserError):
        await users.create_user(
            session,
            national_id=OTHER_NATIONAL_ID,
            first_name="Someone",
            last_name="Else",
            mobile_no=user.mobile_no,
        )


async def test_update_user_rejects_duplicate_mobile(
    session: AsyncSession, user: UserTable, other_user: UserTable
) -> None:
    with pytest.raises(DuplicateUserError):
        await users.update_user(session, other_user.user_national_id, mobile_no=user.mobile_no)


@pytest.mark.filterwarnings("ignore::sqlalchemy.exc.SAWarning")
async def test_session_survives_duplicate_error(session: AsyncSession, user: UserTable) -> None:
    """A rejected write must not poison the session.

    This is what the savepoint in the repository buys: the caller can catch
    DuplicateUserError and carry on in the same transaction.
    """
    with pytest.raises(DuplicateUserError):
        await users.create_user(
            session,
            national_id=user.user_national_id,
            first_name="Dup",
            last_name="Licate",
            mobile_no="+201150008888",
        )

    recovered = await users.create_user(
        session,
        national_id=OTHER_NATIONAL_ID,
        first_name="Omar",
        last_name="Fathy",
        mobile_no="+201150007777",
    )
    assert recovered.user_national_id == OTHER_NATIONAL_ID


async def test_delete_user(session: AsyncSession, user: UserTable) -> None:
    assert await users.delete_user(session, user.user_national_id) is True
    assert await users.get_user(session, user.user_national_id) is None


async def test_delete_user_returns_false_when_absent(session: AsyncSession) -> None:
    assert await users.delete_user(session, MISSING_NATIONAL_ID) is False


async def test_delete_user_removes_dependent_rows(session: AsyncSession, user: UserTable) -> None:
    """Deleting through the repository clears the rolling summary by cascade.
    Tickets live in Zoho now, not in this database, so there is nothing local
    to clean up for them. OTP cascade is covered separately in
    tests/test_schema_constraints.py."""
    session.add(UserSummaryTable(user_national_id=user.user_national_id, summary="..."))
    await session.flush()

    await users.delete_user(session, user.user_national_id)

    remaining = (
        await session.execute(text("SELECT count(*) FROM user_summaries"))
    ).scalar_one()
    assert remaining == 0, "user_summaries still has rows after the user was deleted"
