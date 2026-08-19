"""User repository.

READ-ONLY from application code. `users` stands in for ITI's own users table,
which we do not own, so nothing under `src/` may insert, update or delete a
row here. `create_user`, `update_user` and `delete_user` remain for test
fixtures and are not to be called from a production path.

The last writer was the Zoho adapter, which created a stub user for anyone
filing a ticket, because `tickets.user_national_id` was a foreign key. That
table is gone and so is the write. A person with no row here can still open a
ticket; they are a one-time submitter and are stored nowhere on our side.

Being in this table is what makes someone verifiable: `request_otp` sends a
code to the email on their row, so only these people can read ticket history.

Every function takes the session as its first argument and flushes rather than
commits — the caller owns the transaction boundary (see `app.core.db.session_scope`
or the FastAPI `get_session` dependency). That keeps several repository calls
composable inside one unit of work.

Writes that can trip a constraint run inside a savepoint, so a raised
`DuplicateUserError` leaves the session usable instead of poisoned.
"""

from __future__ import annotations

from datetime import date

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.phone import PHONE_KEY_LENGTH, phone_key
from app.models import UserTable
from app.repositories.errors import (
    UNIQUE_VIOLATION,
    DuplicateUserError,
    UserNotFoundError,
    sqlstate,
)


async def create_user(
    session: AsyncSession,
    *,
    national_id: str,
    first_name: str,
    last_name: str,
    mobile_no: str,
    grad_date: date | None = None,
    email: str | None = None,
) -> UserTable:
    """Insert a new user.

    Raises `DuplicateUserError` if the national_id or mobile_no is taken.

    `email` is optional and not unique. It is where an OTP gets sent, so a user
    without one cannot verify their identity.
    """
    user = UserTable(
        user_national_id=national_id,
        first_name=first_name,
        last_name=last_name,
        mobile_no=mobile_no,
        grad_date=grad_date,
        email=email,
    )

    # Both the add and the flush must sit inside the savepoint. Adding first
    # would let the failed flush deactivate the outer transaction, leaving the
    # caller's session unusable.
    try:
        async with session.begin_nested():
            session.add(user)
            await session.flush()
    except IntegrityError as exc:
        if sqlstate(exc) == UNIQUE_VIOLATION:
            raise DuplicateUserError(
                f"user {national_id!r} or mobile {mobile_no!r} already exists"
            ) from exc
        raise

    return user


async def get_user(session: AsyncSession, national_id: str) -> UserTable | None:
    return await session.get(UserTable, national_id)

async def get_user_by_email(session: AsyncSession, email: str) -> UserTable | None:
    stmt = select(UserTable).where(UserTable.email == email)
    return (await session.execute(stmt)).scalar_one_or_none()

async def get_user_by_email_or_raise(session: AsyncSession, email: str) -> UserTable:
    user = await get_user_by_email(session, email)
    if user is None:
        raise UserNotFoundError(email)
    return user

async def get_user_or_raise(session: AsyncSession, national_id: str) -> UserTable:
    user = await session.get(UserTable, national_id)
    if user is None:
        raise UserNotFoundError(national_id)
    return user


async def get_user_by_mobile(session: AsyncSession, mobile_no: str) -> UserTable | None:
    """Exact string match. Use `get_user_by_phone` unless you mean exactly this."""
    stmt = select(UserTable).where(UserTable.mobile_no == mobile_no)
    return (await session.execute(stmt)).scalar_one_or_none()


async def get_user_by_phone(session: AsyncSession, phone: str | None) -> UserTable | None:
    """Find a user by phone number, however either side is written.

    Matches on the last 10 digits, which is the whole of an Egyptian mobile once
    the separators, the country code and the trunk zero are gone. `+201150000123`
    and `0115 000 0123` are the same line and both find the same row.

    Both sides get the same treatment: the column is stripped in SQL exactly as
    `phone_key` strips the argument in Python, because ITI's records are typed by
    people and do not all use one format either.

    Returns None for a number with fewer than 10 digits, without querying. A
    short or absent number identifies nobody, and matching it against rows whose
    phone column is also short would hand back an arbitrary stranger.

    This cannot use the index on `mobile_no`: the expression makes it a
    sequential scan. Fine while `users` is a stand-in table; when it is ITI's
    real one, add an index on the same expression rather than changing this.
    """
    key = phone_key(phone)
    if key is None:
        return None

    column_digits = func.regexp_replace(UserTable.mobile_no, r"[^0-9]", "", "g")
    stmt = select(UserTable).where(func.right(column_digits, PHONE_KEY_LENGTH) == key)
    # Numbers are unique per person, but the column's unique constraint is on
    # the raw string, so two differently formatted copies of one line could in
    # principle both be stored. Take the first rather than raising: refusing to
    # identify someone because of a data entry problem is the worse failure.
    return (await session.execute(stmt.limit(1))).scalar_one_or_none()


async def user_exists(session: AsyncSession, national_id: str) -> bool:
    stmt = select(UserTable.user_national_id).where(UserTable.user_national_id == national_id)
    return (await session.execute(stmt)).scalar_one_or_none() is not None


async def list_users(session: AsyncSession, *, limit: int = 50, offset: int = 0) -> list[UserTable]:
    stmt = select(UserTable).order_by(UserTable.user_national_id).limit(limit).offset(offset)
    return list((await session.execute(stmt)).scalars().all())


async def update_user(
    session: AsyncSession,
    national_id: str,
    *,
    first_name: str | None = None,
    last_name: str | None = None,
    mobile_no: str | None = None,
    grad_date: date | None = None,
    email: str | None = None,
) -> UserTable:
    """Patch the given fields. Omitted arguments are left untouched.

    `grad_date` cannot be cleared through this function — passing None means
    "leave it alone", matching the other fields. `email` behaves the same way.
    """
    user = await get_user_or_raise(session, national_id)

    try:
        async with session.begin_nested():
            if first_name is not None:
                user.first_name = first_name
            if last_name is not None:
                user.last_name = last_name
            if mobile_no is not None:
                user.mobile_no = mobile_no
            if grad_date is not None:
                user.grad_date = grad_date
            if email is not None:
                user.email = email
            await session.flush()
    except IntegrityError as exc:
        if sqlstate(exc) == UNIQUE_VIOLATION:
            raise DuplicateUserError(f"mobile {mobile_no!r} already exists") from exc
        raise

    return user


async def delete_user(session: AsyncSession, national_id: str) -> bool:
    """Delete a user and, by cascade, their OTP rows and summary.

    Test fixtures only. `users` is read-only to application code; see the
    module docstring. Returns False if the user did not exist.
    """
    user = await session.get(UserTable, national_id)
    if user is None:
        return False

    await session.delete(user)
    await session.flush()
    return True
