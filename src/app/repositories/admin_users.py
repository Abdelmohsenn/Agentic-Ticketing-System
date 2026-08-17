"""Admin user repository.

Same rules as every other module here: the session comes first, writes flush
rather than commit so the caller owns the transaction, and anything that can
trip a constraint runs inside a savepoint so a raised error leaves the session
usable.

This layer stores and retrieves. It does not decide what a good password is,
how many failed attempts are too many, or how long a lockout lasts -- that is
policy, and it lives in `app.admin_panel.security`.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import AdminUserTable
from app.repositories.errors import (
    UNIQUE_VIOLATION,
    AdminUserNotFoundError,
    DuplicateAdminUserError,
    sqlstate,
)


def normalise_email(email: str) -> str:
    """The form every lookup and every insert uses.

    Addresses are stored lower-cased and stripped so that signing in as
    "Admin@ITI.gov.eg" finds the row created as "admin@iti.gov.eg". Without
    this the unique constraint would also happily accept both as two accounts.
    """
    return email.strip().lower()


async def create_admin(
    session: AsyncSession,
    *,
    email: str,
    name: str,
    password_hash: str,
) -> AdminUserTable:
    """Insert an admin. Raises `DuplicateAdminUserError` if the email is taken."""
    admin = AdminUserTable(
        email=normalise_email(email),
        name=name.strip(),
        password_hash=password_hash,
    )

    # Both the add and the flush sit inside the savepoint: adding first would
    # let the failed flush poison the caller's transaction.
    try:
        async with session.begin_nested():
            session.add(admin)
            await session.flush()
    except IntegrityError as exc:
        if sqlstate(exc) == UNIQUE_VIOLATION:
            raise DuplicateAdminUserError(f"admin {email!r} already exists") from exc
        raise

    return admin


async def get_admin(session: AsyncSession, email: str) -> AdminUserTable | None:
    """The admin with this email, or None."""
    result = await session.execute(
        select(AdminUserTable).where(AdminUserTable.email == normalise_email(email))
    )
    return result.scalar_one_or_none()


async def get_admin_or_raise(session: AsyncSession, email: str) -> AdminUserTable:
    """The admin with this email, or `AdminUserNotFoundError`."""
    admin = await get_admin(session, email)
    if admin is None:
        raise AdminUserNotFoundError(email)
    return admin


async def list_admins(session: AsyncSession) -> list[AdminUserTable]:
    """Every admin, active or not, oldest first."""
    result = await session.execute(select(AdminUserTable).order_by(AdminUserTable.admin_id))
    return list(result.scalars().all())


async def set_password(session: AsyncSession, email: str, password_hash: str) -> AdminUserTable:
    """Replace the stored hash, and clear any lockout the old one collected."""
    admin = await get_admin_or_raise(session, email)
    admin.password_hash = password_hash
    admin.failed_attempts = 0
    admin.locked_until = None
    await session.flush()
    return admin


async def set_active(session: AsyncSession, email: str, *, active: bool) -> AdminUserTable:
    """Enable or disable an account without deleting it."""
    admin = await get_admin_or_raise(session, email)
    admin.is_active = active
    await session.flush()
    return admin


async def record_failed_attempt(
    session: AsyncSession,
    admin: AdminUserTable,
    *,
    locked_until: datetime | None = None,
) -> AdminUserTable:
    """Count one wrong password, and lock the account if the caller says so.

    Whether this attempt is the one that trips a lockout is policy, so the
    caller works that out and passes the deadline in.
    """
    admin.failed_attempts += 1
    if locked_until is not None:
        admin.locked_until = locked_until
    await session.flush()
    return admin


async def record_successful_login(
    session: AsyncSession,
    admin: AdminUserTable,
    *,
    at: datetime,
) -> AdminUserTable:
    """Stamp the login and wipe the failure count."""
    admin.failed_attempts = 0
    admin.locked_until = None
    admin.last_login_at = at
    await session.flush()
    return admin
