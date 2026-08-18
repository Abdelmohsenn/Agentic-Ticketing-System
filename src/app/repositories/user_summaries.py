"""User summary repository.

One row per known user, holding a rolling summary of their conversations. The
national id is both the primary key and the foreign key into `users`, so "one
per user" is enforced by the schema rather than by whoever writes next.

Only users on file get a row. An unauthenticated one-time submitter is stored
nowhere, so there is nothing to summarise and no row to point at.

Writing is an upsert, because the background job that produces these reruns
every time a conversation goes quiet and must replace the previous text rather
than pile up or fail.

Same contract as the other repositories: session first, flush never commit,
constraint failures come back as domain errors.
"""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import UserSummaryTable
from app.repositories.errors import (
    FOREIGN_KEY_VIOLATION,
    UserNotFoundError,
    sqlstate,
)


async def get_summary(session: AsyncSession, national_id: str) -> UserSummaryTable | None:
    stmt = select(UserSummaryTable).where(UserSummaryTable.user_national_id == national_id)
    return (await session.execute(stmt)).scalar_one_or_none()


async def save_summary(
    session: AsyncSession,
    *,
    national_id: str,
    summary: str,
) -> UserSummaryTable:
    """Write this user's summary, replacing any previous one.

    Raises `UserNotFoundError` if the national id has no row in `users`. We do
    not create one: `users` is read-only to us, and a summary for somebody we
    have never heard of means the caller resolved the wrong identity.

    `updated_at` is set explicitly on the conflict branch. `onupdate` only fires
    for an ORM UPDATE, and this is a single INSERT ... ON CONFLICT, so without
    it the timestamp would keep the value from the first insert forever.
    """
    stmt = pg_insert(UserSummaryTable).values(
        user_national_id=national_id,
        summary=summary,
    )
    stmt = stmt.on_conflict_do_update(
        index_elements=[UserSummaryTable.user_national_id],
        set_={
            "summary": stmt.excluded.summary,
            "updated_at": func.now(),
        },
    ).returning(UserSummaryTable)

    try:
        async with session.begin_nested():
            row = (await session.execute(stmt)).scalar_one()
            await session.flush()
    except IntegrityError as exc:
        if sqlstate(exc) == FOREIGN_KEY_VIOLATION:
            raise UserNotFoundError(national_id) from exc
        raise

    return row


async def delete_summary(session: AsyncSession, national_id: str) -> bool:
    """Drop a summary. Returns False if there was nothing to drop."""
    row = await get_summary(session, national_id)
    if row is None:
        return False

    await session.delete(row)
    await session.flush()
    return True
