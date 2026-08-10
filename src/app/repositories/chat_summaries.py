"""Chat summary repository.

Summaries are rolled-up conversation memory, attached to the user rather than
to a single chat — so context carries across chats and channels instead of
replaying every transcript into the model.

The table has no timestamp column, so "latest" means highest `summary_id`.
If ordering by time ever matters, add a `created_at` column rather than
relying on the sequence.
"""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import ChatSummaryTable
from app.repositories.errors import (
    FOREIGN_KEY_VIOLATION,
    UserNotFoundError,
    sqlstate,
)


async def add_summary(
    session: AsyncSession, *, national_id: str, content: str
) -> ChatSummaryTable:
    """Store a new summary for a user.

    Raises `UserNotFoundError` if the user does not exist.
    """
    summary = ChatSummaryTable(user_national_id=national_id, content=content)

    # The add must sit inside the savepoint alongside the flush. Adding first
    # lets a failed flush deactivate the outer transaction, so the caller's
    # session is unusable even though the savepoint rolled back.
    try:
        async with session.begin_nested():
            session.add(summary)
            await session.flush()
    except IntegrityError as exc:
        if sqlstate(exc) == FOREIGN_KEY_VIOLATION:
            raise UserNotFoundError(national_id) from exc
        raise

    return summary


async def get_summary(
    session: AsyncSession, summary_id: int
) -> ChatSummaryTable | None:
    return await session.get(ChatSummaryTable, summary_id)


async def get_latest_summary(
    session: AsyncSession, national_id: str
) -> ChatSummaryTable | None:
    stmt = (
        select(ChatSummaryTable)
        .where(ChatSummaryTable.user_national_id == national_id)
        .order_by(ChatSummaryTable.summary_id.desc())
        .limit(1)
    )
    return (await session.execute(stmt)).scalar_one_or_none()


async def list_summaries(
    session: AsyncSession, national_id: str, *, limit: int = 20
) -> list[ChatSummaryTable]:
    """Newest first."""
    stmt = (
        select(ChatSummaryTable)
        .where(ChatSummaryTable.user_national_id == national_id)
        .order_by(ChatSummaryTable.summary_id.desc())
        .limit(limit)
    )
    return list((await session.execute(stmt)).scalars().all())


async def count_summaries(session: AsyncSession, national_id: str) -> int:
    stmt = (
        select(func.count())
        .select_from(ChatSummaryTable)
        .where(ChatSummaryTable.user_national_id == national_id)
    )
    return (await session.execute(stmt)).scalar_one()


async def delete_summary(session: AsyncSession, summary_id: int) -> bool:
    summary = await session.get(ChatSummaryTable, summary_id)
    if summary is None:
        return False

    await session.delete(summary)
    await session.flush()
    return True
