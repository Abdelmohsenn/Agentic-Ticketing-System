"""Message repository.

`type` distinguishes who produced the message ("user", "bot", "agent", ...).
It is a free-form string in the schema today; if that ever becomes an enum,
this is the layer that should validate it.
"""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import MessageTable
from app.repositories.errors import (
    FOREIGN_KEY_VIOLATION,
    ChatNotFoundError,
    sqlstate,
)


async def add_message(
    session: AsyncSession, *, chat_id: int, type: str, content: str
) -> MessageTable:
    """Append a message to a chat.

    Raises `ChatNotFoundError` if the chat does not exist.
    """
    message = MessageTable(chat_id=chat_id, type=type, content=content)
    # Add inside the savepoint — see the note in repositories.users.create_user.
    try:
        async with session.begin_nested():
            session.add(message)
            await session.flush()
    except IntegrityError as exc:
        if sqlstate(exc) == FOREIGN_KEY_VIOLATION:
            raise ChatNotFoundError(chat_id) from exc
        raise

    return message


async def add_messages(
    session: AsyncSession, chat_id: int, items: list[tuple[str, str]]
) -> list[MessageTable]:
    """Append several messages in one flush. `items` is a list of
    (type, content) pairs, inserted in the order given."""
    messages = [
        MessageTable(chat_id=chat_id, type=type_, content=content)
        for type_, content in items
    ]
    try:
        async with session.begin_nested():
            session.add_all(messages)
            await session.flush()
    except IntegrityError as exc:
        if sqlstate(exc) == FOREIGN_KEY_VIOLATION:
            raise ChatNotFoundError(chat_id) from exc
        raise

    return messages


async def get_message(session: AsyncSession, message_id: int) -> MessageTable | None:
    return await session.get(MessageTable, message_id)


async def list_messages(
    session: AsyncSession, chat_id: int, *, limit: int | None = None
) -> list[MessageTable]:
    """Chronological order — this is what gets replayed into the model.

    Ties on `sent_at` are broken by `message_id`, so two messages inserted in
    the same transaction (identical `now()`) still come back in insert order.
    """
    stmt = (
        select(MessageTable)
        .where(MessageTable.chat_id == chat_id)
        .order_by(MessageTable.sent_at, MessageTable.message_id)
    )
    if limit is not None:
        stmt = stmt.limit(limit)

    return list((await session.execute(stmt)).scalars().all())


async def list_recent_messages(
    session: AsyncSession, chat_id: int, *, limit: int = 20
) -> list[MessageTable]:
    """The last `limit` messages, returned oldest-first.

    Fetches the newest N in the database, then reverses in Python — ordering
    ascending with a LIMIT would give the oldest N instead.
    """
    stmt = (
        select(MessageTable)
        .where(MessageTable.chat_id == chat_id)
        .order_by(MessageTable.sent_at.desc(), MessageTable.message_id.desc())
        .limit(limit)
    )
    rows = list((await session.execute(stmt)).scalars().all())
    return list(reversed(rows))


async def count_messages(session: AsyncSession, chat_id: int) -> int:
    stmt = select(func.count()).select_from(MessageTable).where(
        MessageTable.chat_id == chat_id
    )
    return (await session.execute(stmt)).scalar_one()


async def delete_message(session: AsyncSession, message_id: int) -> bool:
    message = await session.get(MessageTable, message_id)
    if message is None:
        return False

    await session.delete(message)
    await session.flush()
    return True
