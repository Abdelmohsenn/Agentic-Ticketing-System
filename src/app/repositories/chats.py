"""Chat repository.

A chat is one conversation between a user and the bot on one channel.
`chat_id` is a database-assigned integer, so `create_chat` flushes to populate
it before returning.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.models import ChatTable
from app.repositories.errors import (
    FOREIGN_KEY_VIOLATION,
    ChatNotFoundError,
    UserNotFoundError,
    sqlstate,
)


async def create_chat(
    session: AsyncSession, *, national_id: str, source: str
) -> ChatTable:
    """Open a new chat. Raises `UserNotFoundError` if the user does not exist."""
    chat = ChatTable(user_national_id=national_id, source=source)

    # Add inside the savepoint — see the note in repositories.users.create_user.
    try:
        async with session.begin_nested():
            session.add(chat)
            await session.flush()
    except IntegrityError as exc:
        if sqlstate(exc) == FOREIGN_KEY_VIOLATION:
            raise UserNotFoundError(national_id) from exc
        raise

    return chat


async def get_chat(session: AsyncSession, chat_id: int) -> ChatTable | None:
    return await session.get(ChatTable, chat_id)


async def get_chat_or_raise(session: AsyncSession, chat_id: int) -> ChatTable:
    chat = await session.get(ChatTable, chat_id)
    if chat is None:
        raise ChatNotFoundError(chat_id)
    return chat


async def get_chat_with_messages(
    session: AsyncSession, chat_id: int
) -> ChatTable | None:
    """Load a chat with its messages eagerly.

    Use this instead of touching `chat.messages` on a lazily loaded chat —
    under asyncio, an implicit lazy load raises MissingGreenlet.
    """
    stmt = (
        select(ChatTable)
        .where(ChatTable.chat_id == chat_id)
        .options(selectinload(ChatTable.messages))
    )
    return (await session.execute(stmt)).scalar_one_or_none()


async def list_chats_for_user(
    session: AsyncSession,
    national_id: str,
    *,
    source: str | None = None,
    limit: int = 50,
) -> list[ChatTable]:
    """Most recently started first."""
    stmt = select(ChatTable).where(ChatTable.user_national_id == national_id)
    if source is not None:
        stmt = stmt.where(ChatTable.source == source)

    stmt = stmt.order_by(ChatTable.started_at.desc()).limit(limit)
    return list((await session.execute(stmt)).scalars().all())


async def get_latest_chat(
    session: AsyncSession, national_id: str, *, source: str | None = None
) -> ChatTable | None:
    """The user's most recent chat, for continuing an existing conversation."""
    chats = await list_chats_for_user(session, national_id, source=source, limit=1)
    return chats[0] if chats else None


async def delete_chat(session: AsyncSession, chat_id: int) -> bool:
    """Delete a chat and, by cascade, its messages. False if it did not exist."""
    chat = await session.get(ChatTable, chat_id)
    if chat is None:
        return False

    await session.delete(chat)
    await session.flush()
    return True
