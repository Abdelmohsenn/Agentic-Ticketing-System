"""Behaviour of app.repositories.messages."""

from __future__ import annotations

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import ChatTable, MessageTable
from app.repositories import messages
from app.repositories.errors import ChatNotFoundError

MISSING_CHAT_ID = 999_999


async def test_add_message(session: AsyncSession, chat: ChatTable) -> None:
    created = await messages.add_message(
        session, chat_id=chat.chat_id, type="user", content="Hello."
    )

    assert created.message_id is not None
    assert created.sent_at is not None, "server default should populate sent_at"
    assert created.content == "Hello."


async def test_add_message_rejects_unknown_chat(session: AsyncSession) -> None:
    with pytest.raises(ChatNotFoundError) as exc:
        await messages.add_message(
            session, chat_id=MISSING_CHAT_ID, type="user", content="Hello."
        )

    assert exc.value.chat_id == MISSING_CHAT_ID


async def test_session_survives_unknown_chat_error(
    session: AsyncSession, chat: ChatTable
) -> None:
    with pytest.raises(ChatNotFoundError):
        await messages.add_message(
            session, chat_id=MISSING_CHAT_ID, type="user", content="Nope."
        )

    recovered = await messages.add_message(
        session, chat_id=chat.chat_id, type="user", content="Works."
    )
    assert recovered.message_id is not None


async def test_add_messages_bulk(session: AsyncSession, chat: ChatTable) -> None:
    created = await messages.add_messages(
        session,
        chat.chat_id,
        [("user", "Hi"), ("bot", "Hello, how can I help?"), ("user", "Deadlines?")],
    )

    assert len(created) == 3
    assert all(m.message_id is not None for m in created)


async def test_add_messages_rejects_unknown_chat(session: AsyncSession) -> None:
    with pytest.raises(ChatNotFoundError):
        await messages.add_messages(session, MISSING_CHAT_ID, [("user", "Hi")])


async def test_list_messages_is_chronological(
    session: AsyncSession, chat: ChatTable
) -> None:
    """All three land in one transaction so `now()` is identical; the
    message_id tie-break is what keeps insert order stable."""
    await messages.add_messages(
        session, chat.chat_id, [("user", "one"), ("bot", "two"), ("user", "three")]
    )
    session.expunge_all()

    listed = await messages.list_messages(session, chat.chat_id)
    assert [m.content for m in listed] == ["one", "two", "three"]


async def test_list_messages_respects_limit(
    session: AsyncSession, chat: ChatTable
) -> None:
    await messages.add_messages(
        session, chat.chat_id, [("user", "one"), ("bot", "two"), ("user", "three")]
    )

    listed = await messages.list_messages(session, chat.chat_id, limit=2)
    assert [m.content for m in listed] == ["one", "two"]


async def test_list_messages_scopes_to_one_chat(
    session: AsyncSession, chat: ChatTable, user
) -> None:
    other = ChatTable(user_national_id=user.user_national_id, source="whatsapp")
    session.add(other)
    await session.flush()

    await messages.add_message(
        session, chat_id=chat.chat_id, type="user", content="mine"
    )
    await messages.add_message(
        session, chat_id=other.chat_id, type="user", content="theirs"
    )

    listed = await messages.list_messages(session, chat.chat_id)
    assert [m.content for m in listed] == ["mine"]


async def test_list_recent_messages_returns_tail_oldest_first(
    session: AsyncSession, chat: ChatTable
) -> None:
    await messages.add_messages(
        session,
        chat.chat_id,
        [("user", "one"), ("bot", "two"), ("user", "three"), ("bot", "four")],
    )
    session.expunge_all()

    recent = await messages.list_recent_messages(session, chat.chat_id, limit=2)
    assert [m.content for m in recent] == ["three", "four"]


async def test_count_messages(session: AsyncSession, chat: ChatTable) -> None:
    assert await messages.count_messages(session, chat.chat_id) == 0

    await messages.add_messages(session, chat.chat_id, [("user", "a"), ("bot", "b")])
    assert await messages.count_messages(session, chat.chat_id) == 2


async def test_get_message(session: AsyncSession, message: MessageTable) -> None:
    found = await messages.get_message(session, message.message_id)
    assert found is not None
    assert found.content == "Hello."

    assert await messages.get_message(session, MISSING_CHAT_ID) is None


async def test_delete_message(session: AsyncSession, message: MessageTable) -> None:
    assert await messages.delete_message(session, message.message_id) is True

    remaining = (
        await session.execute(text("SELECT count(*) FROM messages"))
    ).scalar_one()
    assert remaining == 0


async def test_delete_message_returns_false_when_absent(
    session: AsyncSession,
) -> None:
    assert await messages.delete_message(session, MISSING_CHAT_ID) is False
