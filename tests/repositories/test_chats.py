"""Behaviour of app.repositories.chats."""

from __future__ import annotations

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import ChatTable, MessageTable, UserTable
from app.repositories import chats
from app.repositories.errors import ChatNotFoundError, UserNotFoundError
from tests.helpers import MISSING_NATIONAL_ID, NATIONAL_ID


async def test_create_chat_assigns_id_and_timestamp(
    session: AsyncSession, user: UserTable
) -> None:
    created = await chats.create_chat(session, national_id=NATIONAL_ID, source="web")

    assert created.chat_id is not None, "the sequence should populate chat_id"
    assert created.started_at is not None
    assert created.source == "web"


async def test_create_chat_rejects_unknown_user(session: AsyncSession) -> None:
    with pytest.raises(UserNotFoundError) as exc:
        await chats.create_chat(
            session, national_id=MISSING_NATIONAL_ID, source="web"
        )

    assert exc.value.national_id == MISSING_NATIONAL_ID


async def test_session_survives_unknown_user_error(
    session: AsyncSession, user: UserTable
) -> None:
    with pytest.raises(UserNotFoundError):
        await chats.create_chat(session, national_id=MISSING_NATIONAL_ID, source="web")

    recovered = await chats.create_chat(
        session, national_id=NATIONAL_ID, source="whatsapp"
    )
    assert recovered.chat_id is not None


async def test_get_chat(session: AsyncSession, chat: ChatTable) -> None:
    found = await chats.get_chat(session, chat.chat_id)
    assert found is not None
    assert found.chat_id == chat.chat_id

    assert await chats.get_chat(session, 999_999) is None


async def test_get_chat_or_raise(session: AsyncSession) -> None:
    with pytest.raises(ChatNotFoundError) as exc:
        await chats.get_chat_or_raise(session, 999_999)

    assert exc.value.chat_id == 999_999


async def test_get_chat_with_messages_loads_eagerly(
    session: AsyncSession, chat: ChatTable
) -> None:
    session.add_all(
        [
            MessageTable(chat_id=chat.chat_id, type="user", content="Hi"),
            MessageTable(chat_id=chat.chat_id, type="bot", content="Hello"),
        ]
    )
    await session.flush()
    session.expunge_all()

    loaded = await chats.get_chat_with_messages(session, chat.chat_id)
    assert loaded is not None
    # Touching .messages must not trigger a lazy load — that raises
    # MissingGreenlet under asyncio.
    assert len(loaded.messages) == 2


async def test_get_chat_with_messages_returns_none_when_absent(
    session: AsyncSession,
) -> None:
    assert await chats.get_chat_with_messages(session, 999_999) is None


async def test_list_chats_for_user_newest_first(
    session: AsyncSession, user: UserTable
) -> None:
    first = await chats.create_chat(session, national_id=NATIONAL_ID, source="web")
    second = await chats.create_chat(
        session, national_id=NATIONAL_ID, source="whatsapp"
    )

    # started_at defaults to now() and both land in one transaction, so the
    # timestamps tie. Force a distinct order to make the assertion meaningful.
    await session.execute(
        text("UPDATE chats SET started_at = started_at - interval '1 hour' "
             "WHERE chat_id = :id"),
        {"id": first.chat_id},
    )
    session.expunge_all()

    listed = await chats.list_chats_for_user(session, NATIONAL_ID)
    assert [c.chat_id for c in listed] == [second.chat_id, first.chat_id]


async def test_list_chats_for_user_filters_by_source(
    session: AsyncSession, user: UserTable
) -> None:
    await chats.create_chat(session, national_id=NATIONAL_ID, source="web")
    wa = await chats.create_chat(session, national_id=NATIONAL_ID, source="whatsapp")

    listed = await chats.list_chats_for_user(session, NATIONAL_ID, source="whatsapp")
    assert [c.chat_id for c in listed] == [wa.chat_id]


async def test_list_chats_excludes_other_users(
    session: AsyncSession, user: UserTable, other_user: UserTable
) -> None:
    mine = await chats.create_chat(session, national_id=NATIONAL_ID, source="web")
    await chats.create_chat(
        session, national_id=other_user.user_national_id, source="web"
    )

    listed = await chats.list_chats_for_user(session, NATIONAL_ID)
    assert [c.chat_id for c in listed] == [mine.chat_id]


async def test_get_latest_chat(session: AsyncSession, user: UserTable) -> None:
    assert await chats.get_latest_chat(session, NATIONAL_ID) is None

    first = await chats.create_chat(session, national_id=NATIONAL_ID, source="web")
    await session.execute(
        text("UPDATE chats SET started_at = started_at - interval '1 hour' "
             "WHERE chat_id = :id"),
        {"id": first.chat_id},
    )
    second = await chats.create_chat(session, national_id=NATIONAL_ID, source="web")
    session.expunge_all()

    latest = await chats.get_latest_chat(session, NATIONAL_ID)
    assert latest is not None
    assert latest.chat_id == second.chat_id


async def test_delete_chat_removes_its_messages(
    session: AsyncSession, chat: ChatTable
) -> None:
    session.add(MessageTable(chat_id=chat.chat_id, type="user", content="Hi"))
    await session.flush()

    assert await chats.delete_chat(session, chat.chat_id) is True

    remaining = (
        await session.execute(text("SELECT count(*) FROM messages"))
    ).scalar_one()
    assert remaining == 0


async def test_delete_chat_returns_false_when_absent(session: AsyncSession) -> None:
    assert await chats.delete_chat(session, 999_999) is False
