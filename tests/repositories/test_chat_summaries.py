"""Behaviour of app.repositories.chat_summaries."""

from __future__ import annotations

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import ChatSummaryTable, UserTable
from app.repositories import chat_summaries
from app.repositories.errors import UserNotFoundError
from tests.helpers import MISSING_NATIONAL_ID, NATIONAL_ID


async def test_add_summary(session: AsyncSession, user: UserTable) -> None:
    created = await chat_summaries.add_summary(
        session, national_id=NATIONAL_ID, content="Asked about deadlines."
    )

    assert created.summary_id is not None
    assert created.content == "Asked about deadlines."


async def test_add_summary_rejects_unknown_user(session: AsyncSession) -> None:
    with pytest.raises(UserNotFoundError) as exc:
        await chat_summaries.add_summary(
            session, national_id=MISSING_NATIONAL_ID, content="Orphan."
        )

    assert exc.value.national_id == MISSING_NATIONAL_ID


async def test_session_survives_unknown_user_error(
    session: AsyncSession, user: UserTable
) -> None:
    with pytest.raises(UserNotFoundError):
        await chat_summaries.add_summary(
            session, national_id=MISSING_NATIONAL_ID, content="Orphan."
        )

    recovered = await chat_summaries.add_summary(
        session, national_id=NATIONAL_ID, content="Works."
    )
    assert recovered.summary_id is not None


async def test_get_summary(
    session: AsyncSession, summary: ChatSummaryTable
) -> None:
    found = await chat_summaries.get_summary(session, summary.summary_id)
    assert found is not None
    assert found.summary_id == summary.summary_id

    assert await chat_summaries.get_summary(session, 999_999) is None


async def test_get_latest_summary(session: AsyncSession, user: UserTable) -> None:
    assert await chat_summaries.get_latest_summary(session, NATIONAL_ID) is None

    await chat_summaries.add_summary(session, national_id=NATIONAL_ID, content="first")
    newest = await chat_summaries.add_summary(
        session, national_id=NATIONAL_ID, content="second"
    )

    latest = await chat_summaries.get_latest_summary(session, NATIONAL_ID)
    assert latest is not None
    assert latest.summary_id == newest.summary_id
    assert latest.content == "second"


async def test_list_summaries_newest_first(
    session: AsyncSession, user: UserTable
) -> None:
    await chat_summaries.add_summary(session, national_id=NATIONAL_ID, content="first")
    await chat_summaries.add_summary(session, national_id=NATIONAL_ID, content="second")

    listed = await chat_summaries.list_summaries(session, NATIONAL_ID)
    assert [s.content for s in listed] == ["second", "first"]


async def test_list_summaries_respects_limit(
    session: AsyncSession, user: UserTable
) -> None:
    for i in range(3):
        await chat_summaries.add_summary(
            session, national_id=NATIONAL_ID, content=f"summary {i}"
        )

    listed = await chat_summaries.list_summaries(session, NATIONAL_ID, limit=2)
    assert len(listed) == 2


async def test_list_summaries_excludes_other_users(
    session: AsyncSession, user: UserTable, other_user: UserTable
) -> None:
    await chat_summaries.add_summary(session, national_id=NATIONAL_ID, content="mine")
    await chat_summaries.add_summary(
        session, national_id=other_user.user_national_id, content="theirs"
    )

    listed = await chat_summaries.list_summaries(session, NATIONAL_ID)
    assert [s.content for s in listed] == ["mine"]


async def test_count_summaries(session: AsyncSession, user: UserTable) -> None:
    assert await chat_summaries.count_summaries(session, NATIONAL_ID) == 0

    await chat_summaries.add_summary(session, national_id=NATIONAL_ID, content="a")
    await chat_summaries.add_summary(session, national_id=NATIONAL_ID, content="b")

    assert await chat_summaries.count_summaries(session, NATIONAL_ID) == 2


async def test_delete_summary(
    session: AsyncSession, summary: ChatSummaryTable
) -> None:
    assert await chat_summaries.delete_summary(session, summary.summary_id) is True

    remaining = (
        await session.execute(text("SELECT count(*) FROM chat_summaries"))
    ).scalar_one()
    assert remaining == 0


async def test_delete_summary_returns_false_when_absent(
    session: AsyncSession,
) -> None:
    assert await chat_summaries.delete_summary(session, 999_999) is False
