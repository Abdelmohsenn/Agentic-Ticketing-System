"""Schema-level guarantees, tested against real Postgres.

These deliberately bypass the repository layer and, in most cases, the ORM as
well. The ORM will happily emulate a cascade in Python by loading children and
deleting them one by one — which means an ORM-level test passes even if
`ON DELETE CASCADE` was never applied to the table. Every cascade test here
issues raw SQL so it is the *database* being asserted on, not SQLAlchemy.
"""

from __future__ import annotations

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import (
    ChatSummaryTable,
    ChatTable,
    MessageTable,
    TicketTable,
    UserTable,
)
from app.repositories.errors import (
    FOREIGN_KEY_VIOLATION,
    NOT_NULL_VIOLATION,
    UNIQUE_VIOLATION,
    sqlstate,
)
from tests.helpers import MISSING_NATIONAL_ID, NATIONAL_ID, make_user


async def _expect_integrity_error(session: AsyncSession, row: object) -> IntegrityError:
    """Add `row`, flush inside a savepoint, and return the IntegrityError.

    The savepoint keeps the session usable afterwards, so a test can make
    several assertions in sequence.
    """
    with pytest.raises(IntegrityError) as exc_info:
        async with session.begin_nested():
            session.add(row)
            await session.flush()

    return exc_info.value


# ---------------------------------------------------------------------------
# NOT NULL
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("column", ["first_name", "last_name", "mobile_no"])
async def test_users_required_columns_reject_null(
    session: AsyncSession, column: str
) -> None:
    row = make_user()
    setattr(row, column, None)

    exc = await _expect_integrity_error(session, row)
    assert sqlstate(exc) == NOT_NULL_VIOLATION
    assert column in str(exc.orig)


async def test_users_grad_date_is_optional(session: AsyncSession) -> None:
    """The one nullable column on users — asserted so a future NOT NULL is a
    deliberate decision rather than an accident."""
    row = make_user(grad_date=None)
    session.add(row)
    await session.flush()

    assert row.grad_date is None


@pytest.mark.parametrize(
    "column", ["category", "subject", "content", "status", "source"]
)
async def test_tickets_required_columns_reject_null(
    session: AsyncSession, user: UserTable, column: str
) -> None:
    row = TicketTable(
        ticket_id="ZOHO-null-test",
        user_national_id=user.user_national_id,
        category="application",
        subject="Subject",
        content="Content",
        status="open",
        source="web",
    )
    setattr(row, column, None)

    exc = await _expect_integrity_error(session, row)
    assert sqlstate(exc) == NOT_NULL_VIOLATION


async def test_tickets_program_name_is_optional(
    session: AsyncSession, user: UserTable
) -> None:
    row = TicketTable(
        ticket_id="ZOHO-no-program",
        user_national_id=user.user_national_id,
        category="application",
        subject="Subject",
        content="Content",
        status="open",
        source="web",
        program_name=None,
    )
    session.add(row)
    await session.flush()

    assert row.program_name is None


async def test_messages_required_columns_reject_null(
    session: AsyncSession, chat: ChatTable
) -> None:
    row = MessageTable(chat_id=chat.chat_id, type=None, content="Hi")

    exc = await _expect_integrity_error(session, row)
    assert sqlstate(exc) == NOT_NULL_VIOLATION


async def test_chats_source_rejects_null(
    session: AsyncSession, user: UserTable
) -> None:
    row = ChatTable(user_national_id=user.user_national_id, source=None)

    exc = await _expect_integrity_error(session, row)
    assert sqlstate(exc) == NOT_NULL_VIOLATION


# ---------------------------------------------------------------------------
# Uniqueness
# ---------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore::sqlalchemy.exc.SAWarning")
async def test_users_primary_key_is_unique(
    session: AsyncSession, user: UserTable
) -> None:
    duplicate = make_user(
        user.user_national_id, mobile_no="+201150009999"
    )

    exc = await _expect_integrity_error(session, duplicate)
    assert sqlstate(exc) == UNIQUE_VIOLATION


async def test_users_mobile_no_is_unique(
    session: AsyncSession, user: UserTable
) -> None:
    """Covered by the uq_users_mobile_no constraint added in a1c4e7b93d20."""
    duplicate = make_user("29905052345678", mobile_no=user.mobile_no)

    exc = await _expect_integrity_error(session, duplicate)
    assert sqlstate(exc) == UNIQUE_VIOLATION
    assert "uq_users_mobile_no" in str(exc.orig)


@pytest.mark.filterwarnings("ignore::sqlalchemy.exc.SAWarning")
async def test_tickets_primary_key_is_unique(
    session: AsyncSession, user: UserTable, ticket: TicketTable
) -> None:
    duplicate = TicketTable(
        ticket_id=ticket.ticket_id,
        user_national_id=user.user_national_id,
        category="other",
        subject="Different subject",
        content="Different content",
        status="closed",
        source="email",
    )

    exc = await _expect_integrity_error(session, duplicate)
    assert sqlstate(exc) == UNIQUE_VIOLATION


# ---------------------------------------------------------------------------
# Foreign keys
# ---------------------------------------------------------------------------


async def test_tickets_require_an_existing_user(session: AsyncSession) -> None:
    row = TicketTable(
        ticket_id="ZOHO-orphan",
        user_national_id=MISSING_NATIONAL_ID,
        category="application",
        subject="Orphan",
        content="No such user",
        status="open",
        source="web",
    )

    exc = await _expect_integrity_error(session, row)
    assert sqlstate(exc) == FOREIGN_KEY_VIOLATION


async def test_chats_require_an_existing_user(session: AsyncSession) -> None:
    row = ChatTable(user_national_id=MISSING_NATIONAL_ID, source="web")

    exc = await _expect_integrity_error(session, row)
    assert sqlstate(exc) == FOREIGN_KEY_VIOLATION


async def test_chat_summaries_require_an_existing_user(
    session: AsyncSession,
) -> None:
    row = ChatSummaryTable(user_national_id=MISSING_NATIONAL_ID, content="Orphan")

    exc = await _expect_integrity_error(session, row)
    assert sqlstate(exc) == FOREIGN_KEY_VIOLATION


async def test_messages_require_an_existing_chat(session: AsyncSession) -> None:
    row = MessageTable(chat_id=999_999, type="user", content="Orphan")

    exc = await _expect_integrity_error(session, row)
    assert sqlstate(exc) == FOREIGN_KEY_VIOLATION


# ---------------------------------------------------------------------------
# Cascade deletes, asserted at the database level
# ---------------------------------------------------------------------------


async def _count(session: AsyncSession, table: str) -> int:
    return (await session.execute(text(f"SELECT count(*) FROM {table}"))).scalar_one()


async def test_deleting_a_user_cascades_to_every_child_table(
    session: AsyncSession,
    user: UserTable,
    ticket: TicketTable,
    chat: ChatTable,
    summary: ChatSummaryTable,
) -> None:
    """Raw SQL DELETE, so this asserts ON DELETE CASCADE on the constraints
    themselves — not SQLAlchemy's in-Python cascade."""
    session.add(MessageTable(chat_id=chat.chat_id, type="user", content="Hi"))
    await session.flush()

    assert await _count(session, "tickets") == 1
    assert await _count(session, "chats") == 1
    assert await _count(session, "messages") == 1
    assert await _count(session, "chat_summaries") == 1

    session.expunge_all()
    await session.execute(
        text("DELETE FROM users WHERE user_national_id = :nid"), {"nid": NATIONAL_ID}
    )

    assert await _count(session, "users") == 0
    assert await _count(session, "tickets") == 0
    assert await _count(session, "chats") == 0
    assert await _count(session, "chat_summaries") == 0
    assert await _count(session, "messages") == 0, (
        "messages should go too — users -> chats -> messages is a two-hop cascade"
    )


async def test_deleting_a_chat_cascades_to_messages_only(
    session: AsyncSession, user: UserTable, chat: ChatTable, ticket: TicketTable
) -> None:
    session.add(MessageTable(chat_id=chat.chat_id, type="user", content="Hi"))
    await session.flush()
    session.expunge_all()

    await session.execute(
        text("DELETE FROM chats WHERE chat_id = :cid"), {"cid": chat.chat_id}
    )

    assert await _count(session, "messages") == 0
    # Siblings must be untouched.
    assert await _count(session, "users") == 1
    assert await _count(session, "tickets") == 1


async def test_deleting_a_ticket_leaves_the_user_intact(
    session: AsyncSession, user: UserTable, ticket: TicketTable
) -> None:
    """Cascade runs parent-to-child only."""
    session.expunge_all()
    await session.execute(
        text("DELETE FROM tickets WHERE ticket_id = :tid"), {"tid": "ZOHO-9000"}
    )

    assert await _count(session, "tickets") == 0
    assert await _count(session, "users") == 1


# ---------------------------------------------------------------------------
# Column widths
# ---------------------------------------------------------------------------


STRING_TOO_LONG = "22001"


async def test_national_id_longer_than_14_is_rejected(
    session: AsyncSession,
) -> None:
    """varchar(14) — Postgres errors rather than silently truncating."""
    row = make_user("1" * 15)

    with pytest.raises(DBAPIError) as exc_info:
        async with session.begin_nested():
            session.add(row)
            await session.flush()

    assert sqlstate(exc_info.value) == STRING_TOO_LONG


async def test_mobile_no_longer_than_15_is_rejected(session: AsyncSession) -> None:
    row = make_user(mobile_no="+" + "9" * 16)

    with pytest.raises(DBAPIError) as exc_info:
        async with session.begin_nested():
            session.add(row)
            await session.flush()

    assert sqlstate(exc_info.value) == STRING_TOO_LONG


# ---------------------------------------------------------------------------
# Server defaults
# ---------------------------------------------------------------------------


async def test_timestamps_default_to_now(
    session: AsyncSession, user: UserTable
) -> None:
    ticket = TicketTable(
        ticket_id="ZOHO-defaults",
        user_national_id=user.user_national_id,
        category="application",
        subject="Defaults",
        content="Checking server defaults",
        status="open",
        source="web",
    )
    chat = ChatTable(user_national_id=user.user_national_id, source="web")
    session.add_all([ticket, chat])
    await session.flush()

    message = MessageTable(chat_id=chat.chat_id, type="user", content="Hi")
    session.add(message)
    await session.flush()

    assert ticket.opened_at is not None
    assert chat.started_at is not None
    assert message.sent_at is not None
    # updated_at is only stamped on a later write, never at insert.
    assert ticket.updated_at is None
