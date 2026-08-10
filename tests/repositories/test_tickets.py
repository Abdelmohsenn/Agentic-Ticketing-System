"""Behaviour of app.repositories.tickets.

Tickets mirror Zoho Desk, so the contract under test is: saving is an upsert,
replaying is idempotent, and an unknown owner is rejected rather than invented.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import UserTable
from app.repositories import tickets
from app.repositories.errors import TicketNotFoundError, UserNotFoundError
from tests.helpers import MISSING_NATIONAL_ID, NATIONAL_ID, make_ticket


async def test_save_ticket_inserts(session: AsyncSession, user: UserTable) -> None:
    saved = await tickets.save_ticket(session, make_ticket("ZOHO-1"))

    assert saved.ticket_id == "ZOHO-1"
    assert saved.user_national_id == NATIONAL_ID
    assert saved.opened_at is not None, "server default should populate opened_at"


async def test_save_ticket_is_idempotent(
    session: AsyncSession, user: UserTable
) -> None:
    """Replaying the same Zoho ticket must not raise or duplicate."""
    await tickets.save_ticket(session, make_ticket("ZOHO-1"))
    await tickets.save_ticket(session, make_ticket("ZOHO-1"))

    count = (
        await session.execute(text("SELECT count(*) FROM tickets"))
    ).scalar_one()
    assert count == 1


async def test_save_ticket_overwrites_zoho_owned_fields(
    session: AsyncSession, user: UserTable
) -> None:
    """A human agent edits the ticket in Zoho; the next sync must win."""
    await tickets.save_ticket(session, make_ticket("ZOHO-1", status="open"))

    updated = await tickets.save_ticket(
        session,
        make_ticket(
            "ZOHO-1",
            status="closed",
            subject="Resolved: transcript upload",
            category="technical",
        ),
    )

    assert updated.status == "closed"
    assert updated.subject == "Resolved: transcript upload"
    assert updated.category == "technical"


async def test_resaving_stamps_updated_at(
    session: AsyncSession, user: UserTable
) -> None:
    first = await tickets.save_ticket(session, make_ticket("ZOHO-1"))
    assert first.updated_at is None, "a first insert has not been updated yet"

    second = await tickets.save_ticket(session, make_ticket("ZOHO-1", status="closed"))
    assert second.updated_at is not None


async def test_save_ticket_honours_supplied_opened_at(
    session: AsyncSession, user: UserTable
) -> None:
    opened = datetime(2026, 3, 1, 9, 30, tzinfo=UTC)
    ticket = make_ticket("ZOHO-1")
    ticket.opened_at = opened

    saved = await tickets.save_ticket(session, ticket)
    assert saved.opened_at == opened


async def test_save_ticket_rejects_unknown_user(session: AsyncSession) -> None:
    """No stub users: an unresolvable owner is an upstream bug, not a row."""
    with pytest.raises(UserNotFoundError) as exc:
        await tickets.save_ticket(
            session, make_ticket("ZOHO-1", national_id=MISSING_NATIONAL_ID)
        )

    assert exc.value.national_id == MISSING_NATIONAL_ID


async def test_session_survives_unknown_user_error(
    session: AsyncSession, user: UserTable
) -> None:
    with pytest.raises(UserNotFoundError):
        await tickets.save_ticket(
            session, make_ticket("ZOHO-1", national_id=MISSING_NATIONAL_ID)
        )

    saved = await tickets.save_ticket(session, make_ticket("ZOHO-2"))
    assert saved.ticket_id == "ZOHO-2"


async def test_get_ticket(session: AsyncSession, ticket) -> None:
    found = await tickets.get_ticket(session, ticket.ticket_id)
    assert found is not None
    assert found.subject == "Seeded ticket"

    assert await tickets.get_ticket(session, "ZOHO-does-not-exist") is None


async def test_get_ticket_or_raise(session: AsyncSession) -> None:
    with pytest.raises(TicketNotFoundError):
        await tickets.get_ticket_or_raise(session, "ZOHO-missing")


async def test_list_tickets_for_user_newest_first(
    session: AsyncSession, user: UserTable
) -> None:
    older = make_ticket("ZOHO-old")
    older.opened_at = datetime(2026, 1, 1, tzinfo=UTC)
    newer = make_ticket("ZOHO-new")
    newer.opened_at = datetime(2026, 6, 1, tzinfo=UTC)

    await tickets.save_ticket(session, older)
    await tickets.save_ticket(session, newer)

    listed = await tickets.list_tickets_for_user(session, NATIONAL_ID)
    assert [t.ticket_id for t in listed] == ["ZOHO-new", "ZOHO-old"]


async def test_list_tickets_for_user_filters_by_status(
    session: AsyncSession, user: UserTable
) -> None:
    await tickets.save_ticket(session, make_ticket("ZOHO-1", status="open"))
    await tickets.save_ticket(session, make_ticket("ZOHO-2", status="closed"))

    open_only = await tickets.list_tickets_for_user(session, NATIONAL_ID, status="open")
    assert [t.ticket_id for t in open_only] == ["ZOHO-1"]


async def test_list_tickets_for_user_excludes_other_users(
    session: AsyncSession, user: UserTable, other_user: UserTable
) -> None:
    await tickets.save_ticket(session, make_ticket("ZOHO-mine"))
    await tickets.save_ticket(
        session, make_ticket("ZOHO-theirs", national_id=other_user.user_national_id)
    )

    mine = await tickets.list_tickets_for_user(session, NATIONAL_ID)
    assert [t.ticket_id for t in mine] == ["ZOHO-mine"]


async def test_list_tickets_by_status(
    session: AsyncSession, user: UserTable, other_user: UserTable
) -> None:
    await tickets.save_ticket(session, make_ticket("ZOHO-1", status="open"))
    await tickets.save_ticket(
        session,
        make_ticket("ZOHO-2", national_id=other_user.user_national_id, status="open"),
    )
    await tickets.save_ticket(session, make_ticket("ZOHO-3", status="closed"))

    open_tickets = await tickets.list_tickets_by_status(session, "open")
    assert {t.ticket_id for t in open_tickets} == {"ZOHO-1", "ZOHO-2"}


async def test_set_ticket_status(session: AsyncSession, ticket) -> None:
    updated = await tickets.set_ticket_status(session, ticket.ticket_id, "closed")

    assert updated.status == "closed"
    assert updated.updated_at is not None


async def test_set_ticket_status_raises_when_absent(session: AsyncSession) -> None:
    with pytest.raises(TicketNotFoundError):
        await tickets.set_ticket_status(session, "ZOHO-missing", "closed")


async def test_delete_ticket(session: AsyncSession, ticket) -> None:
    assert await tickets.delete_ticket(session, ticket.ticket_id) is True
    assert await tickets.get_ticket(session, ticket.ticket_id) is None


async def test_delete_ticket_returns_false_when_absent(
    session: AsyncSession,
) -> None:
    assert await tickets.delete_ticket(session, "ZOHO-missing") is False
