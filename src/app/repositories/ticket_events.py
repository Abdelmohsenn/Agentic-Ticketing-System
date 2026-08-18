"""Ticket-event repository.

One row each time the agent got a ticket out of Zoho Desk. Read the docstring on
`TicketEventTable` before adding anything here: this is an append-only event log,
not the local tickets table that migration 5e82cf5ec9e3 deliberately dropped.
There is no update function and there must not be one -- the moment a row here
carries mutable state it becomes a second source of truth about a ticket, which
is exactly what Zoho owning tickets was meant to prevent.

Same contract as every other repository: session first, flush never commit.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import func, select

from app.models import TicketEventTable


async def log_ticket_event(
    session,
    *,
    zoho_ticket_id: str,
    thread_id: str,
    ticket_number: str | None = None,
    classification: str | None = None,
) -> TicketEventTable:
    """Record that a ticket was created, and for which conversation."""
    row = TicketEventTable(
        zoho_ticket_id=zoho_ticket_id,
        thread_id=thread_id,
        ticket_number=ticket_number,
        classification=classification,
    )
    session.add(row)
    await session.flush()
    return row


async def count_tickets(session, *, since: datetime | None = None) -> int:
    """How many tickets the agent opened, optionally within a window."""
    stmt = select(func.count()).select_from(TicketEventTable)
    if since is not None:
        stmt = stmt.where(TicketEventTable.created_at >= since)
    return (await session.execute(stmt)).scalar_one()


async def count_threads(session, *, since: datetime | None = None) -> int:
    """How many distinct conversations produced a ticket.

    Lower than `count_tickets` whenever one conversation opened more than one,
    which is the signal worth watching: the same person filing three tickets in
    a row usually means the first one did not capture what they wanted.
    """
    stmt = select(func.count(func.distinct(TicketEventTable.thread_id)))
    if since is not None:
        stmt = stmt.where(TicketEventTable.created_at >= since)
    return (await session.execute(stmt)).scalar_one()


async def daily_counts(session, *, since: datetime) -> list[tuple[datetime, int]]:
    """(day, tickets) per day since `since`, oldest first.

    Quiet days are missing rather than zero, the same as the inquiry version.
    The caller pads them, because only it knows the axis.
    """
    day = func.date_trunc("day", TicketEventTable.created_at).label("day")
    stmt = (
        select(day, func.count().label("tickets"))
        .where(TicketEventTable.created_at >= since)
        .group_by(day)
        .order_by(day)
    )
    return [(row.day, row.tickets) for row in (await session.execute(stmt))]


async def list_for_thread(session, thread_id: str, *, limit: int = 20) -> list[TicketEventTable]:
    """The tickets one conversation produced, newest first."""
    stmt = (
        select(TicketEventTable)
        .where(TicketEventTable.thread_id == thread_id)
        .order_by(TicketEventTable.created_at.desc())
        .limit(limit)
    )
    return list((await session.execute(stmt)).scalars())
