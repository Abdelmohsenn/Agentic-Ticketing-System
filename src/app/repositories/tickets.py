"""Ticket repository.

Tickets are **never created here**. Zoho Desk owns them; `ticket_id` is the
Zoho ticket id, and this table is a local read-model kept in step with Zoho so
the agent can answer "what did I already report?" without an API round trip.

That is why the write entry point is `save_ticket` (an upsert) rather than
`create_ticket`: replaying the same Zoho ticket must be idempotent, and a
ticket edited by a human agent in the Desk UI must overwrite what we hold.
"""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import TicketTable
from app.repositories.errors import (
    FOREIGN_KEY_VIOLATION,
    TicketNotFoundError,
    UserNotFoundError,
    sqlstate,
)
from app.schemas import Ticket

# Columns Zoho owns. On conflict every one of these is overwritten.
_ZOHO_OWNED = (
    "user_national_id",
    "category",
    "subject",
    "content",
    "status",
    "source",
    "program_name",
)


async def save_ticket(session: AsyncSession, ticket: Ticket) -> TicketTable:
    """Insert or update a ticket mirrored from Zoho Desk.

    Idempotent: saving the same ticket twice updates in place rather than
    failing on the primary key.

    Raises `UserNotFoundError` if `user_national_id` has no row — we do not
    invent stub users, because a ticket whose owner we cannot identify is a
    signal that identity resolution ran wrong upstream.
    """
    values: dict[str, object] = {
        "ticket_id": ticket.ticket_id,
        "user_national_id": ticket.user_national_id,
        "category": ticket.category,
        "subject": ticket.subject,
        "content": ticket.content,
        "status": ticket.status,
        "source": ticket.source,
        "program_name": ticket.program_name,
    }
    # Only pass timestamps we actually have; passing None would override the
    # server default with NULL, and opened_at is NOT NULL.
    if ticket.opened_at is not None:
        values["opened_at"] = ticket.opened_at

    stmt = pg_insert(TicketTable).values(**values)
    stmt = stmt.on_conflict_do_update(
        index_elements=[TicketTable.ticket_id],
        set_={
            **{col: getattr(stmt.excluded, col) for col in _ZOHO_OWNED},
            # Stamp every re-save so we know when Zoho last told us something.
            "updated_at": ticket.updated_at or func.now(),
        },
    ).returning(TicketTable)

    try:
        async with session.begin_nested():
            # populate_existing: without it, a ticket already in the identity
            # map from an earlier save in this session would be returned with
            # its stale values instead of what RETURNING just gave us.
            result = await session.execute(
                stmt, execution_options={"populate_existing": True}
            )
    except IntegrityError as exc:
        if sqlstate(exc) == FOREIGN_KEY_VIOLATION:
            raise UserNotFoundError(ticket.user_national_id) from exc
        raise

    return result.scalar_one()


async def get_ticket(session: AsyncSession, ticket_id: str) -> TicketTable | None:
    return await session.get(TicketTable, ticket_id)


async def get_ticket_or_raise(session: AsyncSession, ticket_id: str) -> TicketTable:
    ticket = await session.get(TicketTable, ticket_id)
    if ticket is None:
        raise TicketNotFoundError(ticket_id)
    return ticket


async def list_tickets_for_user(
    session: AsyncSession,
    national_id: str,
    *,
    status: str | None = None,
    limit: int = 50,
) -> list[TicketTable]:
    """Most recently opened first — that is what a support conversation needs."""
    stmt = select(TicketTable).where(TicketTable.user_national_id == national_id)
    if status is not None:
        stmt = stmt.where(TicketTable.status == status)

    stmt = stmt.order_by(TicketTable.opened_at.desc()).limit(limit)
    return list((await session.execute(stmt)).scalars().all())


async def list_tickets_by_status(
    session: AsyncSession, status: str, *, limit: int = 100
) -> list[TicketTable]:
    stmt = (
        select(TicketTable)
        .where(TicketTable.status == status)
        .order_by(TicketTable.opened_at.desc())
        .limit(limit)
    )
    return list((await session.execute(stmt)).scalars().all())


async def set_ticket_status(
    session: AsyncSession, ticket_id: str, status: str
) -> TicketTable:
    """Reflect a status change that already happened in Zoho.

    This does not push anything to Zoho — it only updates the mirror.
    """
    ticket = await get_ticket_or_raise(session, ticket_id)
    ticket.status = status
    ticket.updated_at = func.now()
    await session.flush()
    # func.now() stays an unevaluated SQL expression on the instance until we
    # read it back, so refresh before handing the object to a caller.
    await session.refresh(ticket)
    return ticket


async def delete_ticket(session: AsyncSession, ticket_id: str) -> bool:
    """Drop a ticket from the local mirror. Returns False if it was not there.

    Deleting here has no effect on Zoho.
    """
    ticket = await session.get(TicketTable, ticket_id)
    if ticket is None:
        return False

    await session.delete(ticket)
    await session.flush()
    return True
