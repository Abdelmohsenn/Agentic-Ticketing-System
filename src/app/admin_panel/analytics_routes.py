"""
analytics_routes.py (admin panel)

Read-only endpoints behind the chat analytics page: the headline counts, the
per-day series under them, and the paginated log of exchanges.

Nothing here writes. Every number comes from `inquiries` and `ticket_events`,
both of which are written on the chat path, so a slow query here can make the
page late but can never affect an answer.

One number on this page is an estimate rather than a measurement, and the API
says so in its own field name: `answered_estimated`. Nobody ever asked a user
whether their question was resolved, so it is inferred from four things we do
know -- see `inquiries.count_answered`. The page must keep the caveat attached
to it; a resolution rate nobody measured is worse than no resolution rate.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, HTTPException, Query, Request

from app.core.container import get_container
from app.repositories import inquiries as inquiry_repo
from app.repositories import ticket_events as ticket_event_repo

router = APIRouter(prefix="/admin/analytics", tags=["analytics"])

# A ceiling on the window, so a hand-edited ?days=100000 cannot ask Postgres to
# bucket the entire table into a series the page then tries to draw.
_MAX_DAYS = 365
_MAX_PAGE = 200


def _admin_email(request: Request) -> str:
    admin = getattr(request.state, "admin", None)
    return admin["email"] if admin else "unknown"


def _window_start(days: int) -> datetime:
    """Midnight UTC, `days - 1` days back, so "7 days" includes today.

    Truncated to the day rather than counting back 168 hours: the chart's
    buckets are days, and a window starting mid-afternoon would leave the
    oldest bar covering a partial day and reading as a slump.
    """
    today = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    return today - timedelta(days=days - 1)


def _fill_days(
    start: datetime,
    days: int,
    inquiry_rows: list[tuple[datetime, int, int]],
    ticket_rows: list[tuple[datetime, int]],
) -> list[dict]:
    """One entry per day in the window, zeros included.

    SQL returns nothing for a day nobody wrote to, and a chart drawn straight
    from that would join Monday to Thursday with a straight line and hide the
    two silent days. The calendar is built here and the counts are dropped into
    it.
    """
    exchanges = {row[0].date(): row[1] for row in inquiry_rows}
    inquiries = {row[0].date(): row[2] for row in inquiry_rows}
    tickets = {row[0].date(): row[1] for row in ticket_rows}

    series = []
    for offset in range(days):
        day = (start + timedelta(days=offset)).date()
        series.append(
            {
                "day": day.isoformat(),
                "exchanges": exchanges.get(day, 0),
                "inquiries": inquiries.get(day, 0),
                "tickets": tickets.get(day, 0),
            }
        )
    return series


@router.get("/stats")
async def stats(days: int = Query(30, ge=1, le=_MAX_DAYS)) -> dict:
    """The headline counts and the daily series, for one window.

    `unclassified` is reported rather than hidden. Those are turns nothing
    classified -- the voice agent has no RAG gate -- and they are in neither
    `inquiries` nor its complement. A page that dropped them would quietly
    understate every total on it.
    """
    since = _window_start(days)

    try:
        async with get_container().session() as session:
            total_exchanges = await inquiry_repo.count_exchanges(session, since=since)
            inquiries = await inquiry_repo.count_inquiries(session, since=since)
            unclassified = await inquiry_repo.count_unclassified(session, since=since)
            answered = await inquiry_repo.count_answered(session, since=since)
            escalated = await inquiry_repo.count_escalated(session, since=since)
            tickets = await ticket_event_repo.count_tickets(session, since=since)
            ticket_threads = await ticket_event_repo.count_threads(session, since=since)
            channels = await inquiry_repo.channel_counts(session, since=since)
            inquiry_days = await inquiry_repo.daily_counts(session, since=since)
            ticket_days = await ticket_event_repo.daily_counts(session, since=since)
    except Exception as exc:
        raise HTTPException(500, f"Could not read the analytics tables: {exc}") from exc

    return {
        "days": days,
        "since": since.date().isoformat(),
        "total_exchanges": total_exchanges,
        "inquiries": inquiries,
        "unclassified": unclassified,
        # Named for what it is. See the module docstring.
        "answered_estimated": answered,
        "escalated": escalated,
        "tickets": tickets,
        "ticket_threads": ticket_threads,
        "channels": [{"channel": name or "unknown", "count": n} for name, n in channels],
        "daily": _fill_days(since, days, inquiry_days, ticket_days),
    }


@router.get("/messages")
async def messages(
    limit: int = Query(50, ge=1, le=_MAX_PAGE),
    offset: int = Query(0, ge=0),
    q: str | None = Query(None, max_length=200),
    channel: str | None = Query(None, max_length=16),
    only_inquiries: bool = False,
    days: int | None = Query(None, ge=1, le=_MAX_DAYS),
) -> dict:
    """One page of exchanges, newest first.

    `total` is how many match the filters, not how many came back, so the page
    can say "51-100 of 4,312" and know whether to enable Next.
    """
    since = _window_start(days) if days else None

    try:
        async with get_container().session() as session:
            rows, total = await inquiry_repo.search_recent(
                session,
                limit=limit,
                offset=offset,
                query=q,
                channel=channel,
                only_inquiries=only_inquiries,
                since=since,
            )
    except Exception as exc:
        raise HTTPException(500, f"Could not read the inquiry log: {exc}") from exc

    items = [_as_dict(row) for row in rows]
    return {"items": items, "count": len(items), "total": total, "limit": limit, "offset": offset}


@router.get("/threads/{thread_id}")
async def thread(thread_id: str) -> dict:
    """Every exchange in one conversation, plus any tickets it produced."""
    try:
        async with get_container().session() as session:
            rows = await inquiry_repo.list_for_thread(session, thread_id, limit=_MAX_PAGE)
            tickets = await ticket_event_repo.list_for_thread(session, thread_id)
    except Exception as exc:
        raise HTTPException(500, f"Could not read that conversation: {exc}") from exc

    if not rows:
        raise HTTPException(404, "No exchanges recorded for that conversation.")

    return {
        "thread_id": thread_id,
        # Oldest first here, unlike the list: this is read as a conversation,
        # and a conversation runs forwards.
        "items": [_as_dict(row) for row in reversed(rows)],
        "count": len(rows),
        "tickets": [
            {
                "zoho_ticket_id": t.zoho_ticket_id,
                "ticket_number": t.ticket_number,
                "classification": t.classification,
                "created_at": t.created_at.isoformat(),
            }
            for t in tickets
        ],
    }


def _as_dict(row) -> dict:
    return {
        "inquiry_id": str(row.inquiry_id),
        "thread_id": row.thread_id,
        "question": row.question,
        "answer": row.answer,
        "asked_at": row.asked_at.isoformat(),
        "channel": row.channel,
        "is_inquiry": row.is_inquiry,
        "chunks_found": row.chunks_found,
        "escalated": row.escalated,
        "tools_used": row.tools_used,
    }
