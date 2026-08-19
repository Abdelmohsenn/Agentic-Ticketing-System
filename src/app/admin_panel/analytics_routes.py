"""
analytics_routes.py (admin panel)

Read-only endpoints behind the chat analytics page: the headline counts, the
per-day series under them, the per-channel breakdown, and the paginated log of
exchanges.

Nothing here writes. Every number comes from `inquiries` and `smalltalk_counts`,
both written on the chat path, so a slow query here can make the page late but
can never affect an answer.

TWO TABLES, ONE TOTAL

`inquiries` holds the turns worth keeping the words of. Greetings are not in it;
they are a tally in `smalltalk_counts` with no text. So no single query can
answer "how many messages arrived", and every total on this page is one count
from each table added together. That is deliberate, and it is what the storage
rule in `app.agent.inquiry_log` buys: the number survives without a table full
of "hi".

The page used to subtract its way to that figure, `total_exchanges` minus
inquiries minus unclassified, against a table that only ever held inquiries. It
rendered 0 on every window it ever drew.

Tickets are counted here too, off `inquiries.escalated`. There is no
`ticket_events` table any more: the flag is set on the same turn that opened the
ticket, so one table answers it and there is no second one to drift. Zoho still
owns what a ticket *is*.

One number on this page is an estimate rather than a measurement, and the API
says so in its own field name: `answered_estimated`. Nobody ever asked a user
whether their question was resolved, so it is inferred from four things we do
know -- see `inquiries.count_answered`. The page must keep the caveat attached
to it; a resolution rate nobody measured is worse than no resolution rate.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

from fastapi import APIRouter, HTTPException, Query, Request

from app.core.container import get_container
from app.repositories import inquiries as inquiry_repo
from app.repositories import smalltalk as smalltalk_repo

router = APIRouter(prefix="/admin/analytics", tags=["analytics"])

# A ceiling on the window, so a hand-edited ?days=100000 cannot ask Postgres to
# bucket the entire table into a series the page then tries to draw.
_MAX_DAYS = 365
_MAX_PAGE = 200

# What a row with no channel is called on the way out. The column is nullable on
# `inquiries` and NOT NULL on `smalltalk_counts`, which writes this same string.
# Naming them alike is what lets the two halves of one channel's row be added
# together instead of appearing as two separate channels.
_UNKNOWN = "unknown"

# Every surface the assistant answers on, in the order the page lists them.
#
# Reported whether or not they carried traffic, so the table and the filter show
# the same five rows on a quiet Monday as on a busy one. A channel that only
# appears once it has data is worse than useless on this page: a silent WhatsApp
# integration looks identical to a WhatsApp integration nobody has wired up yet,
# and those need very different responses.
#
# Deliberately a copy of `app.agent.tools.definitions.Channel` rather than an
# import of it. That module pulls in LangChain and the Zoho adapter, and the
# admin panel runs as its own process specifically so it does not carry the chat
# app's dependencies. `test_analytics_routes.py` fails if the two drift.
KNOWN_CHANNELS = ("web", "whatsapp", "messenger", "email", "voice")

# One channel's row before either table has been read into it.
_EMPTY_CHANNEL = {"messages": 0, "inquiries": 0, "other": 0, "tickets": 0}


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
    inquiry_rows: list[tuple[datetime, int, int, int]],
    smalltalk_rows: list[tuple[date, int]],
) -> list[dict]:
    """One entry per day in the window, zeros included.

    SQL returns nothing for a day nobody wrote to, and a chart drawn straight
    from that would join Monday to Thursday with a straight line and hide the
    two silent days. The calendar is built here and the counts are dropped into
    it.

    `messages` adds the two tables back together, so a day of nothing but
    greetings shows real traffic rather than an empty bar.
    """
    stored = {row[0].date(): row[1] for row in inquiry_rows}
    inquiries = {row[0].date(): row[2] for row in inquiry_rows}
    tickets = {row[0].date(): row[3] for row in inquiry_rows}
    smalltalk = {row[0]: row[1] for row in smalltalk_rows}

    series = []
    for offset in range(days):
        day = (start + timedelta(days=offset)).date()
        day_stored = stored.get(day, 0)
        day_inquiries = inquiries.get(day, 0)
        day_smalltalk = smalltalk.get(day, 0)
        series.append(
            {
                "day": day.isoformat(),
                "messages": day_stored + day_smalltalk,
                "inquiries": day_inquiries,
                # Everything that was not a knowledge base question: the ticket
                # flow, plus the greetings that were only ever counted.
                "other": day_stored - day_inquiries + day_smalltalk,
                "tickets": tickets.get(day, 0),
            }
        )
    return series


def _merge_channels(
    inquiry_rows: list[tuple[str | None, int, int, int]],
    smalltalk_rows: list[tuple[str, int]],
) -> list[dict]:
    """One row per channel, with both tables' halves added together.

    Every channel in `KNOWN_CHANNELS` gets a row whether or not it carried
    anything, so the page always lists the same surfaces and a zero reads as
    "nothing happened here" rather than as "this does not exist".

    Beyond those, a channel can appear in either table alone. A surface that
    only ever got greetings has no `inquiries` rows at all, and one where every
    turn was a real question has no tally. So this is a union of three key sets,
    not a walk down one of them with lookups into the others.

    `unknown` is NOT seeded. It is not a surface, it is rows written before the
    `channel` column existed, and an empty "unknown" line on a clean database
    would look like a bug.
    """
    merged: dict[str, dict] = {
        name: {"channel": name, **_EMPTY_CHANNEL} for name in KNOWN_CHANNELS
    }

    def row_for(channel: str | None) -> dict:
        name = channel or _UNKNOWN
        return merged.setdefault(name, {"channel": name, **_EMPTY_CHANNEL})

    for channel, stored, inquiries, tickets in inquiry_rows:
        row = row_for(channel)
        row["messages"] += stored
        row["inquiries"] += inquiries
        # Unclassified rows land in "other" rather than in "inquiries". They are
        # rows from before the classification existed, and counting them as
        # questions would overstate the one number this page is really about.
        row["other"] += stored - inquiries
        row["tickets"] += tickets

    for channel, n in smalltalk_rows:
        row = row_for(channel)
        row["messages"] += n
        row["other"] += n

    # Busiest first, then the declared order. Without the tiebreak every quiet
    # channel is equal on the sort key and their order would be whatever the
    # dict happened to hold, so the table would reshuffle itself between two
    # refreshes that returned identical data.
    def rank(row: dict) -> tuple[int, int, str]:
        name = row["channel"]
        declared = KNOWN_CHANNELS.index(name) if name in KNOWN_CHANNELS else len(KNOWN_CHANNELS)
        return (-row["messages"], declared, name)

    return sorted(merged.values(), key=rank)


@router.get("/stats")
async def stats(days: int = Query(30, ge=1, le=_MAX_DAYS)) -> dict:
    """The headline counts, the daily series, and the per-channel table.

    `unclassified` is reported rather than hidden. Those are turns nothing
    classified, and they are in neither `inquiries` nor its complement. A page
    that dropped them would quietly understate every total on it.
    """
    since = _window_start(days)

    try:
        async with get_container().session() as session:
            stored = await inquiry_repo.count_stored(session, since=since)
            inquiries = await inquiry_repo.count_inquiries(session, since=since)
            unclassified = await inquiry_repo.count_unclassified(session, since=since)
            answered = await inquiry_repo.count_answered(session, since=since)
            tickets = await inquiry_repo.count_tickets(session, since=since)
            ticket_threads = await inquiry_repo.count_ticket_threads(session, since=since)
            inquiry_channels = await inquiry_repo.channel_summary(session, since=since)
            inquiry_days = await inquiry_repo.daily_counts(session, since=since)

            smalltalk = await smalltalk_repo.count(session, since=since)
            smalltalk_channels = await smalltalk_repo.channel_counts(session, since=since)
            smalltalk_days = await smalltalk_repo.daily_counts(session, since=since)
    except Exception as exc:
        raise HTTPException(500, f"Could not read the analytics tables: {exc}") from exc

    return {
        "days": days,
        "since": since.date().isoformat(),
        # Every turn a user took, whether or not a word of it was kept.
        "messages": stored + smalltalk,
        "inquiries": inquiries,
        # The complement, by construction rather than by a second measurement:
        # messages minus inquiries. The ticket flow, the greetings, and the
        # handful of rows nothing ever classified.
        "other_messages": stored - inquiries + smalltalk,
        "tickets": tickets,
        "ticket_threads": ticket_threads,
        # `other_messages` broken into its parts, so the split can be checked
        # rather than taken on trust.
        "smalltalk": smalltalk,
        "ticket_turns": stored - inquiries - unclassified,
        "unclassified": unclassified,
        # Named for what it is. See the module docstring.
        "answered_estimated": answered,
        "channels": _merge_channels(inquiry_channels, smalltalk_channels),
        "daily": _fill_days(since, days, inquiry_days, smalltalk_days),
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

    Greetings are not here and cannot be: nothing about them was stored beyond
    the fact that they happened. This lists what was kept, which is the ticket
    flow and the knowledge base questions.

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
    """Every stored exchange in one conversation.

    The tickets it opened are the turns flagged `escalated`, which are already
    in the list rather than alongside it. There is no separate ticket record to
    join any more, and so no Zoho ticket number here: the turn that opened it is
    shown instead, which is the part worth reading.
    """
    try:
        async with get_container().session() as session:
            rows = await inquiry_repo.list_for_thread(session, thread_id, limit=_MAX_PAGE)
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
        "tickets": sum(1 for row in rows if row.escalated),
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
