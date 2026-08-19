"""Inquiry repository.

One row per turn worth keeping the words of. This is an audit log for IT support
to review how well retrieval is doing, the transcript `app.summarizer` reads
back, and most of the numbers behind the admin analytics page. It is not part of
any live flow, so nothing here reads a single row by id.

There is no foreign key to check, so no savepoint and no domain errors: the only
way a write here fails is a genuinely broken database, and that should reach the
caller as-is rather than be dressed up.

Same contract as the other repositories: session first, flush never commit.

WHAT IS AND IS NOT IN HERE

Not every turn. `app.agent.inquiry_log` stores a turn that needed the knowledge
base or that ran a tool, and counts everything else in `smalltalk_counts`
without keeping a word of it. So a total drawn from this table alone is the
number of turns that carried something, never the number of messages that
arrived -- the page has to add the greeting tally to get that.

`is_inquiry` is what the turn needed, not why the row exists:

* TRUE  -- the knowledge base was searched for it
* FALSE -- the ticket flow. A national ID, a phone number, a confirmation
* NULL  -- nothing classified it. Old rows, and any channel that cannot say

That is a narrower meaning than it used to carry, and it is the whole point:
FALSE now means a real turn that is not an inquiry, rather than a greeting, so
`count_inquiries` and `count_ticket_turns` finally partition the table instead
of overlapping.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import Select, func, select

from app.agent.fallbacks import FALLBACK_REPLIES
from app.models import InquiryTable

# Newest first. asked_at defaults to now(), and in Postgres now() is the time
# the *transaction* started, so two rows written in one transaction share a
# timestamp. inquiry_id is a random UUID and cannot break that tie, so equal
# timestamps come back in arbitrary order. It only matters for rows written
# together, which the logging path never does.
_NEWEST_FIRST = InquiryTable.asked_at.desc()


async def log_inquiry(
    session,
    *,
    thread_id: str,
    question: str,
    answer: str,
    channel: str | None = None,
    is_inquiry: bool | None = None,
    chunks_found: int | None = None,
    escalated: bool = False,
    tools_used: list[str] | None = None,
) -> InquiryTable:
    """Record one question and the answer we gave for it.

    Everything after `answer` is what the turn observed about itself, and it
    still defaults to "unknown" so this stays writable by hand and by tests.
    The live path never leans on those defaults: `app.agent.inquiry_log` will
    not call this at all unless the channel classified the turn as an inquiry.
    """
    row = InquiryTable(
        thread_id=thread_id,
        question=question,
        answer=answer,
        channel=channel,
        is_inquiry=is_inquiry,
        chunks_found=chunks_found,
        escalated=escalated,
        tools_used=tools_used,
    )
    session.add(row)
    await session.flush()
    return row


async def list_for_thread(session, thread_id: str, *, limit: int = 100) -> list[InquiryTable]:
    """Every exchange in one conversation, newest first."""
    stmt = (
        select(InquiryTable)
        .where(InquiryTable.thread_id == thread_id)
        .order_by(_NEWEST_FIRST)
        .limit(limit)
    )
    return list((await session.execute(stmt)).scalars())


async def list_recent(session, *, limit: int = 100, offset: int = 0) -> list[InquiryTable]:
    """The latest exchanges across every conversation, for the review screen."""
    stmt = select(InquiryTable).order_by(_NEWEST_FIRST).limit(limit).offset(offset)
    return list((await session.execute(stmt)).scalars())


# --- The review screen's list ----------------------------------------------


def _escape_like(term: str) -> str:
    r"""Neutralise LIKE wildcards in user input.

    Without this a search for "100%" matches every row, and one for "_" matches
    all of them. Backslash first, or it would escape the escapes.
    """
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _filtered(
    stmt: Select,
    *,
    query: str | None,
    channel: str | None,
    only_inquiries: bool,
    since: datetime | None,
) -> Select:
    """The where-clauses shared by the list and its total, applied to either."""
    if query:
        pattern = f"%{_escape_like(query)}%"
        stmt = stmt.where(
            InquiryTable.question.ilike(pattern, escape="\\")
            | InquiryTable.answer.ilike(pattern, escape="\\")
        )
    if channel:
        stmt = stmt.where(InquiryTable.channel == channel)
    if only_inquiries:
        stmt = stmt.where(InquiryTable.is_inquiry.is_(True))
    if since is not None:
        stmt = stmt.where(InquiryTable.asked_at >= since)
    return stmt


async def search_recent(
    session,
    *,
    limit: int = 50,
    offset: int = 0,
    query: str | None = None,
    channel: str | None = None,
    only_inquiries: bool = False,
    since: datetime | None = None,
) -> tuple[list[InquiryTable], int]:
    """One page of exchanges, plus how many match in total.

    The total is a second query rather than a window function: the page needs it
    to draw "showing 1-50 of N" and to know whether there is a next page, and a
    count over an indexed filter is cheaper than carrying it on every row.
    """
    rows_stmt = _filtered(
        select(InquiryTable),
        query=query,
        channel=channel,
        only_inquiries=only_inquiries,
        since=since,
    )
    rows = list(
        (await session.execute(rows_stmt.order_by(_NEWEST_FIRST).limit(limit).offset(offset)))
        .scalars()
    )

    total_stmt = _filtered(
        select(func.count()).select_from(InquiryTable),
        query=query,
        channel=channel,
        only_inquiries=only_inquiries,
        since=since,
    )
    total = (await session.execute(total_stmt)).scalar_one()

    return rows, total


# --- Counts ----------------------------------------------------------------


async def _count_where(session, *conditions, since: datetime | None) -> int:
    stmt = select(func.count()).select_from(InquiryTable)
    for condition in conditions:
        stmt = stmt.where(condition)
    if since is not None:
        stmt = stmt.where(InquiryTable.asked_at >= since)
    return (await session.execute(stmt)).scalar_one()


async def count_stored(session, *, since: datetime | None = None) -> int:
    """Every row in the table.

    NOT the number of messages the bot handled. Greetings never reach this
    table, so the analytics page adds `smalltalk.count` to this to get a real
    total. Named for what it measures so a future caller does not mistake it
    for one.
    """
    return await _count_where(session, since=since)


async def count_inquiries(session, *, since: datetime | None = None) -> int:
    """Turns that needed the knowledge base.

    `is_(True)` rather than a truthiness test, so NULL rows are excluded rather
    than swept in as false-y.
    """
    return await _count_where(session, InquiryTable.is_inquiry.is_(True), since=since)


async def count_ticket_turns(session, *, since: datetime | None = None) -> int:
    """Stored turns that did not need the knowledge base: the ticket flow.

    `is_(False)` and not "everything that is not TRUE", so an unclassified row
    lands in neither this nor `count_inquiries` and has to be reported on its
    own. Adding NULLs here would let a channel that forgot to classify itself
    silently inflate the ticket-flow figure.
    """
    return await _count_where(session, InquiryTable.is_inquiry.is_(False), since=since)


async def count_unclassified(session, *, since: datetime | None = None) -> int:
    """Turns nothing classified either way, so the page can admit to them."""
    return await _count_where(session, InquiryTable.is_inquiry.is_(None), since=since)


async def count_tickets(session, *, since: datetime | None = None) -> int:
    """How many tickets the agent opened.

    This is the whole ticket count now. There was a `ticket_events` table doing
    the same job from the other end, and it is gone: the flag is set on the same
    turn, from `create_ticket`'s success prefix, so counting it here needs no
    second table to keep in step. Zoho still owns what a ticket *is*.

    Counts turns, not ticket ids. One turn opens at most one ticket, so the two
    agree -- except for a ticket opened outside a logged turn, which is not
    counted. `ticket_events` did not count those either.
    """
    return await _count_where(session, InquiryTable.escalated.is_(True), since=since)


async def count_ticket_threads(session, *, since: datetime | None = None) -> int:
    """How many distinct conversations produced a ticket.

    Lower than `count_tickets` whenever one conversation opened more than one,
    which is the signal worth watching: the same person filing three tickets in
    a row usually means the first one did not capture what they wanted.
    """
    stmt = select(func.count(func.distinct(InquiryTable.thread_id))).where(
        InquiryTable.escalated.is_(True)
    )
    if since is not None:
        stmt = stmt.where(InquiryTable.asked_at >= since)
    return (await session.execute(stmt)).scalar_one()


async def count_answered(session, *, since: datetime | None = None) -> int:
    """Inquiries the knowledge base plausibly settled.

    ESTIMATE, NOT MEASUREMENT. Nobody asked the user whether their question was
    resolved, so this is four proxies and-ed together: it was a real question,
    retrieval actually found something, the turn did not end in a ticket, and
    the reply was not one of our canned failures. A user who got a confident,
    wrong answer counts as answered here. Label it as an estimate wherever it is
    displayed.
    """
    return await _count_where(
        session,
        InquiryTable.is_inquiry.is_(True),
        InquiryTable.chunks_found > 0,
        InquiryTable.escalated.is_(False),
        InquiryTable.answer.not_in(FALLBACK_REPLIES),
        since=since,
    )


async def daily_counts(session, *, since: datetime) -> list[tuple[datetime, int, int, int]]:
    """(day, stored, inquiries, tickets) per day since `since`, oldest first.

    Three counts out of one scan, using count(*) FILTER, rather than three
    queries joined back together on the day. `stored` excludes greetings, which
    are not in this table at all -- the caller folds in `smalltalk.daily_counts`
    if it wants a real message total per day.

    Days with no traffic are absent rather than zero -- SQL cannot invent rows
    that were never written. The caller fills the gaps, because only it knows
    which calendar the axis is drawn on.
    """
    day = func.date_trunc("day", InquiryTable.asked_at).label("day")
    stmt = (
        select(
            day,
            func.count().label("stored"),
            func.count().filter(InquiryTable.is_inquiry.is_(True)).label("inquiries"),
            func.count().filter(InquiryTable.escalated.is_(True)).label("tickets"),
        )
        .where(InquiryTable.asked_at >= since)
        .group_by(day)
        .order_by(day)
    )
    return [
        (row.day, row.stored, row.inquiries, row.tickets) for row in (await session.execute(stmt))
    ]


async def channel_summary(
    session, *, since: datetime | None = None
) -> list[tuple[str | None, int, int, int]]:
    """(channel, stored, inquiries, tickets) per surface, busiest first.

    The per-channel table on the analytics page, in one query. A NULL channel is
    returned as itself rather than dropped or renamed: rows written before the
    column existed are still traffic, and hiding them would make the per-channel
    figures fail to add up to the totals beside them.

    `stored - inquiries` is the ticket flow on that channel *plus* anything
    unclassified, which is why this does not return an "other" column ready
    made. The greeting tally lives in another table and is joined in by the
    caller.
    """
    stmt = select(
        InquiryTable.channel,
        func.count().label("stored"),
        func.count().filter(InquiryTable.is_inquiry.is_(True)).label("inquiries"),
        func.count().filter(InquiryTable.escalated.is_(True)).label("tickets"),
    ).group_by(InquiryTable.channel)
    if since is not None:
        stmt = stmt.where(InquiryTable.asked_at >= since)
    stmt = stmt.order_by(func.count().desc())
    return [
        (row.channel, row.stored, row.inquiries, row.tickets)
        for row in (await session.execute(stmt))
    ]
