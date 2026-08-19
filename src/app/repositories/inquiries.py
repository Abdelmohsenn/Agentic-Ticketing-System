"""Inquiry repository.

One row per question the bot answered. This is an audit log for IT support to
review how well retrieval is doing, plus the numbers behind the admin analytics
page. It is not part of any live flow, so nothing here reads a single row by id.

There is no foreign key to check, so no savepoint and no domain errors: the only
way a write here fails is a genuinely broken database, and that should reach the
caller as-is rather than be dressed up.

Same contract as the other repositories: session first, flush never commit.

On the counts below: `is_inquiry` is a tri-state and every aggregate still
treats it as one, but only TRUE is written any more. `app.agent.inquiry_log`
drops a turn that is not a real question before it reaches this module, so
FALSE and NULL rows are history: greetings written before the filter existed,
and voice turns from when that channel could not classify itself.

That makes `count_exchanges` and `count_inquiries` equal over new data, and
`count_unclassified` zero. They are kept because the old rows are still there
and still have to be countable, and because a page that reported a total it
could not back up would be worse than one that shows two numbers that agree.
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


async def count_exchanges(session, *, since: datetime | None = None) -> int:
    """Every logged turn.

    This used to mean "greetings included" and no longer does: greetings are
    not logged. Over rows written since the filter it equals `count_inquiries`.
    """
    return await _count_where(session, since=since)


async def count_inquiries(session, *, since: datetime | None = None) -> int:
    """Turns that carried a real question.

    `is_(True)` rather than a truthiness test, so NULL rows are excluded rather
    than swept in as false-y.
    """
    return await _count_where(session, InquiryTable.is_inquiry.is_(True), since=since)


async def count_unclassified(session, *, since: datetime | None = None) -> int:
    """Turns nothing classified either way, so the page can admit to them."""
    return await _count_where(session, InquiryTable.is_inquiry.is_(None), since=since)


async def count_escalated(session, *, since: datetime | None = None) -> int:
    """Turns that opened a ticket."""
    return await _count_where(session, InquiryTable.escalated.is_(True), since=since)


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


async def daily_counts(session, *, since: datetime) -> list[tuple[datetime, int, int]]:
    """(day, exchanges, inquiries) per day since `since`, oldest first.

    Days with no traffic are absent rather than zero -- SQL cannot invent rows
    that were never written. The caller fills the gaps, because only it knows
    which calendar the axis is drawn on.
    """
    day = func.date_trunc("day", InquiryTable.asked_at).label("day")
    stmt = (
        select(
            day,
            func.count().label("exchanges"),
            # count(*) FILTER (WHERE ...), so both numbers come out of one scan
            # rather than two queries joined on the day.
            func.count().filter(InquiryTable.is_inquiry.is_(True)).label("inquiries"),
        )
        .where(InquiryTable.asked_at >= since)
        .group_by(day)
        .order_by(day)
    )
    return [(row.day, row.exchanges, row.inquiries) for row in (await session.execute(stmt))]


async def channel_counts(session, *, since: datetime | None = None) -> list[tuple[str | None, int]]:
    """How many exchanges arrived on each surface, busiest first."""
    stmt = select(InquiryTable.channel, func.count().label("n")).group_by(InquiryTable.channel)
    if since is not None:
        stmt = stmt.where(InquiryTable.asked_at >= since)
    stmt = stmt.order_by(func.count().desc())
    return [(row.channel, row.n) for row in (await session.execute(stmt))]
