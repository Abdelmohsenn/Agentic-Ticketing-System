"""Small-talk repository.

A tally of the turns that were nothing but "hi", "thanks" or "bye", bucketed by
day and channel. There is no row per greeting and there is no text: see
`SmallTalkCountTable` for why the number is kept but the words are not.

Same contract as every other repository: session first, flush never commit.

The write is an upsert, so this module has no savepoint and raises no domain
error. There is no constraint left to trip: a second greeting on a day that
already has a row is the expected case, not a duplicate, and the conflict
clause turns it into an increment rather than a failure.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert

from app.models import SmallTalkCountTable

# What goes in the key when the caller does not know its own channel. A plain
# string rather than NULL because `channel` is half the primary key, and
# Postgres will not accept a NULL there -- every greeting would be lost to an
# integrity error instead of counted.
UNKNOWN_CHANNEL = "unknown"


def _today() -> date:
    """The bucket a greeting arriving now belongs to.

    UTC, to match `_window_start` on the analytics page. Postgres CURRENT_DATE
    would follow the server's timezone instead, so a container started in
    another zone would file the same greeting under a different day than the
    page looks for.
    """
    return datetime.now(UTC).date()


async def bump(
    session,
    *,
    channel: str | None = None,
    day: date | None = None,
    by: int = 1,
) -> None:
    """Count one more greeting on this channel today.

    An upsert, not a read-then-write. Two channels finishing a turn at the same
    moment would both read the same `n` and both write it back plus one, and one
    of the greetings would vanish. `ON CONFLICT DO UPDATE` makes the increment
    the database's problem, which is where it can actually be made atomic.

    `day` is a parameter only so tests can write history. Nothing in the live
    path passes it.
    """
    row = {
        "day": day if day is not None else _today(),
        # A channel longer than the column would abort the whole statement, and
        # a lost greeting count is not worth an exception on the way back to a
        # user. Truncating keeps the tally, in the wrong bucket at worst.
        "channel": (channel or UNKNOWN_CHANNEL)[:16],
        "n": by,
    }

    stmt = insert(SmallTalkCountTable).values(**row)
    # `SmallTalkCountTable.n` on the right-hand side is the *stored* value:
    # inside DO UPDATE a bare column reference means the row already there, and
    # `excluded.n` would mean the one we just tried to insert. Adding `by`
    # directly rather than `excluded.n` keeps that unambiguous.
    await session.execute(
        stmt.on_conflict_do_update(
            index_elements=[SmallTalkCountTable.day, SmallTalkCountTable.channel],
            set_={"n": SmallTalkCountTable.n + by},
        )
    )


def _since_day(since: datetime | date | None) -> date | None:
    """Accept either, because the analytics page works in timestamps.

    The key is a date, so a datetime is narrowed to the day it falls in rather
    than compared against a date and silently matching nothing.
    """
    if since is None:
        return None
    return since.date() if isinstance(since, datetime) else since


async def count(session, *, since: datetime | date | None = None) -> int:
    """How many greetings in the window.

    `coalesce`, because SUM over no rows is NULL rather than 0 and the page
    would render "null" for a quiet week.
    """
    stmt = select(func.coalesce(func.sum(SmallTalkCountTable.n), 0))
    day = _since_day(since)
    if day is not None:
        stmt = stmt.where(SmallTalkCountTable.day >= day)
    return (await session.execute(stmt)).scalar_one()


async def daily_counts(session, *, since: datetime | date) -> list[tuple[date, int]]:
    """(day, greetings) per day since `since`, oldest first.

    Summed across channels, and quiet days are absent rather than zero -- the
    same contract as the inquiry version, so the caller can pad both the same
    way.
    """
    stmt = (
        select(SmallTalkCountTable.day, func.sum(SmallTalkCountTable.n).label("n"))
        .where(SmallTalkCountTable.day >= _since_day(since))
        .group_by(SmallTalkCountTable.day)
        .order_by(SmallTalkCountTable.day)
    )
    return [(row.day, row.n) for row in (await session.execute(stmt))]


async def channel_counts(
    session, *, since: datetime | date | None = None
) -> list[tuple[str, int]]:
    """(channel, greetings) across the window, busiest first."""
    stmt = select(SmallTalkCountTable.channel, func.sum(SmallTalkCountTable.n).label("n"))
    day = _since_day(since)
    if day is not None:
        stmt = stmt.where(SmallTalkCountTable.day >= day)
    stmt = stmt.group_by(SmallTalkCountTable.channel).order_by(
        func.sum(SmallTalkCountTable.n).desc()
    )
    return [(row.channel, row.n) for row in (await session.execute(stmt))]
