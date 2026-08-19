"""The greeting tally.

This table exists because the words were deliberately thrown away. Nothing here
can be checked against a transcript, so the arithmetic is the only guarantee
there is, and every count claims something specific that is checked below.

Two things make it different from every other repository in this tree:

* the write is an upsert, so writing twice must add rather than fail or replace
* the key is (day, channel), and `channel` is NOT NULL because Postgres will not
  hold a NULL in a primary key. A caller with no channel must still be counted

`day` is settable on every call so a test can write history. Nothing in the live
path passes it, and it is UTC on purpose: `CURRENT_DATE` would follow the
server's timezone and file a greeting under a day the analytics page is not
looking at.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from app.repositories import smalltalk as repo

pytestmark = pytest.mark.asyncio

TODAY = datetime.now(UTC).date()
YESTERDAY = TODAY - timedelta(days=1)
LAST_WEEK = TODAY - timedelta(days=7)


# ---------------------------------------------------------------------------
# Counting up
# ---------------------------------------------------------------------------


async def test_the_first_greeting_of_the_day_starts_the_count_at_one(session):
    await repo.bump(session, channel="web")

    assert await repo.count(session) == 1


async def test_a_second_greeting_adds_rather_than_replacing(session):
    """The upsert is the whole point. Two greetings must read as two.

    A DO NOTHING conflict clause would silently cap every channel at one per
    day, and the page would look plausible while under-reporting all of it.
    """
    await repo.bump(session, channel="web")
    await repo.bump(session, channel="web")
    await repo.bump(session, channel="web")

    assert await repo.count(session) == 3


async def test_the_same_day_on_two_channels_is_two_separate_tallies(session):
    await repo.bump(session, channel="web")
    await repo.bump(session, channel="voice")

    assert dict(await repo.channel_counts(session)) == {"web": 1, "voice": 1}


async def test_two_days_on_one_channel_are_two_separate_rows(session):
    await repo.bump(session, channel="web", day=TODAY)
    await repo.bump(session, channel="web", day=YESTERDAY)

    assert await repo.count(session) == 2
    assert len(await repo.daily_counts(session, since=LAST_WEEK)) == 2


async def test_bumping_by_more_than_one_is_allowed(session):
    """Nothing in the live path does this. A backfill or a batched write would."""
    await repo.bump(session, channel="web", by=5)
    await repo.bump(session, channel="web", by=2)

    assert await repo.count(session) == 7


# ---------------------------------------------------------------------------
# The channel is half the key, and it cannot be NULL
# ---------------------------------------------------------------------------


async def test_a_caller_with_no_channel_is_counted_as_unknown(session):
    """NULL in a primary key is an integrity error, and a lost greeting.

    Better an honest "unknown" bucket than an exception on the way back to a
    user, which `log_exchange` would swallow and nobody would ever see.
    """
    await repo.bump(session, channel=None)

    assert dict(await repo.channel_counts(session)) == {repo.UNKNOWN_CHANNEL: 1}


async def test_an_empty_channel_string_is_treated_as_unknown_too(session):
    """An empty string is not a channel. It is a caller that named none."""
    await repo.bump(session, channel="")

    assert dict(await repo.channel_counts(session)) == {repo.UNKNOWN_CHANNEL: 1}


async def test_two_unknown_greetings_share_one_bucket(session):
    await repo.bump(session, channel=None)
    await repo.bump(session, channel="")

    assert await repo.count(session) == 2
    assert len(await repo.channel_counts(session)) == 1


async def test_an_over_long_channel_is_truncated_rather_than_lost(session):
    """The column is String(16). A longer value would abort the statement.

    A greeting is not worth an exception, so the name is cut and the count
    survives. Nothing in `src/` writes a name anywhere near the limit; this is
    the backstop for a channel added later.
    """
    await repo.bump(session, channel="a-very-long-channel-name")

    (name, n) = (await repo.channel_counts(session))[0]
    assert len(name) == 16
    assert n == 1


# ---------------------------------------------------------------------------
# Windows
# ---------------------------------------------------------------------------


async def test_since_excludes_older_days(session):
    await repo.bump(session, channel="web", day=LAST_WEEK)
    await repo.bump(session, channel="web", day=TODAY)

    assert await repo.count(session) == 2
    assert await repo.count(session, since=YESTERDAY) == 1


async def test_since_accepts_a_timestamp_and_narrows_it_to_its_day(session):
    """The analytics page works in timestamps; the key is a date.

    Comparing a `date` column against a `datetime` is the kind of mismatch that
    quietly matches nothing, so the repository narrows it. Midday is used here
    on purpose: a naive conversion that truncated the wrong way would drop
    today's greetings.
    """
    await repo.bump(session, channel="web", day=TODAY)

    noon = datetime.combine(TODAY, datetime.min.time(), tzinfo=UTC) + timedelta(hours=12)
    assert await repo.count(session, since=noon) == 1


async def test_since_applies_to_the_channel_breakdown_as_well(session):
    await repo.bump(session, channel="web", day=LAST_WEEK)
    await repo.bump(session, channel="voice", day=TODAY)

    assert dict(await repo.channel_counts(session, since=YESTERDAY)) == {"voice": 1}


# ---------------------------------------------------------------------------
# Empty is zero, never NULL
# ---------------------------------------------------------------------------


async def test_an_empty_table_counts_zero_rather_than_none(session):
    """SUM over no rows is NULL in SQL, and the page would render "null".

    This is the fresh-install case and the quiet-week case at once.
    """
    assert await repo.count(session) == 0


async def test_a_window_with_no_greetings_in_it_counts_zero(session):
    await repo.bump(session, channel="web", day=LAST_WEEK)

    assert await repo.count(session, since=YESTERDAY) == 0


async def test_the_breakdowns_are_empty_lists_rather_than_failing(session):
    assert await repo.channel_counts(session) == []
    assert await repo.daily_counts(session, since=LAST_WEEK) == []


# ---------------------------------------------------------------------------
# Aggregates for the charts
# ---------------------------------------------------------------------------


async def test_daily_counts_come_back_oldest_first(session):
    await repo.bump(session, channel="web", day=TODAY)
    await repo.bump(session, channel="web", day=LAST_WEEK)
    await repo.bump(session, channel="web", day=YESTERDAY)

    rows = await repo.daily_counts(session, since=LAST_WEEK)

    assert [row[0] for row in rows] == [LAST_WEEK, YESTERDAY, TODAY]


async def test_daily_counts_sum_across_channels(session):
    """The chart draws one line for the whole system, not one per channel."""
    await repo.bump(session, channel="web", day=TODAY)
    await repo.bump(session, channel="voice", day=TODAY)
    await repo.bump(session, channel="email", day=TODAY)

    assert await repo.daily_counts(session, since=YESTERDAY) == [(TODAY, 3)]


async def test_a_day_with_no_greetings_is_absent_rather_than_zero(session):
    """SQL cannot invent rows. The caller fills the gap, so it must see one.

    Same contract as `inquiries.daily_counts`, so the page can pad both the
    same way.
    """
    await repo.bump(session, channel="web", day=LAST_WEEK)
    await repo.bump(session, channel="web", day=TODAY)

    rows = await repo.daily_counts(session, since=LAST_WEEK)

    assert len(rows) == 2, "the six empty days in between are not returned"


async def test_channel_counts_are_busiest_first(session):
    await repo.bump(session, channel="voice")
    for _ in range(4):
        await repo.bump(session, channel="web")

    rows = await repo.channel_counts(session)

    assert rows[0] == ("web", 4)
    assert rows[1] == ("voice", 1)


async def test_channel_counts_add_up_days_within_the_window(session):
    """One channel over three days is one row, not three."""
    for day in (LAST_WEEK, YESTERDAY, TODAY):
        await repo.bump(session, channel="web", day=day)

    assert await repo.channel_counts(session) == [("web", 3)]
