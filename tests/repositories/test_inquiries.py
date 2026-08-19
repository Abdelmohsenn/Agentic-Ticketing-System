"""The inquiry audit log.

Nothing here feeds a reply, so the risk is not a broken conversation: it is a
review screen and an analytics page that quietly report the wrong numbers. The
tests are written against what each count *claims* to mean, and the searches
are probed with input that looks like SQL wildcards, because the search box is
fed straight from a text field.

Greetings are not in this table. `app.agent.inquiry_log` tallies them in
`smalltalk_counts` and keeps none of their words, so `count_stored` is the
number of turns worth reading and never the number of messages that arrived.
`is_inquiry` FALSE means the ticket flow here, not small talk.

Ordering tests set `asked_at` by hand. The column defaults to `now()`, which in
Postgres is the time the transaction started, and every test here runs inside
one transaction -- so rows written together are tied to the microsecond and
come back in arbitrary order.
"""

from __future__ import annotations

from datetime import timedelta

import pytest

from app.agent.fallbacks import TOOL_CALL_FAILED_MESSAGE
from app.repositories import inquiries as repo
from tests.helpers import make_inquiry, utc_now

pytestmark = pytest.mark.asyncio


async def _add(session, **kwargs):
    row = make_inquiry(**kwargs)
    session.add(row)
    await session.flush()
    return row


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------


async def test_a_logged_exchange_comes_back_with_every_field_it_was_given(session):
    """The audit row is only useful if it keeps what the turn observed."""
    await repo.log_inquiry(
        session,
        thread_id="web-1",
        question="How long is the 9-month track?",
        answer="Nine months.",
        channel="web",
        is_inquiry=True,
        chunks_found=4,
        escalated=False,
        tools_used=["search_kb"],
    )

    (row,) = await repo.list_for_thread(session, "web-1")
    assert row.question == "How long is the 9-month track?"
    assert row.answer == "Nine months."
    assert row.channel == "web"
    assert row.is_inquiry is True
    assert row.chunks_found == 4
    assert row.escalated is False
    assert row.tools_used == ["search_kb"]


async def test_a_turn_nothing_classified_is_stored_as_unknown_not_as_false(session):
    """The voice agent has no gate, so its rows must say "unknown".

    Defaulting these to False would be a lie the analytics page cannot detect:
    a greeting and an unclassified turn would become the same row.
    """
    await repo.log_inquiry(
        session, thread_id="voice-1", question="Hello?", answer="Hello."
    )

    (row,) = await repo.list_for_thread(session, "voice-1")
    assert row.is_inquiry is None
    assert row.chunks_found is None
    assert row.channel is None


async def test_arabic_survives_the_round_trip(session):
    """Most of this knowledge base is Arabic, so the audit log must hold it."""
    question = "ما هي مدة دبلومة التسعة أشهر؟"
    answer = "مدتها تسعة أشهر."
    await repo.log_inquiry(
        session, thread_id="wa-1", question=question, answer=answer, channel="whatsapp"
    )

    (row,) = await repo.list_for_thread(session, "wa-1")
    assert row.question == question
    assert row.answer == answer


async def test_the_same_thread_may_hold_many_exchanges(session):
    """thread_id is deliberately not unique -- one row per exchange."""
    for i in range(3):
        await _add(session, thread_id="web-many", question=f"q{i}", asked_at=utc_now())

    assert len(await repo.list_for_thread(session, "web-many")) == 3


# ---------------------------------------------------------------------------
# Reading one thread
# ---------------------------------------------------------------------------


async def test_a_thread_never_leaks_another_threads_rows(session):
    """The review screen opens one conversation. It must show only that one."""
    await _add(session, thread_id="mine", question="mine")
    await _add(session, thread_id="theirs", question="theirs")

    rows = await repo.list_for_thread(session, "mine")
    assert [r.question for r in rows] == ["mine"]


async def test_a_thread_that_was_never_used_reads_back_empty(session):
    assert await repo.list_for_thread(session, "no-such-thread") == []


async def test_one_thread_comes_back_newest_first(session):
    now = utc_now()
    await _add(session, thread_id="t", question="oldest", asked_at=now - timedelta(hours=2))
    await _add(session, thread_id="t", question="newest", asked_at=now)
    await _add(session, thread_id="t", question="middle", asked_at=now - timedelta(hours=1))

    rows = await repo.list_for_thread(session, "t")
    assert [r.question for r in rows] == ["newest", "middle", "oldest"]


async def test_the_thread_limit_keeps_the_newest_not_the_first_written(session):
    """A limit that returned the oldest rows would show a stale conversation."""
    now = utc_now()
    await _add(session, thread_id="t", question="old", asked_at=now - timedelta(hours=1))
    await _add(session, thread_id="t", question="new", asked_at=now)

    rows = await repo.list_for_thread(session, "t", limit=1)
    assert [r.question for r in rows] == ["new"]


# ---------------------------------------------------------------------------
# The search box. Fed straight from a text field, so it gets hostile input.
# ---------------------------------------------------------------------------


async def test_a_percent_sign_searches_for_a_percent_sign(session):
    """A search for "100%" must not match every row.

    Unescaped, `%` is the LIKE "match anything" wildcard, so this query would
    return the whole table and look like it worked.
    """
    await _add(session, question="Is the pass mark 100% of the exam?")
    await _add(session, question="When do applications open?")

    rows, total = await repo.search_recent(session, query="100%")

    assert total == 1
    assert "100%" in rows[0].question


async def test_an_underscore_searches_for_an_underscore(session):
    """Unescaped, `_` matches any single character, so this matches everything."""
    await _add(session, question="What does track_id mean?")
    await _add(session, question="When do applications open?")

    rows, total = await repo.search_recent(session, query="track_id")

    assert total == 1
    assert "track_id" in rows[0].question


async def test_a_backslash_does_not_break_the_escape(session):
    """Backslash is the escape character itself, so it has to be escaped first."""
    await _add(session, question=r"Use the path C:\data\kb")
    await _add(session, question="When do applications open?")

    _rows, total = await repo.search_recent(session, query=r"C:\data")

    assert total == 1


async def test_a_lone_percent_matches_only_rows_containing_one(session):
    """The pathological case: a query that is nothing but a wildcard."""
    await _add(session, question="Coverage is 80% this term")
    await _add(session, question="No digits here")

    _rows, total = await repo.search_recent(session, query="%")

    assert total == 1


async def test_search_looks_at_the_answer_as_well_as_the_question(session):
    """Support searches for what the bot said, not only what was asked."""
    await _add(session, question="Fees?", answer="The 9-month track costs nothing.")

    _rows, total = await repo.search_recent(session, query="costs nothing")
    assert total == 1


async def test_search_ignores_case(session):
    await _add(session, question="When do APPLICATIONS open?")

    _rows, total = await repo.search_recent(session, query="applications")
    assert total == 1


async def test_search_finds_arabic(session):
    await _add(session, question="ما هي مواعيد التقديم؟")

    _rows, total = await repo.search_recent(session, query="التقديم")
    assert total == 1


async def test_an_empty_query_is_not_a_filter(session):
    """Empty means "no search", not "match the empty string"."""
    await _add(session, question="a")
    await _add(session, question="b")

    _rows, total = await repo.search_recent(session, query="")
    assert total == 2


async def test_the_total_counts_every_match_not_just_the_page(session):
    """The page draws "showing 1-2 of N" from this. A capped N would misreport."""
    for i in range(5):
        await _add(session, question=f"applications {i}", asked_at=utc_now())

    rows, total = await repo.search_recent(session, query="applications", limit=2)

    assert len(rows) == 2
    assert total == 5


async def test_paging_walks_the_rows_without_repeating_one(session):
    now = utc_now()
    for i in range(4):
        await _add(session, question=f"q{i}", asked_at=now - timedelta(minutes=i))

    first, _ = await repo.search_recent(session, limit=2, offset=0)
    second, _ = await repo.search_recent(session, limit=2, offset=2)

    seen = [r.question for r in first] + [r.question for r in second]
    assert seen == ["q0", "q1", "q2", "q3"]
    assert len(set(seen)) == 4


async def test_the_channel_filter_is_exact_not_a_prefix(session):
    await _add(session, channel="web", question="on web")
    await _add(session, channel="whatsapp", question="on whatsapp")

    rows, total = await repo.search_recent(session, channel="web")

    assert total == 1
    assert rows[0].question == "on web"


async def test_only_inquiries_drops_the_ticket_flow_and_the_unclassified_alike(session):
    """NULL is not "not a question", but it is not a question either.

    The checkbox on the review screen means "questions the knowledge base
    answered", so a ticket-flow row is filtered out exactly like an
    unclassified one, even though both are real turns worth having stored.
    """
    await _add(session, question="real", is_inquiry=True)
    await _add(session, question="ticket flow", is_inquiry=False)
    await _add(session, question="unknown", is_inquiry=None)

    rows, total = await repo.search_recent(session, only_inquiries=True)

    assert total == 1
    assert rows[0].question == "real"


async def test_since_excludes_older_rows(session):
    now = utc_now()
    await _add(session, question="old", asked_at=now - timedelta(days=2))
    await _add(session, question="recent", asked_at=now)

    rows, total = await repo.search_recent(session, since=now - timedelta(days=1))

    assert total == 1
    assert rows[0].question == "recent"


async def test_filters_combine_rather_than_replace_each_other(session):
    """Two filters must both apply. Either one alone would return more.

    Answers are set explicitly here: the default one mentions applications, and
    search covers the answer as well, so it would match rows this is trying to
    exclude.
    """
    await _add(session, question="applications", answer="a", channel="web")
    await _add(session, question="applications", answer="b", channel="voice")
    await _add(session, question="something else", answer="c", channel="web")

    rows, total = await repo.search_recent(session, query="applications", channel="web")

    assert total == 1
    assert rows[0].channel == "web"


# ---------------------------------------------------------------------------
# Counts. Each one claims something specific; each claim is checked.
#
# The three classification counts partition the table and the page adds them
# up, so a row that lands in two of them, or in none, is a wrong number on
# screen rather than a failure anywhere.
# ---------------------------------------------------------------------------


async def test_stored_counts_every_row_whatever_it_was_classified_as(session):
    await _add(session, is_inquiry=True)
    await _add(session, is_inquiry=False)
    await _add(session, is_inquiry=None)

    assert await repo.count_stored(session) == 3


async def test_stored_is_not_the_number_of_messages_that_arrived(session):
    """The name is the test. Greetings are not in this table at all.

    They are a tally in `smalltalk_counts`, so anything reading this as a
    message total under-reports by every greeting the system ever answered.
    That was the old `count_exchanges`, and the analytics page subtracted its
    way to a small-talk figure that was structurally always zero.
    """
    await _add(session, is_inquiry=True)

    assert await repo.count_stored(session) == 1


async def test_inquiries_excludes_null_rather_than_treating_it_as_false(session):
    """`is_(True)` not truthiness. A NULL row was never classified.

    Counting it either way would be inventing a measurement nobody made.
    """
    await _add(session, is_inquiry=True)
    await _add(session, is_inquiry=False)
    await _add(session, is_inquiry=None)

    assert await repo.count_inquiries(session) == 1
    assert await repo.count_unclassified(session) == 1


async def test_ticket_turns_are_the_stored_rows_that_needed_no_knowledge_base(session):
    """FALSE means the ticket flow now, not a greeting.

    A national ID, a phone number, a confirmation. Real turns, stored on
    purpose, and not questions the knowledge base answered.
    """
    await _add(session, is_inquiry=False)
    await _add(session, is_inquiry=False)
    await _add(session, is_inquiry=True)

    assert await repo.count_ticket_turns(session) == 2


async def test_ticket_turns_does_not_sweep_in_the_unclassified(session):
    """`is_(False)`, not "everything that is not TRUE".

    A channel that forgot to classify itself would otherwise inflate the
    ticket-flow figure silently, and the page would have no way to tell.
    """
    await _add(session, is_inquiry=None)

    assert await repo.count_ticket_turns(session) == 0
    assert await repo.count_unclassified(session) == 1


async def test_the_three_classification_counts_add_up_to_every_stored_row(session):
    """inquiries + ticket flow + unclassified must equal the table.

    If they do not, the analytics page is dropping rows silently.
    """
    await _add(session, is_inquiry=True)
    await _add(session, is_inquiry=True)
    await _add(session, is_inquiry=False)
    await _add(session, is_inquiry=None)

    stored = await repo.count_stored(session)
    inquiries = await repo.count_inquiries(session)
    ticket_turns = await repo.count_ticket_turns(session)
    unclassified = await repo.count_unclassified(session)

    assert (inquiries, ticket_turns, unclassified) == (2, 1, 1)
    assert inquiries + ticket_turns + unclassified == stored


# ---------------------------------------------------------------------------
# Tickets. This is the whole ticket count now; `ticket_events` is gone.
# ---------------------------------------------------------------------------


async def test_tickets_counts_only_turns_that_opened_one(session):
    await _add(session, escalated=True)
    await _add(session, escalated=False)

    assert await repo.count_tickets(session) == 1


async def test_a_ticket_turn_is_counted_whether_or_not_it_was_an_inquiry(session):
    """Escalation is independent of the classification, and must stay so.

    Someone can ask a real question, get a poor answer and file a ticket in one
    turn; someone else files one straight out of the ticket flow. Both are
    tickets. Tying this to `is_inquiry` would drop whichever kind the page was
    not looking at.
    """
    await _add(session, is_inquiry=True, escalated=True)
    await _add(session, is_inquiry=False, escalated=True)
    await _add(session, is_inquiry=None, escalated=True)

    assert await repo.count_tickets(session) == 3


async def test_ticket_threads_counts_conversations_not_tickets(session):
    """One conversation filing three tickets is one thread and three tickets.

    That gap is the signal worth watching: it usually means the first ticket did
    not capture what the person wanted.
    """
    for _ in range(3):
        await _add(session, thread_id="busy", escalated=True, asked_at=utc_now())
    await _add(session, thread_id="other", escalated=True)

    assert await repo.count_tickets(session) == 4
    assert await repo.count_ticket_threads(session) == 2


async def test_ticket_threads_ignores_threads_that_opened_nothing(session):
    """A conversation with no ticket must not be counted as having one."""
    await _add(session, thread_id="asked-only", escalated=False)
    await _add(session, thread_id="filed", escalated=True)

    assert await repo.count_ticket_threads(session) == 1


# ---------------------------------------------------------------------------
# The answered estimate
# ---------------------------------------------------------------------------


async def test_answered_needs_all_four_proxies_at_once(session):
    """The estimate is four conditions and-ed. Each one alone must disqualify."""
    await _add(session, question="good", is_inquiry=True, chunks_found=2, escalated=False)

    # Fails one condition each. None of these may count as answered.
    await _add(session, question="ticket flow", is_inquiry=False, chunks_found=2)
    await _add(session, question="nothing retrieved", is_inquiry=True, chunks_found=0)
    await _add(session, question="ticketed", is_inquiry=True, chunks_found=2, escalated=True)
    await _add(
        session,
        question="canned failure",
        is_inquiry=True,
        chunks_found=2,
        answer=TOOL_CALL_FAILED_MESSAGE,
    )

    assert await repo.count_answered(session) == 1


async def test_a_turn_that_retrieved_nothing_is_not_answered(session):
    """chunks_found = 0 means the knowledge base had nothing to offer."""
    await _add(session, is_inquiry=True, chunks_found=0, escalated=False)

    assert await repo.count_answered(session) == 0


async def test_an_unclassified_turn_is_never_counted_as_answered(session):
    """NULL chunks_found cannot satisfy `> 0`, and NULL is_inquiry is not True."""
    await _add(session, is_inquiry=None, chunks_found=None, escalated=False)

    assert await repo.count_answered(session) == 0


async def test_every_count_is_zero_on_an_empty_table(session):
    """A fresh install must report nothing, not crash on a missing aggregate."""
    assert await repo.count_stored(session) == 0
    assert await repo.count_inquiries(session) == 0
    assert await repo.count_ticket_turns(session) == 0
    assert await repo.count_unclassified(session) == 0
    assert await repo.count_tickets(session) == 0
    assert await repo.count_ticket_threads(session) == 0
    assert await repo.count_answered(session) == 0


async def test_since_applies_to_the_counts_as_well(session):
    now = utc_now()
    await _add(session, is_inquiry=True, asked_at=now - timedelta(days=5))
    await _add(session, is_inquiry=True, asked_at=now)

    assert await repo.count_stored(session) == 2
    assert await repo.count_stored(session, since=now - timedelta(days=1)) == 1


async def test_since_applies_to_the_ticket_counts_too(session):
    now = utc_now()
    await _add(session, thread_id="old", escalated=True, asked_at=now - timedelta(days=5))
    await _add(session, thread_id="new", escalated=True, asked_at=now)

    since = now - timedelta(days=1)
    assert await repo.count_tickets(session, since=since) == 1
    assert await repo.count_ticket_threads(session, since=since) == 1


# ---------------------------------------------------------------------------
# Aggregates for the charts
# ---------------------------------------------------------------------------


async def test_daily_counts_group_by_day_and_come_back_oldest_first(session):
    now = utc_now()
    await _add(session, is_inquiry=True, asked_at=now - timedelta(days=2))
    await _add(session, is_inquiry=True, asked_at=now - timedelta(days=2))
    await _add(session, is_inquiry=False, asked_at=now)

    rows = await repo.daily_counts(session, since=now - timedelta(days=7))

    assert len(rows) == 2
    assert rows[0][0] < rows[1][0], "oldest first"
    assert rows[0][1:] == (2, 2, 0), "two stored, both inquiries, no tickets"
    assert rows[1][1:] == (1, 0, 0), "one stored, not an inquiry"


async def test_daily_counts_report_tickets_per_day(session):
    """The ticket series comes out of this table now, not a second one."""
    now = utc_now()
    await _add(session, is_inquiry=True, escalated=True, asked_at=now)
    await _add(session, is_inquiry=True, escalated=False, asked_at=now)

    ((_day, stored, inquiries, tickets),) = await repo.daily_counts(
        session, since=now - timedelta(days=1)
    )

    assert (stored, inquiries, tickets) == (2, 2, 1)


async def test_a_day_with_no_traffic_is_absent_rather_than_zero(session):
    """SQL cannot invent rows. The caller fills the gap, so it must see one.

    A caller that assumed a row per day would silently draw the wrong axis.
    """
    now = utc_now()
    await _add(session, asked_at=now - timedelta(days=3))
    await _add(session, asked_at=now)

    rows = await repo.daily_counts(session, since=now - timedelta(days=7))

    assert len(rows) == 2, "the two empty days in between are not returned"


async def test_daily_counts_are_empty_when_nothing_is_in_range(session):
    now = utc_now()
    await _add(session, asked_at=now - timedelta(days=30))

    assert await repo.daily_counts(session, since=now - timedelta(days=1)) == []


# ---------------------------------------------------------------------------
# The per-channel table
# ---------------------------------------------------------------------------


async def test_channel_summary_is_busiest_first(session):
    for _ in range(3):
        await _add(session, channel="web")
    await _add(session, channel="voice")

    rows = await repo.channel_summary(session)

    assert rows[0][:2] == ("web", 3)
    assert rows[1][:2] == ("voice", 1)


async def test_channel_summary_splits_each_number_by_channel(session):
    """The four figures on the page, per surface, out of one query."""
    await _add(session, channel="web", is_inquiry=True)
    await _add(session, channel="web", is_inquiry=False, escalated=True)
    await _add(session, channel="voice", is_inquiry=True)

    rows = {row[0]: row[1:] for row in await repo.channel_summary(session)}

    assert rows["web"] == (2, 1, 1), "two stored, one inquiry, one ticket"
    assert rows["voice"] == (1, 1, 0)


async def test_channel_summary_reports_the_null_channel_rather_than_dropping_it(session):
    """A row with no channel is still traffic.

    Dropping it would make the per-channel table fail to add up to the totals
    printed directly above it, which is worse than an "unknown" line.
    """
    await _add(session, channel=None)
    await _add(session, channel="web")

    rows = {row[0]: row[1] for row in await repo.channel_summary(session)}

    assert rows[None] == 1
    assert rows["web"] == 1


async def test_channel_summary_totals_agree_with_the_flat_counts(session):
    """The page prints both. If they disagree, one of them is a lie."""
    await _add(session, channel="web", is_inquiry=True)
    await _add(session, channel="voice", is_inquiry=False, escalated=True)
    await _add(session, channel=None, is_inquiry=None)

    rows = await repo.channel_summary(session)

    assert sum(row[1] for row in rows) == await repo.count_stored(session)
    assert sum(row[2] for row in rows) == await repo.count_inquiries(session)
    assert sum(row[3] for row in rows) == await repo.count_tickets(session)


async def test_channel_summary_honours_the_window(session):
    now = utc_now()
    await _add(session, channel="web", asked_at=now - timedelta(days=5))
    await _add(session, channel="voice", asked_at=now)

    rows = await repo.channel_summary(session, since=now - timedelta(days=1))

    assert [row[0] for row in rows] == ["voice"]
