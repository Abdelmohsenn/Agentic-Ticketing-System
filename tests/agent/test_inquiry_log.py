"""The audit-log side errand, and the split in front of it.

`log_exchange` sits on the way back to the user on every channel. It has two
jobs and they pull in opposite directions.

The first is that it must never make things worse: a database that is down, a
repository that raises, a row that will not fit -- none of it may turn a good
answer into an error. So most of these tests break the write on purpose and
assert the caller never notices.

The second is that it splits every turn two ways, and that split is the whole
reason this module exists. A turn that needed the knowledge base, or that ran a
tool, is stored with its words in `inquiries`. Everything else -- "hi",
"thanks", "bye" -- adds one to a tally in `smalltalk_counts` and its words are
thrown away.

Neither half may swallow the other. A greeting in the table makes the table
unreadable by hand, which is what it is for. A ticket-flow turn in the tally
loses the national ID that `app.summarizer.session_summary` reads back out of
it, and every summary silently stops being written.

Every test below that is not about the split passes `is_inquiry=True`
explicitly, or it would prove nothing: a tallied turn and a clipped row look
identical from the outside if you only check that no full row appeared.
"""

from __future__ import annotations

import pytest

from app.agent import inquiry_log
from app.repositories import inquiries as inquiry_repo
from app.repositories import smalltalk as smalltalk_repo

pytestmark = pytest.mark.asyncio

THREAD = "web-log-1"


@pytest.fixture
def logged(session, monkeypatch):
    """Point `log_exchange` at the rolled-back test session.

    `session_scope` commits, which on this session releases a savepoint rather
    than committing the outer transaction, so isolation still holds. The
    context manager must not close the session, or the rollback at teardown
    would have nothing left to roll back.
    """

    class _Factory:
        def __call__(self):
            return self

        async def __aenter__(self):
            return session

        async def __aexit__(self, *exc):
            return False

    monkeypatch.setattr(inquiry_log, "session_factory", _Factory())
    return session


async def _rows(session, thread_id: str = THREAD):
    return await inquiry_repo.list_for_thread(session, thread_id)


async def _greetings(session) -> int:
    """How many turns were tallied rather than stored.

    Read through the repository rather than by counting rows: a greeting is an
    increment on an existing row as often as it is a new one, so a row count
    would answer a different question.
    """
    return await smalltalk_repo.count(session)


# ---------------------------------------------------------------------------
# It writes
# ---------------------------------------------------------------------------


async def test_an_exchange_reaches_the_table_with_everything_it_was_told(logged):
    await inquiry_log.log_exchange(
        thread_id=THREAD,
        question="When do applications open?",
        answer="In September.",
        channel="web",
        is_inquiry=True,
        chunks_found=3,
        escalated=False,
        tools_used=["search_kb"],
    )

    (row,) = await _rows(logged)
    assert row.question == "When do applications open?"
    assert row.answer == "In September."
    assert row.channel == "web"
    assert row.is_inquiry is True
    assert row.chunks_found == 3
    assert row.tools_used == ["search_kb"]


async def test_an_inquiry_that_searched_and_found_nothing_still_reaches_the_table(
    logged,
):
    """0 chunks is a real fact about a real question, not a reason to drop it.

    These are the rows most worth reading: someone asked, the channel agreed it
    was a question, and the knowledge base had nothing for them.
    """
    await inquiry_log.log_exchange(
        thread_id=THREAD,
        question="Do you teach COBOL?",
        answer="I could not find that.",
        channel="web",
        is_inquiry=True,
        chunks_found=0,
    )

    (row,) = await _rows(logged)
    assert row.chunks_found == 0


async def test_arabic_reaches_the_table_unchanged(logged):
    await inquiry_log.log_exchange(
        thread_id=THREAD,
        question="ما هي مواعيد التقديم؟",
        answer="في سبتمبر.",
        is_inquiry=True,
    )

    (row,) = await _rows(logged)
    assert row.question == "ما هي مواعيد التقديم؟"


# ---------------------------------------------------------------------------
# The split: stored with its words, or counted and forgotten
# ---------------------------------------------------------------------------


async def test_a_greeting_is_counted_but_its_words_are_not_kept(logged):
    """A greeting is a complete turn with a real answer. It is still not content.

    Both halves are asserted. Only checking that no row appeared would pass just
    as well if the turn had been dropped on the floor, which is what this module
    used to do, and which is what made the analytics page report zero greetings
    on every window it ever drew.
    """
    await inquiry_log.log_exchange(
        thread_id=THREAD,
        question="hi",
        answer="Hello! How can I help?",
        channel="web",
        is_inquiry=False,
    )

    assert await _rows(logged) == []
    assert await _greetings(logged) == 1


async def test_the_ticket_flow_is_stored_even_though_it_is_not_an_inquiry(logged):
    """A national ID is not a question, and the row is not optional.

    `app.summarizer.session_summary` digs the national ID out of exactly these
    rows to decide whose profile a conversation belongs to. Tally this turn
    instead and every summary quietly stops being written, with nothing failing
    anywhere to say so.
    """
    await inquiry_log.log_exchange(
        thread_id=THREAD,
        question="my id is 29801011234567",
        answer="Thank you. I have sent a code to your email.",
        channel="web",
        is_inquiry=False,
        tools_used=["check_national_id", "request_otp"],
    )

    (row,) = await _rows(logged)
    assert row.question == "my id is 29801011234567"
    # Stored, and still honestly marked as not a knowledge base question.
    assert row.is_inquiry is False
    assert await _greetings(logged) == 0


async def test_a_polite_goodbye_is_counted_even_though_it_called_a_tool(logged):
    """`end_chat_session` is how "that is all, thanks" reaches us.

    A tool call normally earns a row. This one does not, because it carries
    nothing but the fact that the user is finished, and treating it as content
    would put every farewell in the table.
    """
    await inquiry_log.log_exchange(
        thread_id=THREAD,
        question="that is everything, thanks",
        answer="Glad I could help.",
        channel="web",
        is_inquiry=False,
        tools_used=["end_chat_session"],
    )

    assert await _rows(logged) == []
    assert await _greetings(logged) == 1


async def test_the_voice_goodbye_tool_is_treated_the_same_way(logged):
    """Voice calls it `end_call`. Same meaning, so the same outcome.

    Both names live in this module rather than one in each channel, so no
    channel can start writing farewells by keeping its own list.
    """
    await inquiry_log.log_exchange(
        thread_id=THREAD,
        question="ok, bye",
        answer="Goodbye!",
        channel="voice",
        is_inquiry=False,
        tools_used=["end_call"],
    )

    assert await _rows(logged) == []
    assert await _greetings(logged) == 1


async def test_a_real_tool_alongside_the_goodbye_still_earns_a_row(logged):
    """Someone who files a ticket and then rings off in the same turn.

    The farewell tool is subtracted from the set, not used to veto it. Letting
    it veto would lose the ticket-flow turn whenever the model tidied up in the
    same breath.
    """
    await inquiry_log.log_exchange(
        thread_id=THREAD,
        question="yes open it, and that is all",
        answer="Ticket opened. Goodbye!",
        channel="web",
        is_inquiry=False,
        tools_used=["create_ticket", "end_chat_session"],
        escalated=True,
    )

    (row,) = await _rows(logged)
    assert row.escalated is True
    assert await _greetings(logged) == 0


async def test_an_inquiry_is_stored_even_with_no_tools_at_all(logged):
    """The gate said yes. That is enough on its own, tools or not."""
    await inquiry_log.log_exchange(
        thread_id=THREAD,
        question="how long is the 9-month track?",
        answer="Nine months.",
        channel="web",
        is_inquiry=True,
    )

    (row,) = await _rows(logged)
    assert row.is_inquiry is True
    assert await _greetings(logged) == 0


async def test_an_unclassified_turn_with_nothing_in_it_is_counted_not_stored(logged):
    """None means nobody decided, which is not evidence of anything.

    It still happened, so it is counted: a turn nobody classified is no reason
    to under-report how many messages arrived. It just cannot be called an
    inquiry.
    """
    await inquiry_log.log_exchange(
        thread_id=THREAD, question="q", answer="a", is_inquiry=None
    )

    assert await _rows(logged) == []
    assert await _greetings(logged) == 1


async def test_an_unclassified_turn_that_ran_a_tool_is_still_stored(logged):
    """Storage does not need a classification, only evidence of content.

    The row goes in with `is_inquiry` NULL, which is honest: something happened,
    and nothing measured whether it needed the knowledge base.
    """
    await inquiry_log.log_exchange(
        thread_id=THREAD,
        question="01150000123",
        answer="Thanks, noted.",
        is_inquiry=None,
        tools_used=["check_national_id"],
    )

    (row,) = await _rows(logged)
    assert row.is_inquiry is None


async def test_a_channel_that_omits_the_classification_cannot_call_at_all(logged):
    """`is_inquiry` has no default, so forgetting it raises instead of writing.

    A default would let a new channel opt itself into the table by staying
    quiet. This is the half of the rule that fires before anything runs.
    """
    with pytest.raises(TypeError):
        await inquiry_log.log_exchange(thread_id=THREAD, question="q", answer="a")

    assert await _rows(logged) == []
    assert await _greetings(logged) == 0


@pytest.mark.parametrize(
    "truthy",
    [1, "yes", ["something"]],
    ids=["int", "string", "list"],
)
async def test_something_merely_truthy_is_not_treated_as_a_yes(logged, truthy):
    """The check is `is True`, so only a real boolean is a classification.

    A caller handing us `1` or a non-empty string has not classified anything,
    it has a bug. Reading it as a yes would store the row AND put a non-boolean
    into an indexed boolean column.
    """
    await inquiry_log.log_exchange(
        thread_id=THREAD, question="q", answer="a", is_inquiry=truthy
    )

    assert await _rows(logged) == []
    assert await _greetings(logged) == 1


async def test_a_truthy_classification_never_reaches_the_column(logged):
    """With a tool present the row is written anyway, so the value must be clean.

    This is the path where a bad `is_inquiry` could actually land in Postgres:
    storage is earned by the tool call, and the classification comes along for
    the ride. It has to arrive as NULL, not as `1`.
    """
    await inquiry_log.log_exchange(
        thread_id=THREAD,
        question="q",
        answer="a",
        is_inquiry=1,
        tools_used=["check_national_id"],
    )

    (row,) = await _rows(logged)
    assert row.is_inquiry is None


async def test_a_counted_greeting_is_not_reported_as_a_failure(logged, caplog):
    """Most turns on a chat channel are small talk.

    A log line for each one would bury the write failures this module genuinely
    has to report.
    """
    with caplog.at_level("WARNING"):
        await inquiry_log.log_exchange(
            thread_id=THREAD, question="thanks", answer="Any time.", is_inquiry=False
        )

    assert caplog.text == ""


async def test_greetings_and_questions_land_on_opposite_sides_of_one_conversation(
    logged,
):
    """A conversation is greetings and questions mixed together.

    The decision is per turn. A greeting in the middle must neither cost the
    question that follows it nor be swept into the table alongside it.
    """
    await inquiry_log.log_exchange(
        thread_id=THREAD, question="hi", answer="Hello!", is_inquiry=False
    )
    await inquiry_log.log_exchange(
        thread_id=THREAD,
        question="When do I apply?",
        answer="In September.",
        is_inquiry=True,
    )
    await inquiry_log.log_exchange(
        thread_id=THREAD, question="thanks", answer="Any time.", is_inquiry=False
    )

    (row,) = await _rows(logged)
    assert row.question == "When do I apply?"
    assert await _greetings(logged) == 2


async def test_greetings_are_tallied_per_channel(logged):
    """The analytics page splits every figure by channel, including this one."""
    await inquiry_log.log_exchange(
        thread_id=THREAD, question="hi", answer="Hello!", channel="web", is_inquiry=False
    )
    await inquiry_log.log_exchange(
        thread_id=THREAD, question="hi", answer="Hello!", channel="voice", is_inquiry=False
    )
    await inquiry_log.log_exchange(
        thread_id=THREAD, question="hey", answer="Hello!", channel="voice", is_inquiry=False
    )

    assert dict(await smalltalk_repo.channel_counts(logged)) == {"web": 1, "voice": 2}


async def test_a_greeting_with_no_channel_is_still_counted(logged):
    """`channel` is half the primary key over there and cannot be NULL.

    A caller that does not name its channel must not lose the count to an
    integrity error, so it is filed under "unknown" instead.
    """
    await inquiry_log.log_exchange(
        thread_id=THREAD, question="hi", answer="Hello!", is_inquiry=False
    )

    assert dict(await smalltalk_repo.channel_counts(logged)) == {
        smalltalk_repo.UNKNOWN_CHANNEL: 1
    }


# ---------------------------------------------------------------------------
# Half-empty turns are dropped entirely, neither stored nor counted
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        ("", "an answer"),
        ("a question", ""),
        ("   ", "an answer"),
        ("a question", "\n\t "),
        ("", ""),
    ],
    ids=["no-question", "no-answer", "blank-question", "blank-answer", "neither"],
)
async def test_a_half_empty_turn_is_neither_stored_nor_counted(logged, question, answer):
    """A dropped connection or a cancelled turn is noise in a table people read.

    `is_inquiry=True` here on purpose: the empty check has to be what drops
    these, not the classification standing in for it.

    Not counted as a greeting either. Nothing was said, so nothing happened, and
    padding the message total with dropped connections would overstate traffic.
    """
    await inquiry_log.log_exchange(
        thread_id=THREAD, question=question, answer=answer, is_inquiry=True
    )

    assert await _rows(logged) == []
    assert await _greetings(logged) == 0


async def test_none_is_tolerated_rather_than_crashing(logged):
    """Callers are channels, and a channel can hand us None for either side."""
    await inquiry_log.log_exchange(
        thread_id=THREAD, question=None, answer="a", is_inquiry=True
    )
    await inquiry_log.log_exchange(
        thread_id=THREAD, question="q", answer=None, is_inquiry=True
    )

    assert await _rows(logged) == []
    assert await _greetings(logged) == 0


async def test_surrounding_whitespace_is_stripped_before_storing(logged):
    await inquiry_log.log_exchange(
        thread_id=THREAD,
        question="  spaced out  \n",
        answer="\t answer ",
        is_inquiry=True,
    )

    (row,) = await _rows(logged)
    assert row.question == "spaced out"
    assert row.answer == "answer"


# ---------------------------------------------------------------------------
# Oversized input is cut, and the cut is visible
# ---------------------------------------------------------------------------


async def test_a_pasted_cv_is_clipped_rather_than_stored_whole(logged):
    """Text columns have no ceiling, so the cap is ours to enforce."""
    await inquiry_log.log_exchange(
        thread_id=THREAD, question="x" * 50_000, answer="fine", is_inquiry=True
    )

    (row,) = await _rows(logged)
    assert len(row.question) == 8000
    assert row.question.endswith("... [truncated]")


async def test_a_runaway_answer_is_clipped_too(logged):
    await inquiry_log.log_exchange(
        thread_id=THREAD, question="fine", answer="y" * 50_000, is_inquiry=True
    )

    (row,) = await _rows(logged)
    assert len(row.answer) == 8000
    assert row.answer.endswith("... [truncated]")


async def test_the_truncation_marker_distinguishes_a_cut_answer_from_a_terse_one(
    logged,
):
    """A reviewer has to be able to tell "ends here" from "was cut off"."""
    await inquiry_log.log_exchange(
        thread_id=THREAD, question="q", answer="Yes.", is_inquiry=True
    )

    (row,) = await _rows(logged)
    assert "truncated" not in row.answer


async def test_text_that_exactly_fits_is_not_clipped(logged):
    """Off-by-one check: 8000 is allowed, 8001 is not."""
    await inquiry_log.log_exchange(
        thread_id=THREAD, question="z" * 8000, answer="a", is_inquiry=True
    )

    (row,) = await _rows(logged)
    assert len(row.question) == 8000
    assert "truncated" not in row.question


async def test_one_character_over_the_limit_is_clipped(logged):
    await inquiry_log.log_exchange(
        thread_id=THREAD, question="z" * 8001, answer="a", is_inquiry=True
    )

    (row,) = await _rows(logged)
    assert row.question.endswith("... [truncated]")


async def test_clipping_keeps_the_beginning_which_is_the_part_worth_reading(logged):
    question = "THE REAL QUESTION IS FIRST " + "padding " * 5000
    await inquiry_log.log_exchange(
        thread_id=THREAD, question=question, answer="a", is_inquiry=True
    )

    (row,) = await _rows(logged)
    assert row.question.startswith("THE REAL QUESTION IS FIRST")


# ---------------------------------------------------------------------------
# The promise that matters: it never raises
# ---------------------------------------------------------------------------


async def test_a_database_that_will_not_open_does_not_reach_the_caller(monkeypatch):
    """A lost audit row costs a spreadsheet line. A lost answer costs a user."""

    class _Broken:
        def __call__(self):
            raise OSError("connection refused")

    monkeypatch.setattr(inquiry_log, "session_factory", _Broken())

    # No pytest.raises: returning normally IS the assertion.
    await inquiry_log.log_exchange(
        thread_id=THREAD, question="q", answer="a", is_inquiry=True
    )


async def test_a_database_that_will_not_open_does_not_break_a_greeting_either(
    monkeypatch,
):
    """The tally is on the same errand and gets the same protection.

    Worth its own test: the greeting path is the one nobody watches, and it now
    runs on every "hi" a user types.
    """

    class _Broken:
        def __call__(self):
            raise OSError("connection refused")

    monkeypatch.setattr(inquiry_log, "session_factory", _Broken())

    await inquiry_log.log_exchange(
        thread_id=THREAD, question="hi", answer="Hello!", is_inquiry=False
    )


async def test_a_repository_that_raises_does_not_reach_the_caller(logged, monkeypatch):
    async def _explode(*args, **kwargs):
        raise RuntimeError("column dropped")

    monkeypatch.setattr(inquiry_log.inquiry_repo, "log_inquiry", _explode)

    await inquiry_log.log_exchange(
        thread_id=THREAD, question="q", answer="a", is_inquiry=True
    )


async def test_a_broken_tally_does_not_reach_the_caller(logged, monkeypatch):
    async def _explode(*args, **kwargs):
        raise RuntimeError("table dropped")

    monkeypatch.setattr(inquiry_log.smalltalk_repo, "bump", _explode)

    await inquiry_log.log_exchange(
        thread_id=THREAD, question="hi", answer="Hello!", is_inquiry=False
    )


async def test_a_failure_is_logged_rather_than_swallowed_in_silence(
    logged, monkeypatch, caplog
):
    """Swallowed is not the same as hidden. Someone has to be able to find it."""

    async def _explode(*args, **kwargs):
        raise RuntimeError("column dropped")

    monkeypatch.setattr(inquiry_log.inquiry_repo, "log_inquiry", _explode)

    with caplog.at_level("ERROR"):
        await inquiry_log.log_exchange(
            thread_id=THREAD, question="q", answer="a", is_inquiry=True
        )

    assert THREAD in caplog.text


async def test_a_thread_id_that_is_too_long_for_the_column_does_not_raise(logged):
    """thread_id is String(128). A longer one is a database error, not a crash.

    DEFECT: the id is not clipped the way question and answer are, so an
    over-long thread_id loses the audit row entirely instead of storing a
    truncated one. It fails safe -- the user still gets their answer -- but the
    exchange is gone. Asserting current behaviour so the gap stays visible.
    """
    await inquiry_log.log_exchange(
        thread_id="t" * 200, question="q", answer="a", is_inquiry=True
    )

    assert await _rows(logged, "t" * 200) == []
