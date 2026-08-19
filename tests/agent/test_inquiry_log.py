"""The audit-log side errand, and the filter in front of it.

`log_exchange` sits on the way back to the user on every channel. It has two
jobs and they pull in opposite directions.

The first is that it must never make things worse: a database that is down, a
repository that raises, a row that will not fit -- none of it may turn a good
answer into an error. So most of these tests break the write on purpose and
assert the caller never notices.

The second is that the table it writes is read by people, so it holds questions
and nothing else. A turn is stored only when the channel that ran it says it was
a real inquiry. Every test below that is not about the filter passes
`is_inquiry=True` explicitly, or it would prove nothing: a dropped row and a
clipped row look identical from the outside if the write never happened at all.
"""

from __future__ import annotations

import pytest

from app.agent import inquiry_log
from app.repositories import inquiries as inquiry_repo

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
# The filter: only real inquiries are stored
# ---------------------------------------------------------------------------


async def test_a_greeting_is_not_written_at_all(logged):
    """A greeting is a complete turn with a real answer. It is still not a question.

    The channel already decided this, because the same judgement decided
    whether to retrieve. This is the one place that decision is enforced.
    """
    await inquiry_log.log_exchange(
        thread_id=THREAD,
        question="hi",
        answer="Hello! How can I help?",
        channel="web",
        is_inquiry=False,
    )

    assert await _rows(logged) == []


async def test_an_unclassified_turn_is_not_written_either(logged):
    """None means nobody decided, which is not evidence of a question.

    Writing it would put back exactly the noise the filter exists to keep out,
    and would do it silently every time a new channel forgot to classify.
    """
    await inquiry_log.log_exchange(
        thread_id=THREAD, question="q", answer="a", is_inquiry=None
    )

    assert await _rows(logged) == []


async def test_a_channel_that_omits_the_classification_cannot_call_at_all(logged):
    """`is_inquiry` has no default, so forgetting it raises instead of writing.

    A default would let a new channel opt itself into the table by staying
    quiet. This is the half of the filter that fires before anything runs.
    """
    with pytest.raises(TypeError):
        await inquiry_log.log_exchange(thread_id=THREAD, question="q", answer="a")

    assert await _rows(logged) == []


@pytest.mark.parametrize(
    "truthy",
    [1, "yes", ["something"]],
    ids=["int", "string", "list"],
)
async def test_something_merely_truthy_is_not_treated_as_a_yes(logged, truthy):
    """The check is `is not True`, so only a real boolean opens the gate.

    A caller handing us `1` or a non-empty string has not classified anything,
    it has a bug. Storing the row would hide the bug and put a non-boolean into
    an indexed boolean column.
    """
    await inquiry_log.log_exchange(
        thread_id=THREAD, question="q", answer="a", is_inquiry=truthy
    )

    assert await _rows(logged) == []


async def test_a_dropped_greeting_is_not_reported_as_a_failure(logged, caplog):
    """Most turns on a chat channel are small talk.

    A log line for each dropped one would bury the write failures this module
    genuinely has to report.
    """
    with caplog.at_level("WARNING"):
        await inquiry_log.log_exchange(
            thread_id=THREAD, question="thanks", answer="Any time.", is_inquiry=False
        )

    assert caplog.text == ""


async def test_dropping_one_turn_does_not_affect_the_next(logged):
    """A conversation is greetings and questions mixed together.

    The filter is per turn. A greeting in the middle must not cost the question
    that follows it.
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


# ---------------------------------------------------------------------------
# Half-empty turns are dropped, not written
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
async def test_a_half_empty_turn_is_not_written_at_all(logged, question, answer):
    """A dropped connection or a cancelled turn is noise in a table people read.

    `is_inquiry=True` here on purpose: the empty check has to be what drops
    these, not the inquiry filter standing in for it.
    """
    await inquiry_log.log_exchange(
        thread_id=THREAD, question=question, answer=answer, is_inquiry=True
    )

    assert await _rows(logged) == []


async def test_none_is_tolerated_rather_than_crashing(logged):
    """Callers are channels, and a channel can hand us None for either side."""
    await inquiry_log.log_exchange(
        thread_id=THREAD, question=None, answer="a", is_inquiry=True
    )
    await inquiry_log.log_exchange(
        thread_id=THREAD, question="q", answer=None, is_inquiry=True
    )

    assert await _rows(logged) == []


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


async def test_a_repository_that_raises_does_not_reach_the_caller(logged, monkeypatch):
    async def _explode(*args, **kwargs):
        raise RuntimeError("column dropped")

    monkeypatch.setattr(inquiry_log.inquiry_repo, "log_inquiry", _explode)

    await inquiry_log.log_exchange(
        thread_id=THREAD, question="q", answer="a", is_inquiry=True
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
