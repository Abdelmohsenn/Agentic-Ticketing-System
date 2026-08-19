"""Session summary tests.

Three things are worth proving here, and they are the three that would fail
silently in production:

* who a conversation gets attributed to, which is now a regex over what the
  user typed rather than an OTP grant;
* that a summary is never written twice for the same exchanges, which rests
  entirely on `user_summaries.updated_at` and has no flag to fall back on;
* that an idle thread is found at all.

The model is stubbed everywhere. Nothing here tests summary quality — that is
the prompt's job, and it is judged by reading real ones.
"""

from __future__ import annotations

from datetime import timedelta

import pytest

from app.core.config import get_settings
from app.models import InquiryTable, UserTable
from app.repositories import user_summaries as summary_repo
from app.summarizer import session_summary as worker
from tests.helpers import MISSING_NATIONAL_ID, NATIONAL_ID, OTHER_NATIONAL_ID, utc_now

THREAD = "web-session-1"


class FakeLLM:
    """Records what it was asked and returns a fixed summary."""

    def __init__(self, reply: str = "Chose the Cyber Security track.") -> None:
        self.reply = reply
        self.prompts: list[str] = []

    async def ainvoke(self, messages):
        self.prompts.append(messages[0][1])

        class Response:
            content = self.reply

        return Response()


@pytest.fixture
def fake_llm(monkeypatch: pytest.MonkeyPatch) -> FakeLLM:
    llm = FakeLLM()
    monkeypatch.setattr(worker, "get_llm", lambda *a, **kw: llm)
    return llm


async def add_exchange(session, *, thread_id=THREAD, question="hello", answer="hi", ago=None):
    """One row in the audit log, optionally backdated."""
    row = InquiryTable(thread_id=thread_id, question=question, answer=answer)
    if ago is not None:
        row.asked_at = utc_now() - ago
    session.add(row)
    await session.flush()
    return row


async def seed_summary(session, *, summary: str, national_id: str = NATIONAL_ID, ago=None):
    """An existing profile whose watermark is explicitly in the past.

    `save_summary` stamps `updated_at` with `now()`, which in Postgres is the
    time the TRANSACTION started -- and this whole test runs in one. Left alone
    the seeded summary and the exchanges added after it would share a
    timestamp, `asked_at > updated_at` would be false for every row, and a
    thread with plenty to say would look already summarised.

    Production never sees this: `log_exchange` and `save_summary` commit in
    separate transactions and get separate clocks. It is the same trap that
    `otp_codes` uses `clock_timestamp()` to dodge, in app/models.py.
    """
    row = await summary_repo.save_summary(session, national_id=national_id, summary=summary)
    row.updated_at = utc_now() - (ago or timedelta(hours=1))
    await session.flush()
    return row


# ---------------------------------------------------------------------------
# find_national_ids — pure, no database
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text, expected",
    [
        ("my id is 29801011234567", ["29801011234567"]),
        ("298 0101 1234 567", ["29801011234567"]),
        ("29801011-234567", ["29801011234567"]),
        # Arabic-Indic digits arrive verbatim from WhatsApp.
        ("٢٩٨٠١٠١١٢٣٤٥٦٧", ["29801011234567"]),
        ("first 29801011234567 then 29905052345678", ["29801011234567", "29905052345678"]),
        ("", []),
        ("no digits here", []),
        # 13 is not 14.
        ("2980101123456", []),
        # A longer number must not yield a 14-digit match inside itself, or a
        # card or order number would be attributed to whoever it collided with.
        ("123456789012345678", []),
        # An Egyptian mobile is 11 digits and must not look like an id.
        ("call me on 01012345678", []),
    ],
)
def test_national_ids_are_found_however_they_are_typed(text, expected):
    assert worker.find_national_ids(text) == expected


# ---------------------------------------------------------------------------
# resolve_user
# ---------------------------------------------------------------------------


async def test_a_thread_naming_a_known_id_belongs_to_that_user(session, user: UserTable):
    rows = [InquiryTable(thread_id=THREAD, question=f"my id is {NATIONAL_ID}", answer="ok")]
    assert await worker.resolve_user(session, rows) == NATIONAL_ID


async def test_an_id_we_do_not_hold_belongs_to_nobody(session, user: UserTable):
    rows = [InquiryTable(thread_id=THREAD, question=f"id {MISSING_NATIONAL_ID}", answer="ok")]
    assert await worker.resolve_user(session, rows) is None


async def test_a_thread_with_no_id_belongs_to_nobody(session, user: UserTable):
    rows = [InquiryTable(thread_id=THREAD, question="when does it start?", answer="July")]
    assert await worker.resolve_user(session, rows) is None


async def test_only_what_the_user_typed_counts(session, user: UserTable):
    """An id the assistant put in its own reply must not decide attribution.

    Otherwise a number we generated ourselves could hand a stranger's
    conversation to a real user.
    """
    rows = [InquiryTable(thread_id=THREAD, question="who am I?", answer=f"You are {NATIONAL_ID}")]
    assert await worker.resolve_user(session, rows) is None


async def test_the_most_recent_id_wins(session, user: UserTable, other_user: UserTable):
    """`list_for_thread` hands rows back newest first, and a correction should
    beat the typo it corrected."""
    rows = [
        InquiryTable(thread_id=THREAD, question=f"sorry, {OTHER_NATIONAL_ID}", answer="ok"),
        InquiryTable(thread_id=THREAD, question=f"my id is {NATIONAL_ID}", answer="ok"),
    ]
    assert await worker.resolve_user(session, rows) == OTHER_NATIONAL_ID


async def test_an_unknown_id_falls_through_to_a_known_one(session, user: UserTable):
    rows = [
        InquiryTable(thread_id=THREAD, question=f"try {MISSING_NATIONAL_ID}", answer="no record"),
        InquiryTable(thread_id=THREAD, question=f"my id is {NATIONAL_ID}", answer="ok"),
    ]
    assert await worker.resolve_user(session, rows) == NATIONAL_ID


# ---------------------------------------------------------------------------
# find_idle_threads
# ---------------------------------------------------------------------------


async def test_a_silent_thread_is_a_candidate(session):
    await add_exchange(session, ago=timedelta(minutes=30))

    found = await worker.find_idle_threads(
        session,
        idle_before=utc_now() - timedelta(minutes=5),
        since=utc_now() - timedelta(hours=24),
    )
    assert THREAD in found


async def test_a_thread_still_being_typed_in_is_left_alone(session):
    await add_exchange(session, ago=timedelta(minutes=1))

    found = await worker.find_idle_threads(
        session,
        idle_before=utc_now() - timedelta(minutes=5),
        since=utc_now() - timedelta(hours=24),
    )
    assert THREAD not in found


async def test_a_thread_older_than_the_lookback_is_never_revisited(session):
    """What stops every sweep re-reading the whole inquiries table."""
    await add_exchange(session, ago=timedelta(days=3))

    found = await worker.find_idle_threads(
        session,
        idle_before=utc_now() - timedelta(minutes=5),
        since=utc_now() - timedelta(hours=24),
    )
    assert THREAD not in found


async def test_the_newest_message_decides_not_the_oldest(session):
    """A long conversation is idle only once its LAST message has gone quiet."""
    await add_exchange(session, ago=timedelta(hours=2), question="first")
    await add_exchange(session, ago=timedelta(seconds=30), question="still here")

    found = await worker.find_idle_threads(
        session,
        idle_before=utc_now() - timedelta(minutes=5),
        since=utc_now() - timedelta(hours=24),
    )
    assert THREAD not in found


# ---------------------------------------------------------------------------
# summarize_thread
# ---------------------------------------------------------------------------


async def test_an_anonymous_thread_is_skipped_without_calling_the_model(session, fake_llm):
    await add_exchange(session, question="when does it start?")
    await add_exchange(session, question="and the fees?")

    assert await worker.summarize_thread(session, thread_id=THREAD) is False
    assert fake_llm.prompts == []


async def test_an_empty_thread_is_skipped(session, fake_llm):
    assert await worker.summarize_thread(session, thread_id="never-existed") is False
    assert fake_llm.prompts == []


async def test_a_known_user_gets_a_summary(session, user: UserTable, fake_llm):
    await add_exchange(session, question=f"my id is {NATIONAL_ID}")
    await add_exchange(session, question="I want Cyber Security")

    assert await worker.summarize_thread(session, thread_id=THREAD) is True

    row = await summary_repo.get_summary(session, NATIONAL_ID)
    assert row is not None
    assert row.summary == "Chose the Cyber Security track."


async def test_too_few_new_exchanges_are_not_worth_a_model_call(session, user: UserTable, fake_llm):
    """One new exchange is what a polite goodbye leaves behind after
    end_chat_session has already written the summary."""
    await add_exchange(session, question=f"my id is {NATIONAL_ID}")

    assert await worker.summarize_thread(session, thread_id=THREAD) is False
    assert fake_llm.prompts == []


async def test_nothing_to_record_leaves_a_previous_summary_alone(
    session, user: UserTable, monkeypatch
):
    """The model's refusal must not be written through as if it were a summary."""
    await seed_summary(session, summary="Chose Java.")

    await add_exchange(session, question=f"my id is {NATIONAL_ID}")
    await add_exchange(session, question="thanks")

    monkeypatch.setattr(worker, "get_llm", lambda *a, **kw: FakeLLM("NOTHING TO RECORD"))

    assert await worker.summarize_thread(session, thread_id=THREAD) is False

    row = await summary_repo.get_summary(session, NATIONAL_ID)
    assert row.summary == "Chose Java."


# ---------------------------------------------------------------------------
# Idempotency. No flag backs this up — only updated_at.
# ---------------------------------------------------------------------------


async def test_the_same_exchanges_are_never_summarised_twice(session, user: UserTable, fake_llm):
    await add_exchange(session, question=f"my id is {NATIONAL_ID}")
    await add_exchange(session, question="I want Cyber Security")

    assert await worker.summarize_thread(session, thread_id=THREAD) is True
    first = (await summary_repo.get_summary(session, NATIONAL_ID)).updated_at

    # A second sweep, with nothing new said in between.
    assert await worker.summarize_thread(session, thread_id=THREAD) is False

    row = await summary_repo.get_summary(session, NATIONAL_ID)
    assert row.updated_at == first
    assert len(fake_llm.prompts) == 1


async def test_new_exchanges_reopen_a_summarised_thread(session, user: UserTable, fake_llm):
    await add_exchange(session, question=f"my id is {NATIONAL_ID}")
    await add_exchange(session, question="I want Cyber Security")
    assert await worker.summarize_thread(session, thread_id=THREAD) is True

    # Time passes before they come back. Said explicitly because everything in
    # this test shares one transaction, and therefore one now(): without it the
    # exchanges below would tie with the watermark just written rather than
    # falling after it. See seed_summary.
    row = await summary_repo.get_summary(session, NATIONAL_ID)
    row.updated_at = utc_now() - timedelta(hours=1)
    await session.flush()

    await add_exchange(session, question="actually make it Java")
    await add_exchange(session, question="yes I am sure")

    assert await worker.summarize_thread(session, thread_id=THREAD) is True
    assert len(fake_llm.prompts) == 2


async def test_the_existing_summary_reaches_the_prompt(session, user: UserTable, fake_llm):
    await seed_summary(session, summary="Chose Java.")

    await add_exchange(session, question=f"my id is {NATIONAL_ID}")
    await add_exchange(session, question="actually make it Cyber Security")

    assert await worker.summarize_thread(session, thread_id=THREAD) is True

    prompt = fake_llm.prompts[0]
    assert "Chose Java." in prompt
    assert "actually make it Cyber Security" in prompt


async def test_the_whole_window_reaches_the_prompt_not_only_the_new_rows(
    session, user: UserTable, fake_llm
):
    """A user on two channels can leave rows older than a watermark set by the
    other one. Those exchanges are still part of this conversation."""
    await seed_summary(session, summary="Chose Java.")

    await add_exchange(session, question=f"my id is {NATIONAL_ID}", ago=timedelta(hours=1))
    await add_exchange(session, question="asked about the Assiut branch")
    await add_exchange(session, question="and the September intake")

    assert await worker.summarize_thread(session, thread_id=THREAD) is True
    assert "Assiut" in fake_llm.prompts[0]


async def test_the_transcript_reads_oldest_first(session, user: UserTable, fake_llm):
    await add_exchange(session, question=f"my id is {NATIONAL_ID}", ago=timedelta(minutes=10))
    await add_exchange(session, question="second thing", ago=timedelta(minutes=5))
    await add_exchange(session, question="third thing")

    assert await worker.summarize_thread(session, thread_id=THREAD) is True

    prompt = fake_llm.prompts[0]
    assert prompt.index("second thing") < prompt.index("third thing")


# ---------------------------------------------------------------------------
# Size ceiling. The prompt is asked to compress; this is the backstop for when
# it does not.
# ---------------------------------------------------------------------------


async def test_the_ceiling_reaches_the_prompt(session, user: UserTable, fake_llm):
    await add_exchange(session, question=f"my id is {NATIONAL_ID}")
    await add_exchange(session, question="I want Cyber Security")

    await worker.summarize_thread(session, thread_id=THREAD)

    limit = get_settings().session_summary_max_chars
    assert str(limit) in fake_llm.prompts[0]


async def test_an_oversized_summary_is_trimmed_before_it_is_stored(
    session, user: UserTable, monkeypatch
):
    """Nothing downstream would notice a model quietly ignoring the limit, and
    the row would grow a little on every conversation."""
    limit = get_settings().session_summary_max_chars
    runaway = "\n".join(f"line {i} about a decision they made" for i in range(200))
    monkeypatch.setattr(worker, "get_llm", lambda *a, **kw: FakeLLM(runaway))

    await add_exchange(session, question=f"my id is {NATIONAL_ID}")
    await add_exchange(session, question="I want Cyber Security")

    assert await worker.summarize_thread(session, thread_id=THREAD) is True

    row = await summary_repo.get_summary(session, NATIONAL_ID)
    assert len(row.summary) <= limit
    # Trimmed on a line boundary, so the last fact is whole rather than cut
    # off mid-word.
    assert not row.summary.endswith("line")
    assert row.summary.split("\n")[-1].endswith("decision they made")


async def test_a_summary_within_the_ceiling_is_stored_untouched(
    session, user: UserTable, fake_llm
):
    await add_exchange(session, question=f"my id is {NATIONAL_ID}")
    await add_exchange(session, question="I want Cyber Security")

    await worker.summarize_thread(session, thread_id=THREAD)

    row = await summary_repo.get_summary(session, NATIONAL_ID)
    assert row.summary == "Chose the Cyber Security track."


async def test_two_users_keep_separate_summaries(
    session, user: UserTable, other_user: UserTable, fake_llm
):
    await add_exchange(session, thread_id="thread-a", question=f"id {NATIONAL_ID}")
    await add_exchange(session, thread_id="thread-a", question="Cyber Security please")
    await add_exchange(session, thread_id="thread-b", question=f"id {OTHER_NATIONAL_ID}")
    await add_exchange(session, thread_id="thread-b", question="Java please")

    assert await worker.summarize_thread(session, thread_id="thread-a") is True
    assert await worker.summarize_thread(session, thread_id="thread-b") is True

    assert await summary_repo.get_summary(session, NATIONAL_ID) is not None
    assert await summary_repo.get_summary(session, OTHER_NATIONAL_ID) is not None
