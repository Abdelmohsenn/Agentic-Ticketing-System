"""What a voice turn tells the inquiry log about itself.

There is no RAG gate on this channel and there does not need to be one. The
model reaches the knowledge base through a tool, so "did this turn need
retrieval" is something the session watched happen rather than something a
second model has to guess at afterwards. That makes the classification cheaper
and more truthful than the web path's, and it makes it testable without an LLM.

The rule under test: a turn is an inquiry when it called the RAG tool, and only
then. Filing a ticket or reading one back is the ticket flow -- a real
interaction, stored with its transcript, but not a question the knowledge base
answered, so it must not inflate the inquiry count on the analytics page.

Storage is a separate decision and is not made here. `log_exchange` keeps any
turn that ran a tool other than `end_call` and counts the rest as small talk;
that split is asserted in `test_inquiry_log.py`. What this file pins down is
what the session *says* about its own turn.

These go through `_handle_tool_call` and `_log_turn` rather than asserting on
the private counters, because the counters are an implementation detail and the
kwargs handed to `log_exchange` are the contract.
"""

from __future__ import annotations

import pytest

from app.channels.voice import session as session_mod
from app.auth.caller import Caller
from app.channels.voice import tools as tools_mod
from app.channels.voice.tools import ToolOutcome

pytestmark = pytest.mark.asyncio

RAG = session_mod.RAG_TOOL_NAME
CREATE = session_mod.CREATE_TICKET_TOOL_NAME
# From the tool module, not the session. The session no longer names `end_call`
# at all: the list of tools that do not earn a stored row moved into
# `app.agent.inquiry_log`, so that one channel cannot keep its own copy.
END_CALL = tools_mod.END_CALL_TOOL_NAME


class _FakeWebSocket:
    """Swallows the debug events the session pushes to the page."""

    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send_text(self, raw: str) -> None:
        self.sent.append(raw)

    async def send_bytes(self, raw: bytes) -> None:
        pass


class _FakeLiveSession:
    def __init__(self) -> None:
        self.responses = []

    async def send_tool_response(self, function_responses) -> None:
        self.responses.append(function_responses)


class _Call:
    """One entry of `tool_call.function_calls`."""

    def __init__(self, name: str, args: dict | None = None) -> None:
        self.name = name
        self.args = args or {}
        self.id = f"call-{name}"


class _ToolCall:
    def __init__(self, *calls: _Call) -> None:
        self.function_calls = list(calls)


@pytest.fixture
def voice(monkeypatch):
    """A session whose tool layer and inquiry log are both under our control.

    `run_tool` is replaced by a lookup of canned `ToolOutcome`s, so a test says
    what the tools reported and asserts what the session made of it. The real
    tools are exercised elsewhere; what matters here is the reading.
    """
    written: list[dict] = []

    async def _capture(**kwargs):
        written.append(kwargs)

    outcomes: dict[str, ToolOutcome | Exception] = {}

    async def _fake_run_tool(name, args, **kwargs):
        outcome = outcomes.get(name, ToolOutcome(result={"result": "ok"}))
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(session_mod, "log_exchange", _capture)
    monkeypatch.setattr(session_mod, "run_tool", _fake_run_tool)

    class _Settings:
        gemini_api_key = "test-key"
        # Read when a create_ticket call puts the mic on hold. Present here
        # rather than left to a default in `Settings`, because .env is the only
        # source of truth for these and a fake that quietly invents one would
        # keep passing after the real setting was removed.
        voice_ticket_lock_timeout_seconds = 25

    session = session_mod.VoiceSession(
        _FakeWebSocket(), _Settings(), Caller(phone="01150000123")
    )
    session.written = written
    session.outcomes = outcomes
    return session


def _say(session, question: str, answer: str) -> None:
    """Feed one turn's transcript in, the way the fragments arrive."""
    session._question_parts.append(question)
    session._answer_parts.append(answer)


async def _call_tools(session, *calls: _Call) -> None:
    await session._handle_tool_call(_FakeLiveSession(), _ToolCall(*calls))


def assert_not_an_inquiry(row: dict) -> None:
    """The turn was handed over, and handed over as "did not need the KB".

    The session always calls `log_exchange` and says what the turn was;
    `log_exchange` is what decides between a row and a tally. That split is
    deliberate -- the rule lives in exactly one place, so no channel can quietly
    start writing greetings -- so the contract here is the classification, not
    the absence of a call. Asserting nothing was handed over would pass just as
    well if the session stopped logging altogether.
    """
    assert row["is_inquiry"] is False
    assert row["channel"] == "voice"


# ---------------------------------------------------------------------------
# Small talk never reaches the table
# ---------------------------------------------------------------------------


async def test_a_turn_that_used_no_tool_is_not_logged(voice):
    """The model answers a greeting out of its system instruction alone.

    Nothing was retrieved and nothing was filed, so there is no question here
    for anyone to read back.
    """
    _say(voice, "hello", "Hello! How can I help you today?")
    await voice._log_turn()

    (row,) = voice.written
    assert_not_an_inquiry(row)
    assert row["tools_used"] is None
    assert row["chunks_found"] is None


async def test_saying_goodbye_is_not_an_inquiry_even_though_it_calls_a_tool(voice):
    """`end_call` is how goodbye reaches us.

    That is exactly the small talk the filter exists to keep out, so it is the
    one tool that does not make a turn worth storing.
    """
    await _call_tools(voice, _Call(END_CALL))
    _say(voice, "ok thanks, bye", "Goodbye!")
    await voice._log_turn()

    (row,) = voice.written
    assert_not_an_inquiry(row)
    # The call is still recorded as having happened, which is what tells a
    # deliberate goodbye apart from a turn that touched nothing at all.
    assert row["tools_used"] == [END_CALL]


# ---------------------------------------------------------------------------
# A question reaches it, with what retrieval actually did
# ---------------------------------------------------------------------------


async def test_a_turn_that_searched_the_knowledge_base_is_logged_as_an_inquiry(voice):
    voice.outcomes[RAG] = ToolOutcome(
        result={"result": "..."}, telemetry={"hits": 4, "chars": 900}
    )

    await _call_tools(voice, _Call(RAG, {"query": "when do applications open"}))
    _say(voice, "when do applications open", "Applications open in September.")
    await voice._log_turn()

    (row,) = voice.written
    assert row["is_inquiry"] is True
    assert row["chunks_found"] == 4
    assert row["channel"] == "voice"
    assert row["tools_used"] == [RAG]
    assert row["question"] == "when do applications open"
    assert row["escalated"] is False


async def test_a_search_that_found_nothing_is_still_an_inquiry(voice):
    """0 hits is a real fact about a real question.

    These rows are the point of the table: someone asked, and the knowledge
    base had nothing for them.
    """
    voice.outcomes[RAG] = ToolOutcome(result={"result": ""}, telemetry={"hits": 0})

    await _call_tools(voice, _Call(RAG, {"query": "do you teach cobol"}))
    _say(voice, "do you teach cobol", "I could not find anything on that.")
    await voice._log_turn()

    (row,) = voice.written
    assert row["is_inquiry"] is True
    assert row["chunks_found"] == 0


async def test_two_searches_in_one_turn_report_the_total(voice):
    """The model can ask the knowledge base twice before it answers once.

    The row says how much it got altogether, not how much the last call got.
    """
    voice.outcomes[RAG] = ToolOutcome(result={"result": "..."}, telemetry={"hits": 3})

    await _call_tools(voice, _Call(RAG, {"query": "a"}), _Call(RAG, {"query": "b"}))
    _say(voice, "two part question", "Here is both halves.")
    await voice._log_turn()

    (row,) = voice.written
    assert row["chunks_found"] == 6
    assert row["tools_used"] == [RAG, RAG]


async def test_a_turn_that_never_searched_reports_no_chunk_count_at_all(voice):
    """None, not 0. We did not search, which is not the same as finding nothing."""
    await _call_tools(voice, _Call(CREATE))
    _say(voice, "open a ticket please", "Opening it now.")
    await voice._log_turn()

    (row,) = voice.written
    assert row["chunks_found"] is None


# ---------------------------------------------------------------------------
# Tickets
# ---------------------------------------------------------------------------


async def test_a_ticket_that_really_opened_marks_the_turn_escalated(voice):
    """Escalated, and NOT an inquiry.

    Filing a ticket is the ticket flow, not a knowledge base question. The row
    is still stored -- `log_exchange` keeps any turn that ran a tool -- but it
    belongs on the other side of the inquiry count. Counting it as an inquiry is
    what the old "any tool means a question" rule got wrong.
    """
    voice.outcomes[CREATE] = ToolOutcome(
        result={"result": "Filed."}, telemetry={"refused": False, "total_ms": 900.0}
    )

    await _call_tools(voice, _Call(CREATE, {"subject": "cannot log in"}))
    _say(voice, "I cannot log in", "I have opened a ticket for you.")
    await voice._log_turn()

    (row,) = voice.written
    assert row["is_inquiry"] is False
    assert row["escalated"] is True
    # Still worth storing, which is what stops this being read as small talk.
    assert row["tools_used"] == [CREATE]


async def test_a_ticket_refused_at_the_identity_gate_is_logged_but_not_escalated(voice):
    """A refusal is a real interaction and no ticket exists.

    `tools_used` is what tells the two apart afterwards: escalated=False alone
    cannot distinguish a refused attempt from a turn that never tried.
    """
    voice.outcomes[CREATE] = ToolOutcome(
        result={"result": "TICKET NOT CREATED"}, telemetry={"refused": True}
    )

    await _call_tools(voice, _Call(CREATE, {"subject": "cannot log in"}))
    _say(voice, "open a ticket", "I cannot open one from this number.")
    await voice._log_turn()

    (row,) = voice.written
    assert row["is_inquiry"] is False
    assert row["escalated"] is False
    assert row["tools_used"] == [CREATE]


async def test_a_ticket_tool_that_crashed_did_not_open_anything(voice):
    """A crash reports no `refused` key at all, which must not read as success."""
    voice.outcomes[CREATE] = ToolOutcome(
        result={"error": "..."}, telemetry={"error": "RuntimeError: zoho down"}
    )

    await _call_tools(voice, _Call(CREATE))
    _say(voice, "open a ticket", "That did not go through.")
    await voice._log_turn()

    (row,) = voice.written
    assert row["escalated"] is False


async def test_a_tool_that_raised_outside_the_tool_layer_still_counts_as_an_attempt(
    voice,
):
    """The turn tried. Losing that would hide the failure from whoever reviews."""
    voice.outcomes[CREATE] = RuntimeError("something broke outside run_tool")

    await _call_tools(voice, _Call(CREATE))
    _say(voice, "open a ticket", "Something went wrong.")
    await voice._log_turn()

    (row,) = voice.written
    assert row["tools_used"] == [CREATE]
    assert row["escalated"] is False


# ---------------------------------------------------------------------------
# One turn's tools must not classify the next
# ---------------------------------------------------------------------------


async def test_the_tool_record_does_not_leak_into_the_following_turn(voice):
    """A question then a goodbye. Only the question is a row.

    Without a reset the second turn would inherit the first one's search and be
    written as an inquiry with someone else's chunk count.
    """
    voice.outcomes[RAG] = ToolOutcome(result={"result": "..."}, telemetry={"hits": 5})

    await _call_tools(voice, _Call(RAG, {"query": "fees"}))
    _say(voice, "how much are the fees", "They are free.")
    await voice._log_turn()

    _say(voice, "great, thanks", "You are welcome.")
    await voice._log_turn()

    question_turn, thanks_turn = voice.written
    assert question_turn["is_inquiry"] is True
    assert question_turn["chunks_found"] == 5

    # The leak this guards against: the second turn inheriting the first one's
    # search would make it an inquiry carrying someone else's chunk count.
    assert_not_an_inquiry(thanks_turn)
    assert thanks_turn["chunks_found"] is None
    assert thanks_turn["tools_used"] is None


async def test_a_barge_in_drops_the_cancelled_turns_tools_too(voice):
    """The caller interrupted, so that exchange never happened.

    Its transcript is already dropped. Its tool calls have to go with it, or
    the next turn is classified by a search the caller cancelled.
    """
    voice.outcomes[RAG] = ToolOutcome(result={"result": "..."}, telemetry={"hits": 7})

    await _call_tools(voice, _Call(RAG, {"query": "tracks"}))
    _say(voice, "tell me about the tra", "The tracks we offer are")

    # What `_handle_server_message` does on `content.interrupted`.
    voice._question_parts.clear()
    voice._answer_parts.clear()
    voice._reset_turn_tools()

    _say(voice, "sorry, what time is it", "I cannot help with that.")
    await voice._log_turn()

    (row,) = voice.written
    assert_not_an_inquiry(row)
    assert row["chunks_found"] is None, "the cancelled turn's search classified this one"
    assert row["tools_used"] is None


async def test_an_interrupted_turn_does_not_double_count_a_real_ticket(voice):
    """Escalation is per turn as well, not sticky for the rest of the call."""
    voice.outcomes[CREATE] = ToolOutcome(
        result={"result": "Filed."}, telemetry={"refused": False}
    )
    voice.outcomes[RAG] = ToolOutcome(result={"result": "..."}, telemetry={"hits": 2})

    await _call_tools(voice, _Call(CREATE))
    _say(voice, "open a ticket", "Done.")
    await voice._log_turn()

    await _call_tools(voice, _Call(RAG, {"query": "anything else"}))
    _say(voice, "one more question", "Here you go.")
    await voice._log_turn()

    first, second = voice.written
    assert first["escalated"] is True
    assert second["escalated"] is False


# ---------------------------------------------------------------------------
# The transcript rules the log already had
# ---------------------------------------------------------------------------


async def test_a_turn_with_a_tool_but_no_transcript_is_not_logged(voice):
    """A dropped connection mid-turn. There is nothing to read back.

    The session still classifies it as an inquiry, because a search really did
    run. What keeps it out of the table is the empty-transcript rule inside
    `log_exchange`, which is asserted in `test_inquiry_log.py`. Both halves are
    needed: this one proves the turn arrives empty rather than arriving with a
    half-transcript stitched together from the next turn.
    """
    voice.outcomes[RAG] = ToolOutcome(result={"result": "..."}, telemetry={"hits": 3})

    await _call_tools(voice, _Call(RAG, {"query": "fees"}))
    await voice._log_turn()

    (row,) = voice.written
    assert row["question"] == ""
    assert row["answer"] == ""


async def test_every_turn_is_logged_to_the_same_thread_id(voice):
    """One call is one conversation, however many questions it carries."""
    voice.outcomes[RAG] = ToolOutcome(result={"result": "..."}, telemetry={"hits": 1})

    for question in ("first question", "second question"):
        await _call_tools(voice, _Call(RAG, {"query": question}))
        _say(voice, question, "An answer.")
        await voice._log_turn()

    first, second = voice.written
    assert first["thread_id"] == second["thread_id"]
    assert first["thread_id"].startswith("voice-")
