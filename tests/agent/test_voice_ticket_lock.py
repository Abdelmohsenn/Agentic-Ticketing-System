"""What stops one confirmed problem becoming three tickets.

The failure these are written against is specific and was reproducible by hand.
Filing a ticket is a synchronous tool call: she announces it, stops talking, and
waits. Anything the caller says into that gap is a barge-in as far as Gemini's
VAD is concerned, so the turn is cancelled, and the function call that was about
to be sent never is. Two things then happen, both bad. Either no ticket exists
and the caller has been told one does, which they cannot check and will not find
out until they miss the deadline they rang about. Or the model starts the whole
sequence again and ITI's queue gets the same problem two or three times.

Two mechanisms, tested separately because they fail separately:

  the mic hold      Gemini does not hear the room while a ticket is being
                    filed, so there is nothing to interrupt.
  the duplicate     if it asks twice anyway, the second one never reaches Zoho.
  guard

The guard is the one that has to hold. The mic hold is a browser socket away
from the caller and there are ways round it; a flag in this process is not.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from app.auth.caller import Caller
from app.channels.voice import session as session_mod
from app.channels.voice import tools as voice_tools

# `asyncio_mode = "auto"` in pyproject runs the async tests; a module-level
# asyncio mark would only warn on the synchronous ones.

THREAD = "voice-abc123"
LOCK_TIMEOUT = 25
DUPLICATE_WINDOW = 15


class _Settings:
    gemini_api_key = "test-key"
    voice_ticket_lock_timeout_seconds = LOCK_TIMEOUT
    # 0 disables the idle hangup, which doubles as the regression check that
    # the watchdog still runs its hold-expiry duty with the idle check off --
    # it used to return before the loop when this was <= 0.
    voice_idle_timeout_seconds = 0


class _FakeWebSocket:
    """Feeds the up-pump a scripted set of messages, then hangs up."""

    def __init__(self, messages=None) -> None:
        self.sent: list[str] = []
        self._messages = list(messages or [])

    async def receive(self) -> dict:
        if self._messages:
            return self._messages.pop(0)
        return {"type": "websocket.disconnect", "code": 1000}

    async def send_text(self, raw: str) -> None:
        self.sent.append(raw)

    async def send_bytes(self, raw: bytes) -> None:
        pass

    def events(self, kind: str) -> list[dict]:
        return [e for e in (json.loads(r) for r in self.sent) if e.get("type") == kind]


class _FakeLiveSession:
    def __init__(self) -> None:
        self.audio: list[bytes] = []
        self.responses: list = []

    async def send_realtime_input(self, audio=None) -> None:
        self.audio.append(audio)

    async def send_tool_response(self, function_responses) -> None:
        self.responses.append(function_responses)


class _Call:
    def __init__(self, name: str, args: dict | None = None) -> None:
        self.name = name
        self.args = args or {}
        self.id = f"call-{name}"


class _ToolCall:
    def __init__(self, *calls: _Call) -> None:
        self.function_calls = list(calls)


# ---------------------------------------------------------------------------
# The duplicate guard
# ---------------------------------------------------------------------------


@pytest.fixture
def filed(monkeypatch):
    """Counts what actually reached the ticket tool.

    The assertion that matters throughout is this number. A refusal the model
    is happy with, that still filed a second ticket, is the exact bug.
    """
    calls: list[dict] = []

    class _FakeTool:
        async def ainvoke(self, payload, config=None):
            calls.append(payload)
            return "Ticket created successfully. Number 901."

    monkeypatch.setattr(voice_tools, "create_ticket_tool", _FakeTool())

    class _Cfg:
        voice_ticket_duplicate_window_seconds = DUPLICATE_WINDOW

    monkeypatch.setattr("app.core.config.get_settings", lambda: _Cfg())
    return calls


def _ticket_args(subject: str = "Cannot log in") -> dict:
    return {
        "subject": subject,
        "description": "The reset email never arrives.",
        "program_name": "9-month",
        "classification": "Login Issues",
    }


async def _file(state, args=None):
    return await voice_tools.run_tool(
        "create_ticket",
        args or _ticket_args(),
        thread_id=THREAD,
        caller_phone="01150000123",
        caller_national_id="29801011234567",
        state=state,
    )


async def test_one_confirmed_problem_files_exactly_one_ticket(filed):
    """The baseline. Without this passing, nothing below means anything."""
    state = voice_tools.CallState()

    outcome = await _file(state)

    assert len(filed) == 1
    assert outcome.telemetry["refused"] is False
    assert state.count == 1


async def test_asking_twice_in_a_row_files_once(filed):
    """The barge-in shape: cancelled mid-sentence, so it starts over.

    The model has no way to know its own last turn died before the call went
    out, and no memory it can trust about whether it did. So the second attempt
    has to be stopped here rather than talked out of happening.
    """
    state = voice_tools.CallState()

    await _file(state)
    second = await _file(state)

    assert len(filed) == 1
    assert second.telemetry["refused"] is True
    assert second.telemetry["duplicate"] == "too_soon"
    assert state.count == 1


async def test_the_refusal_sends_it_to_check_rather_than_to_the_caller(filed):
    """A blocked duplicate is not an error and the caller must not hear about one.

    Nothing was lost, one ticket exists, and the only thing left to do is find
    out its real number. "Something went wrong" here would have her apologising
    for the one thing that worked.
    """
    state = voice_tools.CallState()
    await _file(state)

    said = (await _file(state)).result["result"]

    assert "check_ticket_opened_on_this_call" in said
    assert "nothing new was created" in said.lower()
    assert "do not call create_ticket again" in said.lower()


async def test_a_second_ticket_is_allowed_once_the_window_has_passed(filed):
    """The guard is a window, not a limit. Callers do have two problems.

    Fifteen seconds is under what confirming a second problem out loud takes,
    so a genuine second ticket never meets this. Aged by backdating the
    timestamp rather than by sleeping or patching the clock: a test that waits
    fifteen seconds gets deleted, and one that redefines `time.monotonic` for
    the whole process to prove a point about tickets is worse.
    """
    import time as real_time

    state = voice_tools.CallState()
    await _file(state)

    state.last_filed_at = real_time.monotonic() - (DUPLICATE_WINDOW + 1)

    second = await _file(state, _ticket_args("Certificate not delivered"))

    assert len(filed) == 2
    assert second.telemetry["refused"] is False
    assert state.count == 2


async def test_a_ticket_in_flight_blocks_a_second_before_the_first_returns(filed):
    """The tighter race: it asks again while the first is still with Zoho.

    The window guard cannot catch this one, because nothing has landed yet and
    `last_filed_at` is still unset. This is what `filing` is for.
    """
    state = voice_tools.CallState()
    state.filing = True

    outcome = await _file(state)

    assert filed == []
    assert outcome.telemetry["duplicate"] == "in_flight"
    assert "being filed right now" in outcome.result["result"].lower()


async def test_a_refused_ticket_does_not_start_the_window(monkeypatch):
    """A refusal created nothing, so there is nothing to protect.

    Otherwise a caller refused at the identity gate would be made to wait out a
    window guarding a ticket that does not exist, and the retry that would have
    worked gets blocked.
    """
    class _RefusingTool:
        def __init__(self):
            self.calls = 0

        async def ainvoke(self, payload, config=None):
            self.calls += 1
            return "TICKET NOT CREATED. We hold no ITI record for this sender."

    tool = _RefusingTool()
    monkeypatch.setattr(voice_tools, "create_ticket_tool", tool)

    class _Cfg:
        voice_ticket_duplicate_window_seconds = DUPLICATE_WINDOW

    monkeypatch.setattr("app.core.config.get_settings", lambda: _Cfg())

    state = voice_tools.CallState()
    await _file(state)
    await _file(state)

    assert tool.calls == 2
    assert state.last_filed_at is None
    assert state.count == 0


async def test_a_crash_leaves_the_next_ticket_possible(monkeypatch):
    """`filing` must not survive an exception.

    Stuck on, it refuses every ticket for the rest of the call and looks exactly
    like the model deciding not to file. Nothing anywhere would say otherwise.
    """
    class _BrokenTool:
        async def ainvoke(self, payload, config=None):
            raise RuntimeError("zoho exploded")

    monkeypatch.setattr(voice_tools, "create_ticket_tool", _BrokenTool())

    class _Cfg:
        voice_ticket_duplicate_window_seconds = DUPLICATE_WINDOW

    monkeypatch.setattr("app.core.config.get_settings", lambda: _Cfg())

    state = voice_tools.CallState()
    await _file(state)

    assert state.filing is False


# ---------------------------------------------------------------------------
# The mic hold
# ---------------------------------------------------------------------------


def _session(messages=None) -> session_mod.VoiceSession:
    return session_mod.VoiceSession(
        _FakeWebSocket(messages), _Settings(), Caller(phone="01150000123")
    )


@pytest.fixture
def quiet_tools(monkeypatch):
    """Every voice tool succeeds and reports nothing, so the session is alone."""
    async def _run_tool(name, args, **kwargs):
        return voice_tools.ToolOutcome(result={"result": "ok"})

    async def _log(**kwargs):
        return None

    monkeypatch.setattr(session_mod, "run_tool", _run_tool)
    monkeypatch.setattr(session_mod, "log_exchange", _log)


async def test_opening_a_ticket_holds_the_mic(quiet_tools):
    """The hold starts when the call goes out, not when it comes back.

    By the time Zoho has answered, the interruption has already happened and
    the turn is already dead.
    """
    voice = _session()

    await voice._handle_tool_call(_FakeLiveSession(), _ToolCall(_Call("create_ticket")))

    assert voice._mic_held is True
    assert voice._ws.events("mic_hold")[0]["on"] is True


async def test_reading_tickets_holds_the_mic_too(quiet_tools):
    """Reads are held for a different reason than writes.

    get_my_tickets is a Zoho search that takes seconds. A caller talking into
    that silence cancels the turn, and the answer they are waiting for dies
    mid-lookup. Nothing duplicates, but the lookup has to be done over, and the
    model coming back from a cancelled turn is the model at its least reliable.
    """
    voice = _session()

    await voice._handle_tool_call(
        _FakeLiveSession(), _ToolCall(_Call("get_my_tickets"))
    )

    assert voice._mic_held is True
    assert voice._ws.events("mic_hold")[0]["on"] is True


async def test_asking_a_question_does_not_hold_the_mic(quiet_tools):
    """Muting somebody is a serious thing to do and only one tool earns it.

    Searching the knowledge base is fast and interrupting it costs nothing: the
    caller changed their mind about the question, which they are entitled to do.
    """
    voice = _session()

    await voice._handle_tool_call(
        _FakeLiveSession(), _ToolCall(_Call(session_mod.RAG_TOOL_NAME, {"query": "tracks"}))
    )

    assert voice._mic_held is False
    assert voice._ws.events("mic_hold") == []


async def test_the_caller_is_not_forwarded_to_gemini_while_held(quiet_tools):
    """The point of the whole mechanism, asserted where it actually happens.

    Frames are read off the browser socket and dropped, not buffered. Replaying
    them afterwards would hand Gemini a question asked into a gap the caller
    now knows was dead air, seconds late and on top of whatever they said next.
    """
    voice = _session(
        [
            {"type": "websocket.receive", "bytes": b"\x01\x02"},
            {"type": "websocket.receive", "bytes": b"\x03\x04"},
        ]
    )
    live = _FakeLiveSession()
    await voice._hold_mic("opening a ticket")

    from fastapi import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect):
        await voice._pump_browser_to_model(live)

    assert live.audio == []


async def test_the_caller_is_forwarded_normally_when_not_held(quiet_tools):
    """The same path with the hold off, so the test above cannot pass vacuously."""
    voice = _session([{"type": "websocket.receive", "bytes": b"\x01\x02"}])
    live = _FakeLiveSession()

    from fastapi import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect):
        await voice._pump_browser_to_model(live)

    assert len(live.audio) == 1


async def test_the_hold_is_released_by_a_spoken_answer_turn(quiet_tools):
    """The release is the turn that SPOKE and called nothing.

    Holding past it would mute the caller while she waits for them to answer,
    which is the failure this mechanism would itself cause.
    """
    voice = _session()
    await voice._hold_mic("opening a ticket")
    # The answer turn: audio went out, no tool ran.
    voice._first_audio_sent = True

    await voice._handle_server_message(_FakeLiveSession(), _turn_complete())

    assert voice._mic_held is False
    assert voice._ws.events("mic_hold")[-1]["on"] is False


async def test_a_spoken_turn_releases_even_when_it_also_ran_the_tool(quiet_tools):
    """The whole exchange can be ONE turn, and the release must accept that.

    Gemini put the one-second line, the get_my_tickets call and the entire
    spoken answer into a single turn. A release condition that demanded a
    tool-free turn -- which this code briefly had -- therefore never fired,
    and the caller stayed muted for the rest of the call, with the hold banner
    up and nothing they said going anywhere. Audio in the turn is the signal;
    what else the turn did is not evidence against the answer having happened.
    """
    voice = _session()
    await voice._hold_mic("checking tickets")
    voice._first_audio_sent = True
    voice._turn_tools = ["get_my_tickets"]

    await voice._handle_server_message(_FakeLiveSession(), _turn_complete())

    assert voice._mic_held is False


async def test_a_silent_turn_does_not_release(quiet_tools):
    """No audio means no answer yet, whatever else the turn carried."""
    voice = _session()
    await voice._hold_mic("opening a ticket")
    voice._first_audio_sent = False

    await voice._handle_server_message(_FakeLiveSession(), _turn_complete())

    assert voice._mic_held is True


async def test_the_watchdog_expires_a_hold_on_time_not_on_frames(quiet_tools):
    """The valve must not depend on the thing being muted.

    The per-frame expiry check only runs when browser audio arrives, and a
    page that goes quiet during a hold starves it -- which is exactly what
    happened, and the caller stayed muted until they gave up and hung up. The
    watchdog ticks on a clock, so a stuck hold now frees itself within one
    tick whatever the page does.
    """
    import time as real_time

    voice = _session()
    await voice._hold_mic("checking tickets")
    voice._hold_deadline = real_time.monotonic() - 1

    task = asyncio.get_running_loop().create_task(voice._watchdog())
    try:
        # One watchdog tick is a 5s sleep; wait it out with margin rather than
        # patching the clock for everything else in the process.
        for _ in range(70):
            if not voice._mic_held:
                break
            await asyncio.sleep(0.1)
    finally:
        task.cancel()

    assert voice._mic_held is False
    assert voice._ws.events("mic_hold")[-1]["reason"] == "timeout"


async def test_the_hold_expires_on_its_own_if_the_turn_never_finishes(quiet_tools):
    """The safety valve, and the reason it exists.

    If Zoho hangs and turn_complete never arrives, a hold with no timeout leaves
    the caller talking into a line that cannot hear them for the rest of the
    call. They would have no idea why.

    Expired by moving the deadline into the past rather than the clock into the
    future, so this asserts the release without redefining time for everything
    else running in the process.
    """
    import time as real_time

    voice = _session()
    await voice._hold_mic("opening a ticket")
    assert await voice._holding_mic() is True

    voice._hold_deadline = real_time.monotonic() - 1

    assert await voice._holding_mic() is False
    assert voice._ws.events("mic_hold")[-1]["reason"] == "timeout"


# ---------------------------------------------------------------------------
# What an interruption is allowed to erase
# ---------------------------------------------------------------------------


class _Content:
    def __init__(self, *, interrupted=False, turn_complete=False) -> None:
        self.interrupted = interrupted
        self.turn_complete = turn_complete
        self.input_transcription = None
        self.output_transcription = None


class _Response:
    def __init__(self, content) -> None:
        self.data = None
        self.server_content = content
        self.tool_call = None


def _interrupted() -> _Response:
    return _Response(_Content(interrupted=True))


def _turn_complete() -> _Response:
    return _Response(_Content(turn_complete=True))


async def test_a_barge_in_does_not_erase_a_ticket_that_really_landed(quiet_tools):
    """A ticket in Zoho is not a claim about a cancelled exchange.

    Everything else about an interrupted turn is dropped, correctly: the
    half-spoken answer was never heard and its tool calls belong to an exchange
    that no longer exists. A row in Zoho is different. Clearing it here lost the
    escalation off the inquiry log every time somebody spoke over the
    confirmation, and the ticket count on the analytics page was short by
    exactly the calls this whole mechanism is about.
    """
    voice = _session()
    voice._turn_opened_ticket = True
    voice._turn_tools = ["create_ticket"]

    await voice._handle_server_message(_FakeLiveSession(), _interrupted())

    assert voice._turn_opened_ticket is True
    # The rest still goes, which is what makes this a narrow exception rather
    # than the interrupt handler quietly doing nothing.
    assert voice._turn_tools == []


async def test_a_barge_in_still_erases_a_turn_that_opened_nothing(quiet_tools):
    """The ordinary case has to keep working, or the test above proves nothing."""
    voice = _session()
    voice._turn_tools = [session_mod.RAG_TOOL_NAME]

    await voice._handle_server_message(_FakeLiveSession(), _interrupted())

    assert voice._turn_opened_ticket is False
    assert voice._turn_tools == []
