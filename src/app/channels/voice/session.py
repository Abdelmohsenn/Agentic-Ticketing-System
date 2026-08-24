"""Bridges one browser websocket to one Gemini Live session.

Two pumps run at once and neither may block the other:

    browser  --16kHz PCM-->  [up pump]    -->  Gemini
    browser  <--24kHz PCM--  [down pump]  <--  Gemini
             <--JSON events--

The JSON events are what makes this a test rig rather than a phone: every
transcript fragment, every tool call and every stage timing is pushed to the
page so you can watch where the latency went.

Session limits worth knowing: audio-only Live sessions cap out around ten to
fifteen minutes. There is no resumption here on purpose. When it dies, reload.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect
from google import genai
from google.genai import types

from app.agent.inquiry_log import log_exchange
from app.auth.caller import Caller
from app.channels.voice.prompt_loader import build_system_instruction
from app.channels.voice.tools import (
    CREATE_TICKET_TOOL_NAME,
    FUNCTION_DECLARATIONS,
    GET_MY_TICKETS_TOOL_NAME,
    RAG_TOOL_NAME,
    CallState,
    run_tool,
)
from app.core.config import Settings

logger = logging.getLogger(__name__)

# The tools that hold the caller's mic while they run, and what the page shows
# for each. Both go to Zoho, which answers in seconds, not milliseconds, and a
# barge-in into that silence cancels the model's turn. For a write that meant
# duplicate tickets; for a read it means the answer the caller is waiting for
# dies mid-lookup and the model starts over. The knowledge base is deliberately
# NOT here: it answers fast, and someone changing their question mid-search is
# allowed to.
_MIC_HOLD_TOOLS = {
    CREATE_TICKET_TOOL_NAME: "opening a ticket",
    GET_MY_TICKETS_TOOL_NAME: "checking tickets",
}


class VoiceConfigError(RuntimeError):
    """GEMINI_API_KEY is absent, so there is nothing to connect to."""


class _CallOver(Exception):
    """This call is finished, for a reason that is not a failure.

    Three of them: the caller asked for a human, the caller said goodbye, or
    nobody said anything for long enough that the line was clearly abandoned.

    An exception rather than a flag checked in a loop, because the close has to
    unwind out of `receive()` from deep inside a turn. It is caught in `run()`.
    """


def build_live_config(settings: Settings, caller: Caller, profile: str = "") -> dict[str, Any]:
    """The tuning surface, assembled from .env in one place.

    Dicts rather than `types.LiveConnectConfig` deliberately. The Live API is in
    preview and its python enums churn; string keys keep working across SDK
    bumps that rename a class.

    The instruction is built per call, because who is on the line changes what
    this agent is allowed to do and there is no way to tell it later. `profile`
    is the same story and is why it has to arrive here rather than being fetched
    when it is first needed: there is no second chance to tell a Live session
    anything.
    """
    config: dict[str, Any] = {
        # AUDIO only. The API rejects asking for AUDIO and TEXT together, which
        # is why the transcription fields below exist at all.
        "response_modalities": ["AUDIO"],
        "system_instruction": build_system_instruction(caller, profile),
        "temperature": settings.voice_temperature,
        # These two are the whole reason you can read what was said. Without
        # them you get audio and no idea what the model heard.
        "input_audio_transcription": {},
        "output_audio_transcription": {},
        "tools": [{"function_declarations": FUNCTION_DECLARATIONS}],
        "speech_config": {
            "voice_config": {"prebuilt_voice_config": {"voice_name": settings.voice_name}}
        },
        "realtime_input_config": {
            "automatic_activity_detection": {
                "disabled": False,
                "start_of_speech_sensitivity": settings.voice_vad_start_sensitivity,
                "end_of_speech_sensitivity": settings.voice_vad_end_sensitivity,
                "prefix_padding_ms": settings.voice_vad_prefix_padding_ms,
                "silence_duration_ms": settings.voice_vad_silence_duration_ms,
            }
        },
    }

    # Empty means "do not send the field", which leaves the model on its own
    # default of `minimal`.
    #
    # `minimal` is chosen by Google for latency, and it is the wrong default for
    # an agent that has to decide to stop talking and call a tool. Under it this
    # model will happily narrate an action it never took: it said the ticket was
    # open, twice, with a different invented number each time. Raise this to
    # `low` before blaming the prompt.
    if settings.voice_thinking_level:
        config["thinking_config"] = {"thinking_level": settings.voice_thinking_level}

    return config


class VoiceSession:
    """One call. Owns the browser socket and the Gemini socket together."""

    def __init__(
        self,
        websocket: WebSocket,
        settings: Settings,
        caller: Caller,
        profile: str = "",
    ) -> None:
        self._ws = websocket
        self._settings = settings
        # Resolved before the session opened, so the greeting can use their
        # name and an unknown number is handled in the first sentence rather
        # than after a minute of describing a problem we cannot file.
        self._caller = caller
        # What we already know about them, fenced, or "" for a caller we cannot
        # place or who has no history yet. Kept on the session as well as spliced
        # into the instruction, purely so the debug page can show what the model
        # was given.
        self._profile = profile
        self._turn_started: float | None = None
        # Reset at the start of every turn, so the latency stat measures the
        # first audio byte of each answer rather than only the first answer.
        self._first_audio_sent = False
        # "escalated" or "ended", set when the matching tool runs and acted on
        # at the next turn_complete, so the closing line is heard in full.
        self._hangup: str | None = None

        # Bumped whenever the caller or the model actually says something. The
        # watchdog reads it; audio frames do not count, because the microphone
        # streams whether or not anyone is in the room.
        self._last_activity = time.monotonic()

        # What this call really did, as opposed to what the model says it did.
        # Owned by Python, never writable by the model, and handed back to it on
        # every tool reply. The caller cannot see Zoho, so if the model is the
        # only record of whether a ticket exists, nobody can catch it being
        # wrong until someone misses a deadline.
        self._state = CallState()

        # One id for the whole call, so every turn of one conversation groups
        # together in the inquiry log. There is no thread id to inherit: a voice
        # call arrives on a bare websocket with nothing identifying it.
        self._thread_id = f"voice-{uuid.uuid4()}"

        # Transcripts stream in as fragments, a few words at a time, so a turn
        # has to be accumulated and written when it ends rather than logged per
        # event. Both are cleared on turn_complete and on a barge-in.
        self._question_parts: list[str] = []
        self._answer_parts: list[str] = []

        # While this is set, the caller's audio is read off the browser socket
        # and dropped instead of being forwarded to Gemini.
        #
        # This is the fix for the worst thing this channel does. Filing a ticket
        # is a synchronous tool call: the model announces it, stops talking, and
        # waits. If the caller says anything into that gap, Gemini's own VAD
        # calls it a barge-in and cancels the turn, and the tool call that was
        # about to be sent never is. The caller has been told their ticket is
        # open and no ticket exists, which they cannot check and will not find
        # out until they miss the deadline they rang about. The other shape of
        # the same bug is the model starting over and filing two or three.
        #
        # So for those few seconds Gemini simply does not hear the room. There
        # is nothing to interrupt, and the sequence finishes.
        #
        # `_hold_deadline` is the safety valve. Muting a caller is a serious
        # thing to do and every path that sets this must have one that clears
        # it; the deadline is what covers the paths nobody thought of, like Zoho
        # never answering at all.
        self._mic_held = False
        self._hold_deadline = 0.0

        # What this turn's tools did, which is how a voice turn gets classified
        # for the inquiry log. There is no RAG gate on this channel and there
        # does not need to be one: the model reaches the knowledge base through
        # a tool, so "did this turn need retrieval" is something we watched
        # happen rather than something a second model has to guess at. Cleared
        # with the transcript parts, on turn_complete and on a barge-in.
        self._turn_tools: list[str] = []
        self._turn_rag_hits: int | None = None
        self._turn_opened_ticket = False

    async def run(self) -> None:
        if not self._settings.gemini_api_key:
            raise VoiceConfigError(
                "GEMINI_API_KEY is not set in .env. Get a key from "
                "https://aistudio.google.com/apikey and add it."
            )

        client = genai.Client(api_key=self._settings.gemini_api_key)
        config = build_live_config(self._settings, self._caller, self._profile)
        model = self._settings.voice_model

        logger.info(
            "Voice session %s opening on %s (voice=%s, caller=%s, profile=%s)",
            self._thread_id,
            model,
            self._settings.voice_name,
            "known" if self._caller.is_known else "unknown",
            f"{len(self._profile)} chars" if self._profile else "none",
        )

        try:
            await self._run_call(client, model, config)
        finally:
            # Every ending, not just the polite one. A goodbye, the watchdog
            # deciding the line was abandoned, a handover, or the browser tab
            # closing all land here, and all of them are a conversation that is
            # over. Putting this on `end_call` alone would summarise only the
            # callers who said goodbye properly, which is not most of them.
            await self._write_summary()

    async def _run_call(self, client: Any, model: str, config: dict[str, Any]) -> None:
        async with client.aio.live.connect(model=model, config=config) as session:
            await self._emit(
                "ready",
                {
                    "model": model,
                    "voice": self._settings.voice_name,
                    # Whether the caller was recognised, not who they are. The
                    # page is a debug view, and printing a national ID onto a
                    # screen is exactly what the prompt forbids saying aloud.
                    "caller_known": self._caller.is_known,
                    "caller_name": self._caller.full_name,
                    # What the model was actually given. When it narrates an
                    # action instead of taking it, the first question is always
                    # "did it even have that tool?", and guessing at the answer
                    # costs more than printing it.
                    "tools": [d["name"] for d in FUNCTION_DECLARATIONS],
                    # The standing profile, exactly as spliced into the
                    # instruction, or "" when there is none. The page keeps it
                    # behind a toggle that starts hidden: this is a real
                    # person's record and it should not be sitting on screen
                    # behind whoever walks past during a demo. It is here
                    # because "is the summary reaching the model?" is otherwise
                    # unanswerable without reading the server log.
                    "profile": self._profile,
                },
            )

            up = asyncio.create_task(self._pump_browser_to_model(session), name="voice-up")
            down = asyncio.create_task(self._pump_model_to_browser(session), name="voice-down")
            idle = asyncio.create_task(self._watchdog(), name="voice-idle")

            # Whichever finishes first ends the call. Waiting on all of them
            # would hang forever when the browser tab closes, because the Gemini
            # socket stays happily open with nothing arriving.
            done, pending = await asyncio.wait(
                {up, down, idle}, return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()
            try:
                for task in done:
                    # Re-raises whatever actually went wrong, instead of letting
                    # a crashed pump look like a clean hangup.
                    task.result()
            except _CallOver as over:
                logger.info("Voice session %s ended (%s)", self._thread_id, over)

    async def _write_summary(self) -> None:
        """Fold this call into the caller's standing profile.

        The voice twin of `end_chat_session`, and it exists because the sweeper
        cannot do this one. Attribution there is a regex for a national ID in
        what the user typed, and nobody says their national ID out loud on a
        call: we know who they are from the number they rang on. So the id is
        handed to `plan_summary` directly, which is the only reason a voice call
        gets summarised at all.

        Nothing here may raise. The call is already over, the caller has hung
        up, and there is no one left to tell. A failed summary is a missing row,
        not a failed call.

        Three phases with the model call between them, holding no transaction.
        Neon closes one left idle for five minutes and a slow provider can reach
        that. Same shape as `end_chat_session` and the ingestion pipeline.
        """
        if not self._caller.national_id:
            # The ordinary case for a number not on file. There is no row to
            # write against and nothing about them is stored our side.
            return

        try:
            from app.core.container import get_container
            from app.summarizer.session_summary import (
                generate_summary,
                plan_summary,
                store_summary,
            )

            container = get_container()

            async with container.session() as session:
                plan = await plan_summary(
                    session,
                    thread_id=self._thread_id,
                    national_id=self._caller.national_id,
                )

            if plan is None:
                return

            summary = await generate_summary(plan)
            if summary is None:
                return

            async with container.session() as session:
                await store_summary(session, plan, summary)
        except Exception:
            logger.exception("Could not summarise voice call %s", self._thread_id)

    async def _watchdog(self) -> None:
        """End a call nobody is on any more.

        Without this a forgotten browser tab holds a Live session open until
        Google's own limit, billed by the minute the whole time, and the caller
        who wandered off is not coming back to close it.

        Audio frames are not activity: the microphone streams a silent room just
        as busily as a conversation. Only somebody actually saying something
        counts, which is why `_last_activity` moves on transcripts alone.
        """
        # No early return when the idle timeout is disabled: this loop also
        # expires a stuck mic hold now, and that duty does not switch off with
        # the idle check.
        timeout = self._settings.voice_idle_timeout_seconds

        while True:
            await asyncio.sleep(5)

            # Once a hangup is pending, waiting on the closing line is a matter
            # of seconds. If turn_complete never arrives after it, the call
            # would otherwise sit open with the caller having been told goodbye,
            # and whatever they say next starts a conversation nobody is having.
            if self._hangup and time.monotonic() - self._last_activity >= 5:
                logger.info(
                    "Voice call %s: %s pending and gone quiet, closing",
                    self._thread_id,
                    self._hangup,
                )
                await self._emit("call_ended", {"reason": self._hangup})
                raise _CallOver(self._hangup)

            # The hold's safety valve, on a clock instead of on luck. It used
            # to live only on the incoming-audio path, and the page stops
            # sending audio the moment it hears "hold" -- so the one situation
            # that needed the valve was also the one that starved it, and a
            # hold that missed its release muted the caller for the rest of
            # the call. This loop ticks every five seconds no matter what.
            if self._mic_held and time.monotonic() >= self._hold_deadline:
                logger.error(
                    "Voice call %s: mic hold expired without a release; freeing the caller",
                    self._thread_id,
                )
                await self._release_mic("timeout")

            quiet_for = time.monotonic() - self._last_activity
            if timeout > 0 and quiet_for >= timeout:
                logger.info(
                    "Voice call %s idle for %.0fs, closing", self._thread_id, quiet_for
                )
                await self._emit("call_ended", {"reason": "idle"})
                raise _CallOver("idle")

    # ------------------------------------------------------------------
    # browser -> model
    # ------------------------------------------------------------------

    async def _pump_browser_to_model(self, session: Any) -> None:
        while True:
            message = await self._ws.receive()

            if message["type"] == "websocket.disconnect":
                raise WebSocketDisconnect(message.get("code", 1000))

            chunk = message.get("bytes")
            if chunk:
                # Dropped, not buffered. Replaying it afterwards would hand
                # Gemini a question asked into a gap the caller now knows was
                # dead air, seconds late and on top of whatever they said next.
                # Ignoring it is what was asked for and what a person on hold
                # expects.
                if await self._holding_mic():
                    continue

                # 16 kHz mono little-endian 16-bit PCM. Anything else is
                # accepted silently and comes back as gibberish, so the page
                # and this string have to agree exactly.
                await session.send_realtime_input(
                    audio=types.Blob(data=chunk, mime_type="audio/pcm;rate=16000")
                )
                continue

            text = message.get("text")
            if text:
                await self._handle_control(session, text)

    # ------------------------------------------------------------------
    # the mic hold
    # ------------------------------------------------------------------

    async def _hold_mic(self, reason: str) -> None:
        """Stop forwarding the caller to Gemini until the turn finishes."""
        if self._mic_held:
            return

        self._mic_held = True
        self._hold_deadline = time.monotonic() + self._settings.voice_ticket_lock_timeout_seconds
        logger.info("Voice call %s: holding the mic (%s)", self._thread_id, reason)
        await self._emit("mic_hold", {"on": True, "reason": reason})

    async def _release_mic(self, reason: str) -> None:
        if not self._mic_held:
            return

        self._mic_held = False
        self._hold_deadline = 0.0
        logger.info("Voice call %s: mic live again (%s)", self._thread_id, reason)
        await self._emit("mic_hold", {"on": False, "reason": reason})

    async def _holding_mic(self) -> bool:
        """Is the caller's audio being dropped right now?

        Checked per audio frame, which is every 32 ms, so this doubles as the
        clock the timeout runs on. That is deliberate: a hold released by a
        background task could outlive the socket it was muting, whereas this
        can only ever fire while somebody is still talking into it.
        """
        if not self._mic_held:
            return False

        if time.monotonic() >= self._hold_deadline:
            # Should never happen. It means the turn never completed, which on
            # this path means the tool never came back, so the log line says so
            # loudly rather than reporting a routine release.
            logger.error(
                "Voice call %s: ticket hold hit the %ds timeout without the turn "
                "completing; giving the caller their mic back",
                self._thread_id,
                self._settings.voice_ticket_lock_timeout_seconds,
            )
            await self._release_mic("timeout")
            return False

        return True

    async def _handle_control(self, session: Any, raw: str) -> None:
        """Control messages from the page. Only used for the timing marker."""
        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Voice control message was not JSON: %r", raw[:200])
            return

        # The page runs a crude energy check purely to stamp when you stopped
        # talking. VAD itself stays server-side; this is only a clock.
        if event.get("type") == "user_stopped":
            self._turn_started = time.perf_counter()

    # ------------------------------------------------------------------
    # model -> browser
    # ------------------------------------------------------------------

    async def _pump_model_to_browser(self, session: Any) -> None:
        """One turn per `receive()`, so loop until the socket actually dies.

        `session.receive()` is not a stream for the whole call. Its own loop is

            while result := await self._receive():
                if result.server_content and result.server_content.turn_complete:
                    yield result
                    break

        so the generator ends the moment the model finishes answering. A single
        `async for` here is therefore exactly one question, and when it returned
        the whole call hung up. Every turn needs a fresh generator.
        """
        while True:
            self._first_audio_sent = False
            got_message = False

            async for response in session.receive():
                got_message = True
                await self._handle_server_message(session, response)

            if not got_message:
                # A turn that yields nothing at all means Gemini is gone, not
                # that the caller was quiet. Without this the loop above returns
                # instantly forever and pins a core.
                logger.info("Gemini closed the live session")
                return

    async def _handle_server_message(self, session: Any, response: Any) -> None:
        # A single event can carry several of these at once, so every branch
        # below is an `if`, never an `elif`.
        if response.data:
            if not self._first_audio_sent:
                self._first_audio_sent = True
                await self._emit("first_audio", {"ms": self._since_turn_start()})
            await self._ws.send_bytes(response.data)

        content = response.server_content
        if content:
            if content.input_transcription and content.input_transcription.text:
                self._last_activity = time.monotonic()
                self._question_parts.append(content.input_transcription.text)
                await self._emit("user_text", {"text": content.input_transcription.text})

            if content.output_transcription and content.output_transcription.text:
                self._last_activity = time.monotonic()
                self._answer_parts.append(content.output_transcription.text)
                await self._emit("model_text", {"text": content.output_transcription.text})

            if content.interrupted:
                # Barge-in. Everything already queued for playback is now stale
                # and has to be dropped, or the caller hears the answer to the
                # question they just cancelled.
                self._first_audio_sent = False
                # The half-spoken answer is dropped too. Logging it would record
                # the caller as having been told something they never heard.
                self._question_parts.clear()
                self._answer_parts.clear()
                # And the tool record with it. Those calls belong to the
                # exchange that was just cancelled; carried into the next turn
                # they would classify a plain "sorry, what?" as an inquiry and
                # attribute someone else's chunk count to it.
                #
                # A ticket that really landed is the exception and survives. It
                # is not a claim about a cancelled exchange, it is a row in
                # Zoho, and clearing the flag here lost the escalation off the
                # inquiry log every time somebody spoke over the confirmation.
                # The ticket count on the analytics page was quietly short by
                # exactly the calls this whole change is about.
                opened = self._turn_opened_ticket
                self._reset_turn_tools()
                self._turn_opened_ticket = opened
                await self._emit("interrupted", {})

            if content.turn_complete:
                # Release on a turn that SPOKE. A silent turn_complete keeps
                # the hold, because the answer has not happened yet.
                #
                # Deliberately NOT "spoke and called no tool". That stricter
                # condition muted a caller for good: Gemini put the one-second
                # line, the tool call and the whole answer into a single turn,
                # so no tool-free turn ever completed and nothing released.
                # The case this readmits -- a turn_complete landing between
                # the announcement and the answer -- is a one-to-two-second
                # window that the page's playback drain and the duplicate
                # guard both cover, which is survivable in a way a permanent
                # mute is not.
                if self._mic_held and self._first_audio_sent:
                    await self._release_mic("answer spoken")

                await self._log_turn()
                await self._emit("turn_complete", {})

                if self._hangup:
                    # The closing line has now been spoken in full. On a
                    # handover, everything after this point is the telephony
                    # layer's job; today that is nobody, so the call ends here
                    # either way.
                    logger.info(
                        "Voice call %s closing (%s)", self._thread_id, self._hangup
                    )
                    await self._emit(
                        "escalate" if self._hangup == "escalated" else "call_ended", {}
                    )
                    raise _CallOver(self._hangup)

        if response.tool_call:
            await self._handle_tool_call(session, response.tool_call)

    async def _handle_tool_call(self, session: Any, tool_call: Any) -> None:
        """Run every tool the model asked for and hand the results back.

        Function calling on this model is synchronous only: there is no
        NON_BLOCKING behaviour, so the model is silent for exactly as long as
        this takes. That is why every stage is timed and reported, and why the
        prompt makes it announce a ticket before opening one.

        The caller's number goes to `run_tool` through the config, never as an
        argument, so the model cannot reach it and cannot change it.
        """
        responses = []

        for call in tool_call.function_calls:
            args = dict(call.args or {})
            logger.info("[%s] tool call: %s(%s)", self._thread_id, call.name, args)
            await self._emit("tool_call", {"name": call.name, "args": args})

            # Recorded before the call runs, so a tool that crashes still counts
            # as an attempt. `tools_used` exists precisely to tell a ticket that
            # was refused at the identity gate apart from a turn that never
            # tried to open one, and a crash is the same kind of fact.
            self._turn_tools.append(call.name)

            # Before the tool runs, not after. The gap this protects opens the
            # moment she stops talking to call Zoho, and by the time it has
            # answered the damage is already done.
            if call.name in _MIC_HOLD_TOOLS:
                await self._hold_mic(_MIC_HOLD_TOOLS[call.name])

            try:
                outcome = await run_tool(
                    call.name,
                    args,
                    thread_id=self._thread_id,
                    caller_phone=self._caller.phone,
                    caller_national_id=self._caller.national_id,
                    state=self._state,
                )
            except Exception as exc:
                # run_tool handles its own failures, so reaching here means
                # something broke outside a tool. The model still has to be
                # told, or it waits for a response that never comes.
                logger.exception("Voice tool %s crashed", call.name)
                await self._emit("tool_error", {"name": call.name, "error": str(exc)})
                responses.append(
                    types.FunctionResponse(
                        id=call.id,
                        name=call.name,
                        response={
                            "error": (
                                "That did not work because of a technical problem. "
                                "Tell the caller plainly and do not invent an answer."
                            )
                        },
                    )
                )
                continue

            await self._emit(
                "tool_result", {"name": call.name, **outcome.telemetry}
            )

            # The same two numbers the web path takes off its RagTrace, read
            # here off the telemetry the tools already report. Summed rather
            # than assigned: the model can ask the knowledge base twice in one
            # turn, and the log should say how much it got in total.
            if call.name == RAG_TOOL_NAME:
                self._turn_rag_hits = (self._turn_rag_hits or 0) + outcome.telemetry.get(
                    "hits", 0
                )

            # `is False`, not falsy. A refusal reports True and a crash reports
            # no `refused` key at all, and neither of those opened a ticket.
            # Only the success path sets it to False.
            if (
                call.name == CREATE_TICKET_TOOL_NAME
                and outcome.telemetry.get("refused") is False
            ):
                self._turn_opened_ticket = True

            if outcome.hangup:
                # Flagged, not acted on. The model has not spoken its closing
                # line yet, so hanging up here would cut it off mid-sentence.
                # The turn_complete handler does that.
                self._hangup = outcome.hangup

            responses.append(
                types.FunctionResponse(
                    id=call.id,
                    name=call.name,
                    response=outcome.result,
                )
            )

        await session.send_tool_response(function_responses=responses)

    # ------------------------------------------------------------------

    def _reset_turn_tools(self) -> None:
        self._turn_tools.clear()
        self._turn_rag_hits = None
        self._turn_opened_ticket = False

    async def _log_turn(self) -> None:
        """Write the finished turn to the inquiry log and start a fresh one.

        Fragments are joined with no separator. The Live API splits a
        transcript mid-sentence and carries its own leading spaces, so joining
        on a space would put gaps inside words.

        Every turn is handed over; `log_exchange` decides what becomes of it.
        Tools are the evidence on this channel, because there is no gate model
        here. The turns that ran one are stored with their transcript, and the
        rest are counted as small talk and thrown away -- the model answers
        "hello" and "thanks for your help" out of its system instruction and
        touches nothing, so a turn with no tool call carries nothing to read.
        `end_call` does not count as a tool for this purpose; it is how goodbye
        reaches us.

        This misses a real question the model answered from its instruction
        without searching, which is counted as a greeting. That is the price of
        watching instead of asking, and it errs the way the log wants: it
        under-reports rather than filling the table with greetings.
        """
        question = "".join(self._question_parts)
        answer = "".join(self._answer_parts)
        # Snapshotted before the reset, because log_exchange is awaited and the
        # next turn's transcript can start arriving while it is in flight.
        tools = list(self._turn_tools)
        rag_hits = self._turn_rag_hits
        opened_ticket = self._turn_opened_ticket
        self._question_parts.clear()
        self._answer_parts.clear()
        self._reset_turn_tools()

        # Both sides at INFO, whether or not the row is written. On a text
        # channel you can scroll back and read what was said; here the words
        # only exist as sound unless something writes them down, and "the model
        # claimed X" is unfalsifiable without the transcript next to the tool
        # calls in the same log. The inquiry filter is about what IT support
        # reads later, not about what this call is allowed to say out loud.
        logger.info("[%s] caller: %s", self._thread_id, question)
        logger.info("[%s] agent:  %s", self._thread_id, answer)

        await log_exchange(
            thread_id=self._thread_id,
            question=question,
            answer=answer,
            channel="voice",
            # The RAG tool specifically, not any tool. There is no gate on
            # this channel, so calling the knowledge base IS the evidence that
            # the caller asked something it could answer. Filing a ticket or
            # reading one back is the ticket flow, which still reaches the
            # table -- `log_exchange` stores a turn that ran any tool -- but is
            # not an inquiry and must not inflate that count.
            is_inquiry=RAG_TOOL_NAME in tools,
            chunks_found=rag_hits,
            escalated=opened_ticket,
            tools_used=tools or None,
        )

    def _since_turn_start(self) -> float | None:
        if self._turn_started is None:
            return None
        return round((time.perf_counter() - self._turn_started) * 1000, 1)

    async def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        await self._ws.send_text(json.dumps({"type": event_type, **payload}))
