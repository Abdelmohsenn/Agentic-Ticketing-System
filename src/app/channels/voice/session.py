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
from app.channels.voice.prompt_loader import VOICE_SYSTEM_PROMPT
from app.channels.voice.rag_tool import FUNCTION_DECLARATION, TOOL_NAME, search_knowledge_base
from app.core.config import Settings

logger = logging.getLogger(__name__)


class VoiceConfigError(RuntimeError):
    """GEMINI_API_KEY is absent, so there is nothing to connect to."""


def build_live_config(settings: Settings) -> dict[str, Any]:
    """The tuning surface, assembled from .env in one place.

    Dicts rather than `types.LiveConnectConfig` deliberately. The Live API is in
    preview and its python enums churn; string keys keep working across SDK
    bumps that rename a class.
    """
    config: dict[str, Any] = {
        # AUDIO only. The API rejects asking for AUDIO and TEXT together, which
        # is why the transcription fields below exist at all.
        "response_modalities": ["AUDIO"],
        "system_instruction": VOICE_SYSTEM_PROMPT,
        "temperature": settings.voice_temperature,
        # These two are the whole reason you can read what was said. Without
        # them you get audio and no idea what the model heard.
        "input_audio_transcription": {},
        "output_audio_transcription": {},
        "tools": [{"function_declarations": [FUNCTION_DECLARATION]}],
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

    # Absent by default. The model's own default is already `minimal`, and
    # sending an unsupported field fails the whole connect, so an empty
    # VOICE_THINKING_LEVEL means "do not send it".
    if settings.voice_thinking_level:
        config["thinking_config"] = {"thinking_level": settings.voice_thinking_level}

    return config


class VoiceSession:
    """One call. Owns the browser socket and the Gemini socket together."""

    def __init__(self, websocket: WebSocket, settings: Settings) -> None:
        self._ws = websocket
        self._settings = settings
        self._turn_started: float | None = None
        # Reset at the start of every turn, so the latency stat measures the
        # first audio byte of each answer rather than only the first answer.
        self._first_audio_sent = False

        # One id for the whole call, so every turn of one conversation groups
        # together in the inquiry log. There is no thread id to inherit: a voice
        # call arrives on a bare websocket with nothing identifying it.
        self._thread_id = f"voice-{uuid.uuid4()}"

        # Transcripts stream in as fragments, a few words at a time, so a turn
        # has to be accumulated and written when it ends rather than logged per
        # event. Both are cleared on turn_complete and on a barge-in.
        self._question_parts: list[str] = []
        self._answer_parts: list[str] = []

    async def run(self) -> None:
        if not self._settings.gemini_api_key:
            raise VoiceConfigError(
                "GEMINI_API_KEY is not set in .env. Get a key from "
                "https://aistudio.google.com/apikey and add it."
            )

        client = genai.Client(api_key=self._settings.gemini_api_key)
        config = build_live_config(self._settings)
        model = self._settings.voice_model

        logger.info("Voice session opening on %s (voice=%s)", model, self._settings.voice_name)

        async with client.aio.live.connect(model=model, config=config) as session:
            await self._emit("ready", {"model": model, "voice": self._settings.voice_name})

            up = asyncio.create_task(self._pump_browser_to_model(session), name="voice-up")
            down = asyncio.create_task(self._pump_model_to_browser(session), name="voice-down")

            # Whichever side dies first ends the call. Waiting on both would
            # hang forever when the browser tab closes, because the Gemini
            # socket stays happily open with nothing arriving.
            done, pending = await asyncio.wait({up, down}, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            for task in done:
                # Re-raises whatever actually went wrong, instead of letting a
                # crashed pump look like a clean hangup.
                task.result()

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
                self._question_parts.append(content.input_transcription.text)
                await self._emit("user_text", {"text": content.input_transcription.text})

            if content.output_transcription and content.output_transcription.text:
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
                await self._emit("interrupted", {})

            if content.turn_complete:
                await self._log_turn()
                await self._emit("turn_complete", {})

        if response.tool_call:
            await self._handle_tool_call(session, response.tool_call)

    async def _handle_tool_call(self, session: Any, tool_call: Any) -> None:
        """Run the RAG tool and hand the result back.

        Function calling on this model is synchronous only: there is no
        NON_BLOCKING behaviour, so the model is silent for exactly as long as
        this takes. That is why every stage is timed and reported.
        """
        responses = []

        for call in tool_call.function_calls:
            if call.name != TOOL_NAME:
                logger.warning("Model called an unknown tool: %s", call.name)
                responses.append(
                    types.FunctionResponse(
                        id=call.id,
                        name=call.name,
                        response={"error": f"Unknown tool {call.name}"},
                    )
                )
                continue

            query = (call.args or {}).get("query", "")
            await self._emit("tool_call", {"name": call.name, "query": query})

            try:
                context, timing = await search_knowledge_base(
                    query, top_k=self._settings.voice_top_k
                )
            except Exception as exc:
                logger.exception("Voice RAG tool failed for query %r", query)
                await self._emit("tool_error", {"error": str(exc)})
                responses.append(
                    types.FunctionResponse(
                        id=call.id,
                        name=call.name,
                        response={
                            "error": (
                                "The knowledge base could not be reached. Tell the "
                                "caller there is a technical problem and do not "
                                "answer from memory."
                            )
                        },
                    )
                )
                continue

            await self._emit(
                "tool_result",
                {
                    "hits": timing.hits,
                    "embed_ms": round(timing.embed_ms, 1),
                    "search_ms": round(timing.search_ms, 1),
                    "total_ms": round(timing.total_ms, 1),
                    "chars": len(context),
                },
            )

            responses.append(
                types.FunctionResponse(
                    id=call.id,
                    name=call.name,
                    response={"result": context},
                )
            )

        await session.send_tool_response(function_responses=responses)

    # ------------------------------------------------------------------

    async def _log_turn(self) -> None:
        """Write the finished turn to the inquiry log and start a fresh one.

        Fragments are joined with no separator. The Live API splits a
        transcript mid-sentence and carries its own leading spaces, so joining
        on a space would put gaps inside words.
        """
        question = "".join(self._question_parts)
        answer = "".join(self._answer_parts)
        self._question_parts.clear()
        self._answer_parts.clear()

        # No is_inquiry: this agent talks to Gemini Live directly and never runs
        # the RAG gate, so nothing here has classified the turn. The column stays
        # NULL and the analytics page counts these separately rather than
        # guessing, which would quietly skew every number on it.
        await log_exchange(
            thread_id=self._thread_id,
            question=question,
            answer=answer,
            channel="voice",
        )

    def _since_turn_start(self) -> float | None:
        if self._turn_started is None:
            return None
        return round((time.perf_counter() - self._turn_started) * 1000, 1)

    async def _emit(self, event_type: str, payload: dict[str, Any]) -> None:
        await self._ws.send_text(json.dumps({"type": event_type, **payload}))
