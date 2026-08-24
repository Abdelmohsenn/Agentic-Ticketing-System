"""FastAPI routes for the voice spike.

    GET  /voice      the test page, mic plus transcripts plus timings
    WS   /voice/ws   raw PCM in both directions

The page is read from disk per request rather than mounted as static files, so
editing the HTML only needs a browser refresh, not a server restart.
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect
from starlette.responses import HTMLResponse

from app.auth.caller import Caller, resolve_caller
from app.channels.voice.session import VoiceConfigError, VoiceSession
from app.core.config import get_settings
from app.core.container import get_container
from app.summarizer.recall import profile_block

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/voice", tags=["voice"])

_PAGE_PATH = Path(__file__).parent / "static" / "index.html"


@router.get("")
async def voice_test_page() -> HTMLResponse:
    return HTMLResponse(_PAGE_PATH.read_text(encoding="utf-8"))


@router.websocket("/ws")
async def voice_websocket(
    websocket: WebSocket,
    # The number the call came in on. Today a text box on the test page; when
    # telephony lands this is the only line that changes, because everything
    # downstream already treats it as something the transport supplies.
    #
    # A browser can type any number here, so this is a development stand-in and
    # nothing more. On a real line the network sets it, and until then no one
    # should point this route at anything that matters.
    from_: str | None = Query(default=None, alias="from"),
) -> None:
    await websocket.accept()
    settings = get_settings()

    # Resolved before the model is told anything. Who is calling decides what
    # this session may do, and the system instruction is fixed at connect.
    caller = await resolve_caller(from_)
    profile = await _profile_for(caller)

    try:
        await VoiceSession(websocket, settings, caller, profile).run()
        # The session decided the call is over. Close explicitly rather than
        # relying on the handler returning, so the browser gets an onclose it
        # can act on even if something upstream would have kept the socket up.
        await _close_quietly(websocket)
    except WebSocketDisconnect:
        logger.info("Voice session closed by the browser")
    except VoiceConfigError as exc:
        # Surfaced on the page rather than only in the log, because the usual
        # cause is a missing key and the page is where you find out.
        logger.error("Voice session refused: %s", exc)
        await _close_with_error(websocket, str(exc))
    except Exception as exc:
        logger.exception("Voice session failed")
        await _close_with_error(websocket, f"{type(exc).__name__}: {exc}")


async def _profile_for(caller: Caller) -> str:
    """What we already know about this caller, fenced and ready to splice in.

    Read HERE, before the Live session exists, because a Live session's system
    instruction is fixed at connect and there is no way to tell it anything
    afterwards. Everything the model will ever know about who it is talking to
    has to be decided in this function and the one above it.

    On the text channels this same block is handed over the moment `verify_otp`
    succeeds, and the rule there is that it may not be assembled before the
    person has proved who they are. That rule is met here, not skipped: the
    number the call arrived on was matched against ITI's record by
    `resolve_caller`, which is the same proof, and it is why no code is sent on
    this channel either. A caller we could not place has no national id, so
    there is nothing to look up and nothing is looked up.

    Returns "" for every failure. A caller with no history is the ordinary case
    on the day they first ring us, and a database hiccup must not cost somebody
    a call: being talked to by an assistant that does not happen to remember
    them is a working call, and refusing to connect is not.
    """
    if not caller.national_id:
        return ""

    try:
        async with get_container().session() as session:
            block = await profile_block(session, caller.national_id)
    except Exception:
        logger.exception(
            "Could not read the profile for %s; carrying on without it",
            caller.national_id,
        )
        return ""

    if not block:
        logger.info("No standing profile for %s yet", caller.national_id)
        return ""

    logger.info(
        "Recalled the standing profile for %s (%d chars)",
        caller.national_id,
        len(block),
    )
    return block


async def _close_quietly(websocket: WebSocket) -> None:
    """Close, and do not care if it was already gone."""
    try:
        await websocket.close()
    except Exception:
        logger.debug("Voice socket was already closed", exc_info=True)


async def _close_with_error(websocket: WebSocket, message: str) -> None:
    try:
        await websocket.send_json({"type": "error", "error": message})
        await websocket.close()
    except Exception:
        # The socket is very often already gone by this point. Nothing to do,
        # and raising here would bury the original failure.
        logger.debug("Could not report the voice error to the browser", exc_info=True)
