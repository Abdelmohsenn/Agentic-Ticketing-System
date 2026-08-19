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

from app.channels.voice.caller import resolve_caller
from app.channels.voice.session import VoiceConfigError, VoiceSession
from app.core.config import get_settings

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

    try:
        await VoiceSession(websocket, settings, caller).run()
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
