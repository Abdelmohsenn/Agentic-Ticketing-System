"""FastAPI routes for the voice spike.

    GET  /voice      the test page, mic plus transcripts plus timings
    WS   /voice/ws   raw PCM in both directions

The page is read from disk per request rather than mounted as static files, so
editing the HTML only needs a browser refresh, not a server restart.
"""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from starlette.responses import HTMLResponse

from app.channels.voice.session import VoiceConfigError, VoiceSession
from app.core.config import get_settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/voice", tags=["voice"])

_PAGE_PATH = Path(__file__).parent / "static" / "index.html"


@router.get("")
async def voice_test_page() -> HTMLResponse:
    return HTMLResponse(_PAGE_PATH.read_text(encoding="utf-8"))


@router.websocket("/ws")
async def voice_websocket(websocket: WebSocket) -> None:
    await websocket.accept()
    settings = get_settings()

    try:
        await VoiceSession(websocket, settings).run()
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


async def _close_with_error(websocket: WebSocket, message: str) -> None:
    try:
        await websocket.send_json({"type": "error", "error": message})
        await websocket.close()
    except Exception:
        # The socket is very often already gone by this point. Nothing to do,
        # and raising here would bury the original failure.
        logger.debug("Could not report the voice error to the browser", exc_info=True)
