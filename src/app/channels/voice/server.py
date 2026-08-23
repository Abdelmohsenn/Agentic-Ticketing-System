"""
server.py (voice channel)

Standalone runnable FastAPI app exposing just the voice routes, so this channel
can be run on its own.

Run it as:
    cd src && uv run uvicorn app.channels.voice.server:app --reload --port 8002

One port per channel so they can all run at once: whatsapp 8000, messenger
8001, voice 8002, admin panel 8050.
"""

from fastapi import FastAPI

from app.channels.voice.routes import router as voice_router

app = FastAPI(title="Voice Channel")
app.include_router(voice_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

