"""
server.py (messenger channel)

Standalone runnable FastAPI app exposing just the Messenger webhook, so this
channel can be run on its own without a project-wide app entrypoint.

Run it as:
    cd src && uv run uvicorn app.channels.messenger.server:app --reload --port 8001

Meta needs the /webhooks/messenger URL reachable over HTTPS from the public
internet (e.g. via cloudflared or ngrok in development).

One port per channel so they can all run at once: whatsapp 8000, messenger
8001, voice 8002, admin panel 8050.
"""

from fastapi import FastAPI

from app.channels.messenger.router import router as messenger_router

app = FastAPI(title="Messenger Channel")
app.include_router(messenger_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

