"""
server.py (whatsapp channel)

Standalone runnable FastAPI app exposing just the WhatsApp webhook, so
this channel can be run on its own without a project-wide app entrypoint.

Run it as:
    cd src && uv run uvicorn app.channels.whatsapp.server:app --reload --port 8000

Meta needs the /webhooks/whatsapp URL reachable over HTTPS from the
public internet (e.g. via ngrok in development).
"""

import logging

from fastapi import FastAPI

from app.channels.whatsapp.routes import router as whatsapp_router

# Without this the app's own logger.info calls go nowhere: uvicorn configures
# its own access log and leaves the root logger untouched, so every
# logging.getLogger(__name__) in app.* is silently dropped at WARNING.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

app = FastAPI(title="WhatsApp Channel")
app.include_router(whatsapp_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

