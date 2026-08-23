"""
server.py (whatsapp channel)

Standalone runnable FastAPI app exposing just the WhatsApp webhook, so
this channel can be run on its own without a project-wide app entrypoint.

Run it as:
    cd src && uv run uvicorn app.channels.whatsapp.server:app --reload --port 8000

Meta needs the /webhooks/whatsapp URL reachable over HTTPS from the
public internet (e.g. via ngrok in development).
"""

from fastapi import FastAPI

from app.channels.whatsapp.routes import router as whatsapp_router

app = FastAPI(title="WhatsApp Channel")
app.include_router(whatsapp_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}

