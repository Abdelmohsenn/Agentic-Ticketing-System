"""
server.py (messenger channel)

Standalone runnable FastAPI app exposing just the Messenger webhook, so this
channel can be run on its own without a project-wide app entrypoint.

Run it either as:
    cd src && uv run uvicorn app.channels.messenger.server:app --reload --port 8010
or:
    uv run python src/app/channels/messenger/server.py

Meta needs the /webhooks/messenger URL reachable over HTTPS from the public
internet (e.g. via cloudflared or ngrok in development).

Port 8010, not 8000: WhatsApp's server already claims 8000, and the two are
webhooks for different Meta products that can legitimately run side by side.
"""

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[3]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from fastapi import FastAPI

from app.channels.messenger.router import router as messenger_router

app = FastAPI(title="Messenger Channel")
app.include_router(messenger_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8010)
