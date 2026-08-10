"""
server.py (whatsapp channel)

Standalone runnable FastAPI app exposing just the WhatsApp webhook, so
this channel can be run on its own without a project-wide app entrypoint.

Run it either as:
    cd src && uv run uvicorn app.channels.whatsapp.server:app --reload --port 8000
or:
    uv run python src/app/channels/whatsapp/server.py

Meta needs the /webhooks/whatsapp URL reachable over HTTPS from the
public internet (e.g. via ngrok in development).
"""

import sys
from pathlib import Path

# Ensures `import app...` resolves when this file is executed directly
# (python server.py) regardless of the current working directory. When
# uvicorn imports this module by dotted path instead, `src` must already
# be on sys.path (i.e. run uvicorn with cwd=src) -- that import happens
# before this line ever runs.
_SRC_DIR = Path(__file__).resolve().parents[3]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from fastapi import FastAPI

from app.channels.whatsapp.routes import router as whatsapp_router

app = FastAPI(title="WhatsApp Channel")
app.include_router(whatsapp_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
