"""The app that serves every chat channel from one process.

    cd src && uv run uvicorn app.server:app --port 8000

One uvicorn, one port, both webhooks, so a single tunnel is enough:

    /webhooks/messenger   -> app.channels.messenger.router
    /webhooks/whatsapp    -> app.channels.whatsapp.routes

This is a composition root and nothing else. It knows which routers exist and
in which process the sweeper runs; it holds no channel logic of its own, and no
channel imports it. `app.web` (Messenger) and `app.channels.whatsapp.server`
(WhatsApp) stay exactly as they were and remain the way to run one channel on
its own in development.

The session summary sweeper starts with the app. That is deliberately a property
of THIS app and not of the channel ones: the sweeper claims nothing and does not
elect a leader, so two copies would summarise the same idle threads twice. One
app that mounts everything is a place where "exactly one" is a fact rather than
a convention. Do not also run `python -m app.summarizer.runner` alongside this.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.channels.messenger.router import router as messenger_router
from app.channels.whatsapp.routes import router as whatsapp_router
from app.summarizer.runner import sweeper_lifespan


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    async with sweeper_lifespan():
        yield


app = FastAPI(title="Agentic Ticketing System", lifespan=lifespan)
app.include_router(messenger_router)
app.include_router(whatsapp_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
