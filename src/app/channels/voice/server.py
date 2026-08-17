"""start the voice channel server, which is a FastAPI app that runs in its own process."""

from fastapi import FastAPI

from app.channels.voice.routes import router as voice_router

app = FastAPI(title="Agentic Ticketing System")
app.include_router(voice_router)
