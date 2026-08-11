from fastapi import FastAPI

from app.channels.messenger.router import router as messenger_router

app = FastAPI(title="Agentic Ticketing System")
app.include_router(messenger_router)
