"""Voice channel, Gemini Live API.

A separate agent from ITI_Assistant on purpose, with its own small tool set:
search the knowledge base, open a ticket, check whether that ticket is real,
read the caller's own tickets back to them, hand the call to a human.

Identity works differently here. There is no code to send and no code path for
one: the number the call arrived on is the proof, the same way a sender address
is the proof on email. Nothing in this package should ever teach the model that
codes exist, not even to forbid them, because a concept introduced by negation
is still a concept introduced.

That proof is what lets this channel both open tickets and read them. It is
checked in Python by `_identity_proven`, the same function the text channels
use, and never inferred from anything said on the call.

Run it:

    uv run uvicorn app.channels.voice.server:app --app-dir src --reload --port 8002
    open http://localhost:8002/voice

Nothing here is imported by the rest of the app, so a missing GEMINI_API_KEY
cannot break the text channels.
"""
