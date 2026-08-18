"""Voice channel, Gemini Live API.

A spike, not production. It is a separate agent from ITI_Assistant on purpose:
one model, one tool, no OTP and no tickets, so the numbers it prints are about
voice plumbing and retrieval and nothing else.

Run it:

    uv run uvicorn app.web:app --reload
    open http://localhost:8000/voice

Nothing here is imported by the rest of the app, so a missing GEMINI_API_KEY
cannot break the text channels.
"""
