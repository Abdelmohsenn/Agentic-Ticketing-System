"""One engine and session factory shared by every tool module.

Tools run outside a request, so nothing hands them a session. Each tool module
making its own engine would mean a second connection pool for the same
database, so they all import this one.
"""

from __future__ import annotations

from app.core.db import create_engine, create_session_factory

_engine = create_engine()
session_factory = create_session_factory(_engine)
