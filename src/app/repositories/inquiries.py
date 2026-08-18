"""Inquiry repository.

One row per question the bot answered. This is an audit log for IT support to
review how well retrieval is doing, not part of any live flow, so nothing here
reads a single row by id.

There is no foreign key to check, so no savepoint and no domain errors: the only
way a write here fails is a genuinely broken database, and that should reach the
caller as-is rather than be dressed up.

Same contract as the other repositories: session first, flush never commit.
"""

from __future__ import annotations

from sqlalchemy import select

from app.models import InquiryTable

# Newest first. asked_at defaults to now(), and in Postgres now() is the time
# the *transaction* started, so two rows written in one transaction share a
# timestamp. inquiry_id is a random UUID and cannot break that tie, so equal
# timestamps come back in arbitrary order. It only matters for rows written
# together, which the logging path never does.
_NEWEST_FIRST = InquiryTable.asked_at.desc()


async def log_inquiry(
    session,
    *,
    thread_id: str,
    question: str,
    answer: str,
) -> InquiryTable:
    """Record one question and the answer we gave for it."""
    row = InquiryTable(thread_id=thread_id, question=question, answer=answer)
    session.add(row)
    await session.flush()
    return row


async def list_for_thread(session, thread_id: str, *, limit: int = 100) -> list[InquiryTable]:
    """Every exchange in one conversation, newest first."""
    stmt = (
        select(InquiryTable)
        .where(InquiryTable.thread_id == thread_id)
        .order_by(_NEWEST_FIRST)
        .limit(limit)
    )
    return list((await session.execute(stmt)).scalars())


async def list_recent(session, *, limit: int = 100, offset: int = 0) -> list[InquiryTable]:
    """The latest exchanges across every conversation, for the review screen."""
    stmt = select(InquiryTable).order_by(_NEWEST_FIRST).limit(limit).offset(offset)
    return list((await session.execute(stmt)).scalars())
