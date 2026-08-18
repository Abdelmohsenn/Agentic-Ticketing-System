"""Records every question the bot answered, and the answer it gave.

An audit trail for IT support to review how well retrieval is doing: which
questions the knowledge base handles well, which it misses, and which keep
coming back. It feeds nothing at runtime, so nothing reads these rows to build
a reply.

That is why `log_exchange` swallows everything. Logging is a side errand on the
way to the user, and a database that is down or slow must never turn a good
answer into an error. A lost audit row costs a line in a review spreadsheet; a
lost answer costs the user their question.

Every channel calls this: the web widget, WhatsApp and Messenger through
`ITI_Assistant.answer`, email through `answer_mail`, and voice from its own
agent. One flat log across all of them, keyed only by thread_id.
"""

from __future__ import annotations

import logging

from app.agent.tools._session import session_factory
from app.core.db import session_scope
from app.repositories import inquiries as inquiry_repo

logger = logging.getLogger(__name__)

# question and answer are Text columns, so Postgres imposes no ceiling. The cap
# is ours: a pasted CV or a runaway model answer would otherwise put tens of
# thousands of characters into a table meant to be read by a person. Truncation
# is marked so a reviewer can tell a cut-off answer from a genuinely terse one.
_MAX_CHARS = 8000
_TRUNCATED = "... [truncated]"


def _clip(text: str) -> str:
    if len(text) <= _MAX_CHARS:
        return text
    return text[: _MAX_CHARS - len(_TRUNCATED)] + _TRUNCATED


async def log_exchange(
    *,
    thread_id: str,
    question: str,
    answer: str,
    channel: str | None = None,
    is_inquiry: bool | None = None,
    chunks_found: int | None = None,
    escalated: bool = False,
    tools_used: list[str] | None = None,
) -> None:
    """Write one Q&A pair. Never raises, never blocks the reply.

    Silently does nothing when either side is empty. A turn with no question or
    no answer is a greeting, an interruption, or a dropped connection, and a
    half-empty row is noise in a table someone has to read.

    Everything after `answer` is what the caller observed about its own turn,
    and every one of it defaults to "unknown". That is what lets a channel adopt
    these one at a time: the voice agent has no RAG gate and passes none of
    them, and its rows say so rather than claiming a classification nobody made.
    """
    question = (question or "").strip()
    answer = (answer or "").strip()
    if not question or not answer:
        return

    try:
        async with session_scope(session_factory) as session:
            await inquiry_repo.log_inquiry(
                session,
                thread_id=thread_id,
                question=_clip(question),
                answer=_clip(answer),
                channel=channel,
                is_inquiry=is_inquiry,
                chunks_found=chunks_found,
                escalated=escalated,
                tools_used=tools_used,
            )
    except Exception:
        logger.exception("Could not log inquiry for thread %s", thread_id)
