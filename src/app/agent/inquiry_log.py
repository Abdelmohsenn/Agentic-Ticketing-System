"""Records the questions the bot answered, and the answers it gave.

An audit trail for IT support to review how well retrieval is doing: which
questions the knowledge base handles well, which it misses, and which keep
coming back. It feeds nothing at runtime, so nothing reads these rows to build
a reply.

**Only real inquiries are stored.** A turn reaches the table when the caller
classified it as one, and is dropped otherwise. "Hi", "thanks" and "ok" are not
questions, and a table people read by hand should not be mostly greetings. The
decision is not made here: every channel already knows, because the same
judgement decides whether it retrieves at all. This module only enforces it in
one place, so no channel can quietly start writing small talk.

That is why `is_inquiry` has no default. A channel that cannot classify its own
turn must say so with an explicit None, and a None writes nothing: an
unclassified turn is not evidence of a question, and guessing yes would put the
noise straight back. Rows already in the table with a NULL `is_inquiry` predate
this and are counted separately by `count_unclassified`.

`log_exchange` swallows everything. Logging is a side errand on the way to the
user, and a database that is down or slow must never turn a good answer into an
error. A lost audit row costs a line in a review spreadsheet; a lost answer
costs the user their question.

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
    is_inquiry: bool | None,
    channel: str | None = None,
    chunks_found: int | None = None,
    escalated: bool = False,
    tools_used: list[str] | None = None,
) -> None:
    """Write one Q&A pair, if it was a real question. Never raises.

    Silently does nothing when either side is empty. A turn with no question or
    no answer is an interruption or a dropped connection, and a half-empty row
    is noise in a table someone has to read.

    Silently does nothing when `is_inquiry` is not exactly True. That is the
    filter the whole table rests on, and it is deliberately strict: False is a
    greeting, None is a turn nobody classified, and neither is a question we can
    show anyone. `is not True` rather than `not is_inquiry`, so a caller that
    hands us something truthy but not boolean is dropped rather than trusted.

    `is_inquiry` is required. The rest is what the caller observed about its own
    turn and defaults to "unknown", but the one field that decides whether the
    row exists at all must be an explicit decision by the channel that ran the
    turn. A default would let a new channel log small talk by saying nothing.
    """
    question = (question or "").strip()
    answer = (answer or "").strip()
    if not question or not answer:
        return

    if is_inquiry is not True:
        # Not an error and not worth a log line. Most turns on a chat channel
        # are small talk, and warning about each one would bury the failures
        # this module actually needs to report.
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
