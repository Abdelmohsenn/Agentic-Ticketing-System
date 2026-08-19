"""Records what the bot was asked, and what it did about it.

An audit trail for IT support to review how well retrieval is doing: which
questions the knowledge base handles well, which it misses, and which keep
coming back. It feeds nothing at runtime, so nothing reads these rows to build
a reply. `app.summarizer` does read them afterwards, which is why the storage
rule below is wider than "was this a knowledge base question".

Every turn is accounted for. Not every turn is stored.

**Stored, with the full question and answer, in `inquiries`:**

* turns that needed the knowledge base -- the audit log's whole point
* turns that ran a tool. A national ID, a phone number, "yes open the ticket".
  None of these is a question and all of them are the ticket flow, which is the
  part IT support most wants to read back. `app.summarizer.session_summary`
  also digs the national ID out of exactly these rows to decide whose profile a
  conversation belongs to, so dropping them would quietly stop every summary
  from ever being written.

**Counted only, as a number in `smalltalk_counts`:**

* everything else. "hi", "thanks", "ok", "bye". A turn that neither searched
  nor touched a tool carries nothing anyone will read back, and hundreds of
  them would make `inquiries` unreadable by hand and pad the summarizer's
  transcript with noise. The count is kept because the analytics page is asked
  how many messages arrived in total, and a number nothing stores cannot be
  recovered later.

So `is_inquiry` on the row means one narrow thing -- did this turn need the
knowledge base -- and is NOT what decides whether the row exists. Those were the
same question once, and conflating them is what made the analytics page report
"0 were small talk" on every window it has ever drawn.

`is_inquiry` still has no default. A channel that cannot classify its own turn
must say so with an explicit None. It no longer costs that turn its row, since
a tool call is enough on its own, but it does cost it a place on either side of
the inquiry count, which is honest: nothing measured it.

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
from app.repositories import smalltalk as smalltalk_repo

logger = logging.getLogger(__name__)

# question and answer are Text columns, so Postgres imposes no ceiling. The cap
# is ours: a pasted CV or a runaway model answer would otherwise put tens of
# thousands of characters into a table meant to be read by a person. Truncation
# is marked so a reviewer can tell a cut-off answer from a genuinely terse one.
_MAX_CHARS = 8000
_TRUNCATED = "... [truncated]"

# Tools that do not make a turn worth storing. Both of these are the user saying
# goodbye politely, which is the exact small talk this module exists to keep out
# of the table -- the tool call is how "that's all, thanks" reaches us, not
# evidence that anything happened. Every other tool means the ticket flow ran.
#
# Both channels' names live here rather than one in each channel, because this
# is the module that owns the decision. A channel keeping its own list is how
# one of them quietly starts writing greetings again.
_CLOSING_TOOLS = frozenset({"end_chat_session", "end_call"})


def _clip(text: str) -> str:
    if len(text) <= _MAX_CHARS:
        return text
    return text[: _MAX_CHARS - len(_TRUNCATED)] + _TRUNCATED


def _carries_data(*, is_inquiry: bool | None, tools_used: list[str] | None) -> bool:
    """Is there anything in this turn worth keeping the words of?

    `is True` rather than a truthiness test, so a caller handing us `1` or a
    non-empty string is treated as not having classified anything. That is a bug
    in the caller, and inferring a yes from it would put a non-boolean into an
    indexed boolean column.
    """
    if is_inquiry is True:
        return True
    return bool(set(tools_used or ()) - _CLOSING_TOOLS)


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
    """Account for one turn: store it, or just count it. Never raises.

    Silently does nothing at all when either side is empty. A turn with no
    question or no answer is an interruption or a dropped connection. It is not
    a greeting either, so it is not counted as one: nothing was said, and a
    half-empty row is noise in a table someone has to read.

    Otherwise exactly one of two things happens. A turn that carries data gets a
    full row in `inquiries`; a turn that does not adds one to today's tally in
    `smalltalk_counts`. Both go through the same session, so a failure of either
    is swallowed the same way.
    """
    question = (question or "").strip()
    answer = (answer or "").strip()
    if not question or not answer:
        return

    # Normalised before it can reach the row. Only a real boolean is a
    # classification; anything else is recorded as "nobody decided".
    classified = is_inquiry if isinstance(is_inquiry, bool) else None

    try:
        async with session_scope(session_factory) as session:
            if _carries_data(is_inquiry=classified, tools_used=tools_used):
                await inquiry_repo.log_inquiry(
                    session,
                    thread_id=thread_id,
                    question=_clip(question),
                    answer=_clip(answer),
                    channel=channel,
                    is_inquiry=classified,
                    chunks_found=chunks_found,
                    escalated=escalated,
                    tools_used=tools_used,
                )
            else:
                # No thread_id and no text. A greeting is indistinguishable from
                # every other greeting, so there is nothing here to attribute to
                # a conversation even if we wanted to.
                await smalltalk_repo.bump(session, channel=channel)
    except Exception:
        logger.exception("Could not log turn for thread %s", thread_id)
