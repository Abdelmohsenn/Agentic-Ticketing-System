"""Turns an ended conversation into a standing profile of its user.

Two things end a conversation. The user says they are satisfied, and the agent
calls `end_chat_session` (`app.agent.tools.session`); or they stop replying, and
the sweeper in `app.summarizer.runner` notices the silence. Both land here, so the
summary is written the same way whichever happened.

`inquiries` is the input, not the agent's memory. LangGraph's `MemorySaver` and
`ITI_Assistant._history` are both in-process and gone on restart, so the audit
log is the only durable record of what was said.

Only users we can name get a summary. `user_summaries` is keyed by national id,
so a thread has to be attributable to one before there is anywhere to write. A
thread where nobody ever gave a national ID on file is skipped, which is most of
them, and that is deliberate: a person who never identified themselves is stored
nowhere in this system.

Attribution is by existence in `users`, NOT by OTP. If someone typed a national
id and we hold a record for it, that is who this conversation was with, and we
write their summary — whether or not they went on to prove it with a code, and
for as long as the thread lives rather than for the OTP window. The OTP flow is
untouched by any of this and still guards every piece of ticket data.

The trade that buys: someone who types a stranger's national id has that
conversation folded into the stranger's profile. Nothing is disclosed by it —
a summary is only ever read by staff, never played back to a user, and it grants
no access to anything. It is a data quality risk, not a privacy one.

IDEMPOTENCY

There is no "summarised" flag anywhere, and none is needed. `updated_at` on the
summary row is the watermark: a thread is worth summarising only while it has
exchanges newer than it. Writing the summary moves the watermark past them, and
the thread goes quiet again. That survives a restart, and it is what stops the
sweeper redoing a thread the satisfaction tool has already handled.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.llm import get_llm
from app.agent.prompts.session_summary_loader import SESSION_SUMMARY_PROMPT
from app.agent.tools.normalizer import normalize_national_id
from app.core.config import get_settings
from app.models import InquiryTable
from app.repositories import inquiries as inquiry_repo
from app.repositories import user_summaries as summary_repo
from app.repositories import users as user_repo

logger = logging.getLogger(__name__)

# Fourteen digits, however the user spaced them. People paste "298 0101 1234567"
# and "29801011-234567" constantly, so a single separator between digits is
# allowed and stripped afterwards.
#
# The lookarounds matter: without them a 16-digit number would yield a 14-digit
# match inside itself, and we would attribute the conversation to whoever that
# happened to collide with.
_NATIONAL_ID_RE = re.compile(r"(?<!\d)(?:\d[\s-]?){13}\d(?!\d)")

# Arabic-Indic digits reach us verbatim from WhatsApp. Translating first means
# the pattern above only has to know about ASCII.
_ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

# Per side of one exchange, in the transcript. The audit log already clips at
# 8000, which is right for something a person reads one row at a time and wrong
# for fifty rows concatenated into a prompt.
_MAX_TURN_CHARS = 1500
_TRUNCATED = "... [truncated]"

# What the prompt returns when a conversation settled nothing. Written through
# would replace a good summary with a sentence about there being none.
_NOTHING = "NOTHING TO RECORD"

_NO_EXISTING_SUMMARY = "(none — this is their first ended conversation)"


def _clip(value: str) -> str:
    if len(value) <= _MAX_TURN_CHARS:
        return value
    return value[: _MAX_TURN_CHARS - len(_TRUNCATED)] + _TRUNCATED


def _build_transcript(rows: list[InquiryTable]) -> str:
    """Oldest first, so decisions read in the order they were made.

    `list_for_thread` hands back newest first, which is right for a review
    screen and backwards for anything trying to follow a conversation.
    """
    lines: list[str] = []
    for row in reversed(rows):
        lines.append(f"user: {_clip(row.question)}")
        lines.append(f"assistant: {_clip(row.answer)}")
    return "\n".join(lines)


def find_national_ids(text_value: str) -> list[str]:
    """Every 14-digit number in a message, in the order they appear."""
    if not text_value:
        return []
    translated = text_value.translate(_ARABIC_INDIC)
    return [normalize_national_id(m.group(0)) for m in _NATIONAL_ID_RE.finditer(translated)]


async def resolve_user(session: AsyncSession, rows: list[InquiryTable]) -> str | None:
    """Whose conversation this is, or None if nobody identifiable was in it.

    A national id counts when we hold a record for it, which is the same check
    `check_national_id` makes. No OTP is required: proving the id is what guards
    ticket data, and this writes a summary rather than handing anything back.

    Only what the USER typed is scanned. The assistant echoes ids into its own
    replies, and reading those would let a number we ourselves produced decide
    who a conversation belonged to.

    `rows` arrives newest first, so the most recently given id wins. Someone who
    mistyped and corrected themselves is attributed to the correction.
    """
    seen: list[str] = []
    for row in rows:
        for candidate in find_national_ids(row.question):
            if candidate not in seen:
                seen.append(candidate)

    for candidate in seen:
        if await user_repo.user_exists(session, candidate):
            return candidate

    return None


async def find_idle_threads(
    session: AsyncSession, *, idle_before: datetime, since: datetime
) -> list[str]:
    """Threads that went silent recently. Candidates, not decisions.

    Attribution cannot happen here. Whose thread this is now depends on a regex
    over its messages and a lookup in `users`, which is not SQL's job, so this
    finds threads that have merely gone quiet and `summarize_thread` throws out
    the anonymous ones and the ones with nothing new.

    That is what `since` is for. With the owner unknown at this stage there is no
    watermark to compare against in SQL, so without a lower bound this would
    return every thread that ever went idle -- including the thousands already
    summarised -- and each sweep would re-read all of them to reject nearly all.
    `since` bounds the work to threads that went quiet recently, which is exactly
    the set that can have anything new in it.

    The cost is a real one: a thread that goes idle while the worker is down for
    longer than the lookback is never summarised. That is why the window is set
    in hours and not minutes, and why the satisfaction path does not rely on
    this function at all.
    """
    last_asked = func.max(InquiryTable.asked_at)

    stmt = (
        select(InquiryTable.thread_id)
        .group_by(InquiryTable.thread_id)
        .having(last_asked < idle_before)
        .having(last_asked >= since)
        .order_by(last_asked)
    )

    return list((await session.execute(stmt)).scalars())


@dataclass(frozen=True)
class SummaryPlan:
    """Everything the model call needs, with no session attached to it.

    The point of this type is that it can be carried across a closed
    transaction. `plan_summary` fills it from the database, `generate_summary`
    turns it into text with nothing held open, and `store_summary` writes the
    result in a fresh transaction. See the note on `summarize_thread`.
    """

    thread_id: str
    national_id: str
    prompt: str
    new_count: int
    total_count: int


async def plan_summary(
    session: AsyncSession, *, thread_id: str, national_id: str | None = None
) -> SummaryPlan | None:
    """Read half. Returns None when this thread is not worth a model call.

    Reads only, so its transaction is short. The ordinary outcomes are an
    unattributable thread and one with too little new said on it.

    `national_id` is for a channel that already knows, and today that means
    voice. `resolve_user` below works by finding a 14-digit number in what the
    user typed, and on a phone call nobody says their national ID out loud:
    they are identified by the number they rang from, before a word is spoken.
    So every voice call was silently unattributable and none was ever
    summarised. Passing the id in is the whole fix.

    It is not a way round any check. The caller supplies an id it resolved from
    ITI's own records, and a summary grants no access to anything -- see the
    note at the top of this module on attribution being by existence in `users`
    rather than by OTP. An id with no `users` row still fails, in
    `save_summary`, where it belongs.
    """
    settings = get_settings()

    rows = await inquiry_repo.list_for_thread(
        session, thread_id, limit=settings.session_summary_max_turns
    )
    if not rows:
        return None

    if national_id is None:
        national_id = await resolve_user(session, rows)
    if national_id is None:
        logger.debug("Thread %s names no user on file; nothing to summarise", thread_id)
        return None

    existing = await summary_repo.get_summary(session, national_id)

    # Only the new exchanges decide whether this is worth doing...
    watermark = existing.updated_at if existing else None
    new_rows = [r for r in rows if watermark is None or r.asked_at > watermark]
    if len(new_rows) < settings.session_summary_min_new:
        logger.debug(
            "Thread %s has %d new exchange(s), below the minimum of %d",
            thread_id,
            len(new_rows),
            settings.session_summary_min_new,
        )
        return None

    # ...but the whole window is what the model sees. A user talking on two
    # channels at once can leave rows on this thread older than a watermark set
    # by the other one, and those exchanges are still part of this conversation.
    # The prompt is told the existing summary may already cover some of it.
    return SummaryPlan(
        thread_id=thread_id,
        national_id=national_id,
        prompt=SESSION_SUMMARY_PROMPT.format(
            existing_summary=existing.summary if existing else _NO_EXISTING_SUMMARY,
            transcript=_build_transcript(rows),
            max_chars=settings.session_summary_max_chars,
        ),
        new_count=len(new_rows),
        total_count=len(rows),
    )


async def generate_summary(plan: SummaryPlan) -> str | None:
    """Model half. No session, and it must be called with none open.

    Returns None when the conversation settled nothing worth recording.
    """
    settings = get_settings()

    llm = get_llm(settings.summary_model_name or settings.llm_model)
    response = await llm.ainvoke([("user", plan.prompt)])
    summary = (response.content or "").strip()

    if not summary or summary.upper().startswith(_NOTHING):
        logger.info("Thread %s settled nothing worth recording", plan.thread_id)
        return None

    # The ceiling is the prompt's job; this is the backstop. A model that
    # ignores it would otherwise grow the row a little more on every single
    # conversation, and nothing downstream would notice until a profile was
    # costing more to read than the transcript it stands in for.
    #
    # Logged rather than trimmed silently, because a model that keeps
    # overrunning means the prompt needs work, not a bigger knife.
    if len(summary) > settings.session_summary_max_chars:
        logger.warning(
            "Summary for %s came back at %d chars, over the %d limit; trimming",
            plan.national_id,
            len(summary),
            settings.session_summary_max_chars,
        )
        # On a line boundary, so the stored text does not end mid-word.
        summary = summary[: settings.session_summary_max_chars].rsplit("\n", 1)[0].rstrip()

    return summary


async def store_summary(session: AsyncSession, plan: SummaryPlan, summary: str) -> None:
    """Write half. The caller owns the transaction, same as the repositories."""
    await summary_repo.save_summary(session, national_id=plan.national_id, summary=summary)
    logger.info(
        "Summarised thread %s for user %s (%d new of %d exchange(s), %d chars)",
        plan.thread_id,
        plan.national_id,
        plan.new_count,
        plan.total_count,
        len(summary),
    )


async def summarize_thread(session: AsyncSession, *, thread_id: str) -> bool:
    """Rewrite the standing summary of whoever owns this thread.

    Returns False when nothing was written, which is the ordinary outcome: an
    unverified thread, or one with too little new to be worth a model call.

    The caller owns the transaction, same as the repositories. That means the
    model call happens **inside** it, which is fine in a test and wrong against
    Neon: a transaction left idle for five minutes is closed by the server, and
    a slow or retrying provider can reach that. Callers in `src/` use the three
    parts separately so the model call has nothing open. See
    `app.agent.tools.session` and `app.summarizer.runner`.
    """
    plan = await plan_summary(session, thread_id=thread_id)
    if plan is None:
        return False

    summary = await generate_summary(plan)
    if summary is None:
        return False

    await store_summary(session, plan, summary)
    return True
