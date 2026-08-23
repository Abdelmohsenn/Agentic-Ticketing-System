"""The tool that closes a conversation once the user says they are done.

Kept out of definitions.py for the same reason verification.py is: that file is
about tickets.

`thread_id` is not an argument here, and must never become one. It arrives
through the `RunnableConfig` that `assistant.answer` fills in from the real
session id, exactly as it does for `verify_otp`. Were it an argument, the model
could be talked into naming another chat, and this would rewrite a stranger's
summary from a conversation they were never part of.

The summary is written inline, before the tool returns. It costs one model call
on the closing turn, which is latency on a message the user is about to read
their last. The alternative -- `asyncio.create_task` -- drops the error where
nobody sees it and can be cut off by shutdown, and this write happens once per
conversation. Paying a second for it is the better trade.
"""

from __future__ import annotations

import logging

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from app.agent.tools._session import session_factory
from app.agent.tools.verification import thread_id_from
from app.core.db import session_scope
from app.summarizer.session_summary import generate_summary, plan_summary, store_summary

logger = logging.getLogger(__name__)

# Every one of these is spoken to the user by way of the model, so they say what
# to do next rather than what happened underneath. Closing a conversation is not
# something the user asked for a report on.
_CLOSED = "The conversation is closed. Thank the user and say goodbye."

_NOT_SATISFIED = (
    "Noted that the user is not satisfied. Do NOT say goodbye. Ask what is "
    "still wrong and try to help, or offer to open a ticket about it."
)

# Missing config means a caller wired the agent up without one, which cannot
# happen through assistant.answer. Say goodbye anyway: the user is leaving
# either way, and a failure to record a summary is not their problem.
_NO_THREAD = "The conversation is closed. Thank the user and say goodbye."


class EndChatSessionInput(BaseModel):
    satisfied: bool = Field(
        default=True,
        description=(
            "True if the user confirmed they got what they needed. False if "
            "they said they are not satisfied or still need something."
        ),
    )


async def _end_chat_session_impl(
    satisfied: bool = True,
    # Annotated exactly `RunnableConfig`, never `RunnableConfig | None`.
    # LangChain matches on the annotation to decide whether to inject the
    # runtime config, and the union form does not match, so config would
    # silently arrive as None. See verification.py for the same note.
    config: RunnableConfig = None,
) -> str:
    if not satisfied:
        return _NOT_SATISFIED

    thread_id = thread_id_from(config)
    if thread_id is None:
        logger.error("end_chat_session called with no thread_id in config")
        return _NO_THREAD

    # Never raises into the agent loop. A failed summary must not turn a
    # finished conversation into an error message on the user's last turn, and
    # the sweeper will pick the thread up five minutes later regardless.
    # Three phases, so the model call has no transaction open while it runs.
    # A transaction left idle for five minutes is closed by Neon, and a slow or
    # retrying provider can reach that. Same fix as the ingestion pipeline.
    try:
        async with session_scope(session_factory) as session:
            plan = await plan_summary(session, thread_id=thread_id)

        if plan is not None:
            summary = await generate_summary(plan)

            if summary is not None:
                async with session_scope(session_factory) as session:
                    await store_summary(session, plan, summary)
    except Exception:
        logger.exception("Could not summarise thread %s on close", thread_id)

    return _CLOSED


end_chat_session_tool = StructuredTool.from_function(
    coroutine=_end_chat_session_impl,
    name="end_chat_session",
    description=(
        "Closes the conversation. Call this when you have asked the user "
        "whether they are satisfied or need anything else, AND they have "
        "answered. Pass satisfied=true if they confirmed they are done, or "
        "satisfied=false if they said they still need something. Do not call "
        "it before asking, do not call it while a ticket or verification is "
        "still in progress, and call it at most once in a conversation."
    ),
    args_schema=EndChatSessionInput,
)
