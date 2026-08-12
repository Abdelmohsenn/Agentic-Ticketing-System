"""Identity verification tools: ask for a code, then check it.

Kept out of definitions.py so that file stays about tickets.

The important detail is `thread_id`. It is never a tool argument. It arrives
through the LangChain `RunnableConfig`, which `assistant.answer` fills in from
the real session id, so the model never sees it and cannot invent one. If it
were an argument, anyone could say "I already verified in thread X" and the
model would happily pass that along.

When the config is missing we refuse. Failing closed matters more here than
being helpful.
"""

from __future__ import annotations

import logging
import re
from contextlib import asynccontextmanager

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, field_validator

from app.agent.tools._session import session_factory
from app.agent.tools.normalizer import normalize_email, normalize_national_id
from app.auth import otp_service
from app.core.db import session_scope

logger = logging.getLogger(__name__)

# Returned when the runtime gave us no thread id. Should not happen through
# assistant.answer, so it means a caller wired the agent up without a config.
_NO_THREAD = (
    "Identity verification is unavailable in this conversation. "
    "Tell the user you cannot verify them right now, and do not reveal any "
    "personal or ticket information."
)


@asynccontextmanager
async def _open_session():
    """A committing session. One patch point, which is what the tests swap."""
    async with session_scope(session_factory) as session:
        yield session


def thread_id_from(config: RunnableConfig | None) -> str | None:
    """Pull the conversation id out of the runtime config.

    Returns None rather than a default, so a caller that forgot the config gets
    a refusal instead of quietly sharing one verification across every chat.
    """
    if not config:
        return None

    configurable = config.get("configurable") or {}
    thread_id = configurable.get("thread_id")
    if thread_id is None or str(thread_id).strip() == "":
        return None

    return str(thread_id)


# ----------------------------------------------------------------------
# Tool inputs
# ----------------------------------------------------------------------


class RequestOtpInput(BaseModel):
    national_id: str = Field(description="The user's 14-digit national ID.")
    email: str = Field(
        description=(
            "The email address the user says is on their ITI record. Ask the "
            "user for it. Never guess it and never take it from earlier context."
        )
    )

    @field_validator("national_id", mode="before")
    @classmethod
    def _normalize_national_id(cls, v):
        return normalize_national_id(v) if isinstance(v, str) else v

    @field_validator("email", mode="before")
    @classmethod
    def _normalize_email(cls, v):
        return normalize_email(v) if isinstance(v, str) else v


class VerifyOtpInput(BaseModel):
    national_id: str = Field(description="The user's 14-digit national ID.")
    code: str = Field(description="The code the user pasted from their email.")

    @field_validator("national_id", mode="before")
    @classmethod
    def _normalize_national_id(cls, v):
        return normalize_national_id(v) if isinstance(v, str) else v

    @field_validator("code", mode="before")
    @classmethod
    def _digits_only(cls, v):
        # People paste "482 913" or "482-913" straight out of the email.
        return re.sub(r"\D", "", v) if isinstance(v, str) else v


# ----------------------------------------------------------------------
# Implementations
# ----------------------------------------------------------------------


async def _request_otp_impl(national_id: str, email: str) -> str:
    """Mail a code, if the email matches the record.

    No thread id needed: sending a code proves nothing on its own. Only
    verifying grants access, and that is where the thread matters.
    """
    async with _open_session() as session:
        result = await otp_service.request_otp(
            session, national_id=national_id, claimed_email=email
        )

    logger.info("request_otp outcome=%s", result.outcome.value)
    return result.message


async def _verify_otp_impl(
    national_id: str,
    code: str,
    # Must be annotated exactly `RunnableConfig`. LangChain matches the
    # annotation to decide whether to inject the runtime config, and
    # `RunnableConfig | None` does not match, so config silently arrives as
    # None and every call fails closed. The `= None` default is fine and keeps
    # direct calls working. See test_config_injection_reaches_the_tools.
    config: RunnableConfig = None,
) -> str:
    thread_id = thread_id_from(config)
    if thread_id is None:
        logger.error("verify_otp called with no thread_id in config")
        return _NO_THREAD

    async with _open_session() as session:
        result = await otp_service.verify_otp(
            session, thread_id=thread_id, national_id=national_id, code=code
        )

    logger.info("verify_otp outcome=%s", result.outcome.value)
    return result.message


# ----------------------------------------------------------------------
# Tools
# ----------------------------------------------------------------------

request_otp_tool = StructuredTool.from_function(
    coroutine=_request_otp_impl,
    name="request_otp",
    description=(
        "Sends a one-time verification code to the email on the user's ITI "
        "record. Call this when a user wants to see their own tickets or any "
        "other personal data and is not verified yet. You must ask the user "
        "for both their national ID and their email address first. Do not "
        "invent the email. Report back exactly what this tool returns."
    ),
    args_schema=RequestOtpInput,
)

verify_otp_tool = StructuredTool.from_function(
    coroutine=_verify_otp_impl,
    name="verify_otp",
    description=(
        "Checks the one-time code the user pasted from their email. Call this "
        "as soon as the user sends a code. If it is correct the conversation "
        "becomes verified and ticket tools will start working. Report back "
        "exactly what this tool returns, including any message about the code "
        "being wrong, expired, or cancelled."
    ),
    args_schema=VerifyOtpInput,
)
