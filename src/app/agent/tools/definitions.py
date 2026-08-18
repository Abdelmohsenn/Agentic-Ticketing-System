"""
tools/nitions.py

Tool nitions for the ITI Assistant agent.

These tools interact directly with the Zoho Desk API via the ticketing module's
adapter. Tickets are also persisted to the local database for quick lookups
and offline access.

Field names used in the tool schema (contact_name, program_name,
classification, etc.) match the TicketRequest dataclass in the ticketing
module.
"""

from __future__ import annotations

import logging
import re
from enum import Enum

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, field_validator

from app.agent.tools._session import session_factory as _session_factory
from app.agent.tools.normalizer import (
    normalize_classification,
    normalize_email,
    normalize_national_id,
    normalize_phone,
    normalize_program_name,
)
from app.agent.tools.verification import (
    request_otp_tool,
    thread_id_from,
    verify_otp_tool,
)
from app.auth import otp_service
from app.repositories import tickets as ticket_repo
from app.repositories import users as user_repo
from app.ticketing import TicketRequest, ZohoAdapterError, get_zoho_desk_adapter

logger = logging.getLogger(__name__)

# What the model is told when the chat has not passed an OTP. Phrased as an
# instruction because the model reads it as a tool result and decides what to
# say next; "no tickets found" would read as an answer and get relayed as one.
_NOT_VERIFIED = (
    "REFUSED: this conversation is not verified for national ID {national_id}. "
    "Nothing was read or created. Do not state, guess, or imply anything about "
    "this person's tickets. Tell the user their identity must be verified "
    "first, then call request_otp with their national ID. Do NOT ask them for "
    "an email address, request_otp uses the one already on their record."
)


# ----------------------------------------------------------------------
# Pydantic models for tool input validation
# ----------------------------------------------------------------------


class ProgramName(str, Enum):
    HACKATHON = "Hackathon"
    INTENSIVE_CODE_CAMP = "Intensive Code Camp"
    EGYPT_MAKES_ELECTRONICS = "Egypt Makes Electronics"
    NINE_MONTH = "9-month"
    MAHARA_TECH = "Mahara Tech"
    SUMMER_TRAINING = "Summer Training"
    EME_UNDERGRADUATES = "Egypt Makes Electronics (Undergraduates)"
    BUSINESS_DEPARTMENT = "Business Department"
    OTHERS = "Others"


class Classification(str, Enum):
    LOGIN_ISSUES = "Login Issues"
    DUPLICATE_ID = "Duplicate ID"
    EXAM_ISSUES = "Exam Issues"
    GRIEVANCES = "تظلمات"
    HACKATHON_ISSUES = "Hackathon Issues"
    FORGET_PASSWORD = "Forget Password"
    VERIFICATION_PROBLEM = "Verification Problem"
    CHANGE_TRACK = "Change Track"
    DELETING_TRACK = "Deleting Track"
    TRACK_AVAILABILITY = "Track Availability"
    CHANGE_SPECIALIZATION = "Change Specialization"
    UPDATE_DATA = "Update Data"
    WAITING_EDUCATION_DATA = "Waiting Education Data"
    EXAM_POSTPONEMENT = "Exam Postponement"
    INTERVIEW_POSTPONEMENT = "Interview Postponement"
    CERTIFICATE_REQUEST = "Certificate Request"
    SUBMIT_ISSUES = "Submit Issues"
    RESULT_ISSUES = "Result Issues"
    WAITING_FOR_INTERVIEW_RESULT = "Waiting For Interview Result"
    UNKNOWN_MILITARY_STATUS = "Unknown Military Status"
    OTHERS = "Others"


class Channel(str, Enum):
    WEB = "web"
    WHATSAPP = "whatsapp"
    MESSENGER = "messenger"
    EMAIL = "email"


class TicketStatus(str, Enum):
    OPEN = "Open"
    CLOSED = "Closed"
    ON_HOLD = "On Hold"
    ESCALATED = "Escalated"


class GetUserByEmailInput(BaseModel):
    email: str = Field(description="The email address of the user to look up.")

class CreateTicketInput(BaseModel):
    contact_name: str = Field(description="Full name of the applicant.")
    email: str = Field(description="Applicant's email address.")
    phone: str = Field(description="Applicant's phone number.")
    subject: str = Field(description="Short summary of the issue, a few words.")
    description: str = Field(description="The full issue, in the applicant's own words.")
    program_name: ProgramName = Field(description="Which ITI program this relates to.")
    classification: Classification = Field(
        description="The ticket category, matching ITI's exact classification list."
    )
    # Required, not optional. The verification gate is keyed on this id, so an
    # optional one could be omitted to skip the gate entirely.
    personal_id: str = Field(description="Applicant's national/personal ID (14 digits).")
    channel: Channel = Field(default=Channel.WEB, description="Source channel of the ticket.")

    # Near-miss enum values ("Intensive code camp", "مشكلة في الامتحان") would
    # otherwise fail validation and, on providers that check tool arguments
    # server-side, take down the whole request. Normalize before Pydantic's
    # own enum coercion runs.
    @field_validator("program_name", mode="before")
    @classmethod
    def _normalize_program(cls, v):
        if isinstance(v, str):
            return normalize_program_name(v, ProgramName) or v
        return v

    @field_validator("classification", mode="before")
    @classmethod
    def _normalize_classification(cls, v):
        if isinstance(v, str):
            return normalize_classification(v, Classification) or v
        return v

    @field_validator("email", mode="before")
    @classmethod
    def _normalize_email(cls, v):
        return normalize_email(v) if isinstance(v, str) else v

    @field_validator("phone", mode="before")
    @classmethod
    def _normalize_phone(cls, v):
        return normalize_phone(v) if isinstance(v, str) else v

    @field_validator("personal_id", mode="before")
    @classmethod
    def _normalize_personal_id(cls, v):
        return normalize_national_id(v) if isinstance(v, str) else v


class GetTicketFromZohoInput(BaseModel):
    ticket_id: str = Field(description="The Zoho Desk ticket ID to look up.")


class GetTicketsFromDbInput(BaseModel):
    national_id: str = Field(description="The user's 14-digit national ID.")
    status: TicketStatus | None = Field(
        default=None, description="Optional filter by ticket status."
    )
    # Typed as str|int because some providers (Groq) validate tool arguments
    # against this schema and reject the call outright when the model emits
    # "10" instead of 10. Accepting both and coercing keeps a formatting slip
    # from failing the whole request.
    limit: int | str = Field(
        default=10, description="Maximum number of tickets to return (default 10)."
    )

    @field_validator("limit", mode="before")
    @classmethod
    def _coerce_limit(cls, v):
        if isinstance(v, str):
            try:
                return int(v.strip())
            except ValueError:
                return 10
        return v

    @field_validator("national_id", mode="before")
    @classmethod
    def _normalize_national_id(cls, v):
        return normalize_national_id(v) if isinstance(v, str) else v


# ----------------------------------------------------------------------
# Handlers — execute tool calls via the Zoho adapter.
# Each handler takes validated Pydantic input and returns a string result.
# ----------------------------------------------------------------------


class ToolExecutionError(Exception):
    """Raised when a tool call fails to execute."""


# Checked by the programmatic handlers below. The StructuredTool path does not
# need this: pydantic already rejects a missing field before the call is made.
_REQUIRED_TICKET_FIELDS = (
    "contact_name",
    "email",
    "phone",
    "subject",
    "description",
    "program_name",
    "classification",
    "personal_id",
)


# ----------------------------------------------------------------------
# Placeholder guard

_PLACEHOLDER_VALUES = {
    "n/a",
    "na",
    "none",
    "null",
    "nil",
    "unknown",
    "not provided",
    "not specified",
    "not given",
    "missing",
    "tbd",
    "todo",
    "string",
    "example",
    "test",
    "-",
    "--",
    "...",
    "user@example.com",
    "example@example.com",
    "test@test.com",
    "email@example.com",
    "john.doe@example.com",
    "john doe",
    "jane doe",
    "full name",
    "your name",
}

# Catches the "user's email" / "the applicant's phone number" family, where
# the model echoes the field's own description back as its value.
_PLACEHOLDER_PATTERN = re.compile(
    r"^(the\s+)?(user|applicant|customer|client)('s|s'|s)?\s+"
    r"(full\s+|first\s+|last\s+)?"
    r"(name|email|e-mail|phone|number|phone\s+number|national\s+id|"
    r"id|personal\s+id|program|program\s+name)$",
    re.IGNORECASE,
)

# Bare field labels used as the value, e.g. "program name", "national id".
_FIELD_LABEL_VALUES = {
    "name",
    "contact name",
    "full name",
    "email",
    "email address",
    "phone",
    "phone number",
    "national id",
    "personal id",
    "id",
    "program",
    "program name",
    "subject",
    "description",
}


def _is_placeholder(value: str | None) -> bool:
    """True when the value is empty, a known filler, or an echoed field label."""
    if value is None:
        return True

    v = value.strip()
    if not v:
        return True

    lowered = v.lower().rstrip(".")
    if lowered in _PLACEHOLDER_VALUES or lowered in _FIELD_LABEL_VALUES:
        return True
    if _PLACEHOLDER_PATTERN.match(lowered):
        return True

    # Repeated-digit filler: 0000000000, 11111111111111, etc.
    digits = re.sub(r"\D", "", v)
    if len(digits) >= 6 and len(set(digits)) == 1:
        return True

    return False


_EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[a-zA-Z]{2,}$")


def _validate_ticket_input(
    contact_name: str,
    email: str,
    phone: str,
    description: str,
    personal_id: str | None,
) -> list[str]:
    """Returns a list of field names the model did not genuinely collect."""
    problems: list[str] = []

    for field, value in (
        ("contact_name", contact_name),
        ("email", email),
        ("phone", phone),
        ("description", description),
        ("personal_id", personal_id),
    ):
        if _is_placeholder(value):
            problems.append(field)

    if "email" not in problems and not _EMAIL_PATTERN.match(email.strip()):
        problems.append("email")

    return problems

async def _get_user_by_email_impl(email: str) -> str:
    """Retrieves user details by email address."""
    async with _session_factory() as session:
        user = await user_repo.get_user_by_email(session, email)
        if user is None:
            return f"No user found for email {email}."
        return str(user.model_dump())

async def _create_ticket_impl(
    contact_name: str,
    email: str,
    phone: str,
    subject: str,
    description: str,
    program_name: ProgramName,
    classification: Classification,
    personal_id: str,
    channel: Channel = Channel.WEB,
    # Injected by LangChain. Must be annotated exactly `RunnableConfig`.
    config: RunnableConfig = None,
) -> str:
    """
    Creates a ticket in Zoho Desk and saves it to the local database.

    Refuses unless this conversation has verified the national id being used.
    Opening a ticket in someone else's name is as damaging as reading their
    tickets, so it sits behind the same gate.
    """
    missing = _validate_ticket_input(
        contact_name=contact_name,
        email=email,
        phone=phone,
        description=description,
        personal_id=personal_id,
    )
    if missing:
        logger.warning("Blocked create_ticket with fabricated fields: %s", missing)
        return (
            "TICKET NOT CREATED. These fields were not supplied by the user: "
            f"{', '.join(missing)}. Do not guess or invent them. Ask the user "
            "for these values in your reply, send that message, and wait for "
            "their answer before calling this tool again."
        )

    thread_id = thread_id_from(config)
    if thread_id is None:
        logger.error("create_ticket called with no thread_id in config")
        return _NOT_VERIFIED.format(national_id=personal_id)

    async with _session_factory() as session:
        if not await otp_service.is_verified(session, thread_id=thread_id, national_id=personal_id):
            logger.info("create_ticket refused, chat not verified")
            return _NOT_VERIFIED.format(national_id=personal_id)

    try:
        ticket_request = TicketRequest(
            contact_name=contact_name,
            email=email,
            phone=phone,
            subject=subject,
            description=description,
            program_name=program_name.value,
            classification=classification.value,
            personal_id=personal_id,
            channel=channel.value,
        )

        adapter = get_zoho_desk_adapter()

        async with _session_factory() as session:
            result = await adapter.create_ticket(ticket_request, session=session)
            await session.commit()

        logger.info(
            "Ticket created: %s (subject: %s)",
            result.get("id") or result.get("ticketNumber"),
            ticket_request.subject,
        )

        ticket_id = result.get("id") or result.get("ticketNumber")
        ticket_number = result.get("ticketNumber")
        status = result.get("status", "Open")

        return f"Ticket created successfully. Ticket ID: {ticket_id}, Ticket Number: {ticket_number}, Status: {status}"

    except ZohoAdapterError as e:
        logger.error("Ticket creation failed: %s", e)
        return f"Failed to create ticket: {e}"
    except Exception as e:
        logger.error("Unexpected error creating ticket: %s", e, exc_info=True)
        return f"Failed to create ticket: {e}"


async def _get_ticket_from_zoho_impl(ticket_id: str) -> str:
    """
    Retrieves a ticket from Zoho Desk (with local database fallback).
    """
    try:
        adapter = get_zoho_desk_adapter()

        async with _session_factory() as session:
            result = await adapter.get_ticket(ticket_id, session=session)

        tid = result.get("id") or result.get("ticket_id")
        ticket_number = result.get("ticketNumber")
        subject = result.get("subject")
        status = result.get("status")
        desc = result.get("description") or result.get("content")
        created = result.get("createdTime") or result.get("opened_at")
        resolution = result.get("resolution")

        lines = [
            "Ticket found:",
            f"  ID: {tid}",
            f"  Number: {ticket_number}",
            f"  Subject: {subject}",
            f"  Status: {status}",
            f"  Description: {desc}",
            f"  Created: {created}",
        ]
        if resolution:
            lines.append(f"  Resolution: {resolution}")
        else:
            lines.append("  Resolution: No resolution yet.")

        return "\n".join(lines)

    except ZohoAdapterError as e:
        logger.error("Ticket retrieval failed for %s: %s", ticket_id, e)
        return f"Failed to retrieve ticket: {e}"


async def _get_tickets_from_db_impl(
    national_id: str,
    status: TicketStatus | None = None,
    limit: int | str = 10,
    # Must be annotated exactly `RunnableConfig`. LangChain matches the
    # annotation to decide whether to inject the runtime config;
    # `RunnableConfig | None` does not match, so config would silently arrive
    # as None and this tool would refuse every single call.
    config: RunnableConfig = None,
) -> str:
    """
    Retrieves all tickets for a user from the local database.

    Refuses unless this conversation has passed an OTP for this exact national
    id. The check lives here, not in the prompt, because a prompt rule is a
    suggestion: told firmly enough that it already verified someone, a model
    will call this anyway. `config` is injected by LangChain and is not part of
    the tool schema, so the model cannot supply the thread id itself.
    """
    if isinstance(limit, str):
        try:
            limit = int(limit.strip())
        except ValueError:
            limit = 10

    thread_id = thread_id_from(config)
    if thread_id is None:
        logger.error("get_tickets_from_db called with no thread_id in config")
        return _NOT_VERIFIED.format(national_id=national_id)

    try:
        async with _session_factory() as session:
            if not await otp_service.is_verified(
                session, thread_id=thread_id, national_id=national_id
            ):
                logger.info("get_tickets_from_db refused, chat not verified")
                return _NOT_VERIFIED.format(national_id=national_id)

            status_value = status.value if status else None
            tickets = await ticket_repo.list_tickets_for_user(
                session,
                national_id,
                status=status_value,
                limit=limit,
            )

        if not tickets:
            return f"No tickets found for user with national ID {national_id}."

        lines = [f"Found {len(tickets)} ticket(s) for user {national_id}:"]
        for t in tickets:
            opened = t.opened_at.isoformat() if t.opened_at else "N/A"
            lines.append(
                f"  - [{t.status}] {t.ticket_id}: {t.subject}\n"
                f"    Category: {t.category}, Program: {t.program_name}\n"
                f"    Opened: {opened}"
            )

        return "\n".join(lines)

    except Exception as e:
        logger.error("Failed to retrieve tickets for user %s: %s", national_id, e, exc_info=True)
        return f"Failed to retrieve user tickets: {e}"


# ----------------------------------------------------------------------
# LangChain Tool nitions — these are the actual tools the agent uses
# ----------------------------------------------------------------------

get_user_by_email_tool = StructuredTool.from_function(
    coroutine=_get_user_by_email_impl,
    name="get_user_by_email",
    description="Retrieves user details by email address.",
    args_schema=GetUserByEmailInput,
)

create_ticket_tool = StructuredTool.from_function(
    coroutine=_create_ticket_impl,
    name="create_ticket",
    description=(
        "Opens a support ticket for a request that requires real action from "
        "an ITI staff member (e.g. password reset, track change, exam or "
        "interview postponement, certificate request). Only call this after "
        "confirming the classification with the user and collecting all "
        "required fields — do not guess or fabricate any field value. The "
        "chat must already be verified for this national ID, so call "
        "request_otp and verify_otp first if it is not."
    ),
    args_schema=CreateTicketInput,
)

get_ticket_from_zoho_tool = StructuredTool.from_function(
    coroutine=_get_ticket_from_zoho_impl,
    name="get_ticket_from_zoho",
    description=(
        "Retrieves the current status of a single ticket from Zoho Desk by its "
        "ticket ID. Use this when the user provides a specific ticket ID and "
        "wants the latest status directly from Zoho. Falls back to local "
        "database if Zoho is unavailable."
    ),
    args_schema=GetTicketFromZohoInput,
)

get_tickets_from_db_tool = StructuredTool.from_function(
    coroutine=_get_tickets_from_db_impl,
    name="get_tickets_from_db",
    description=(
        "Retrieves tickets from the local database for a user by their "
        "national ID. Use this when a user wants to see all their tickets, "
        "check their ticket history, or ask 'what tickets do I have?'. "
        "This is faster than querying Zoho and works offline. "
        "Optionally filter by status (e.g., 'Open', 'Closed')."
    ),
    args_schema=GetTicketsFromDbInput,
)

# List of tools for the agent.
# request_otp and verify_otp are what open the gate in get_tickets_from_db.
# Dropping either one leaves that tool permanently refusing.
tools = [
    create_ticket_tool,
    get_tickets_from_db_tool,
    request_otp_tool,
    verify_otp_tool,
    get_user_by_email_tool,
]

# tools = [create_ticket_tool, get_ticket_from_zoho_tool, get_tickets_from_db_tool]
# tools = [get_tickets_from_db_tool]
# tools =[]

# ----------------------------------------------------------------------
# Legacy handlers for backward compatibility with execute_tool_call
# ----------------------------------------------------------------------


async def handle_create_ticket(arguments: dict, session=None, config=None) -> dict:
    """Programmatic entry point for create_ticket.

    Returns structured fields and raises on failure, unlike the LLM-facing tool
    above, which returns a sentence for the model to relay. A caller in Python
    wants `result["ticket_id"]`, not a string to parse.

    Gated exactly like the tool. `config` must carry configurable.thread_id and
    that chat must already be verified for this national id, or the call is
    refused. This is a second door into the same action and must not be a way
    around the gate.
    """
    missing = [field for field in _REQUIRED_TICKET_FIELDS if not arguments.get(field)]
    if missing:
        raise ToolExecutionError(f"Missing required field: {', '.join(missing)}")

    national_id = arguments["personal_id"]

    thread_id = thread_id_from(config)
    if thread_id is None:
        raise ToolExecutionError(_NOT_VERIFIED.format(national_id=national_id))

    async with _session_factory() as gate_session:
        if not await otp_service.is_verified(
            gate_session, thread_id=thread_id, national_id=national_id
        ):
            raise ToolExecutionError(_NOT_VERIFIED.format(national_id=national_id))

    ticket_request = TicketRequest(
        contact_name=arguments["contact_name"],
        email=arguments["email"],
        phone=arguments["phone"],
        subject=arguments["subject"],
        description=arguments["description"],
        program_name=ProgramName(arguments["program_name"]).value,
        classification=Classification(arguments["classification"]).value,
        personal_id=national_id,
        channel=Channel(arguments.get("channel", "web")).value,
    )

    adapter = get_zoho_desk_adapter()
    try:
        async with _session_factory() as db:
            data = await adapter.create_ticket(ticket_request, session=db)
            await db.commit()
    except ZohoAdapterError as exc:
        raise ToolExecutionError(f"Failed to create ticket: {exc}") from exc

    return {
        "success": True,
        "ticket_id": str(data.get("id") or data.get("ticketNumber") or ""),
        "ticket_number": data.get("ticketNumber"),
        "status": data.get("status", "Open"),
        "subject": data.get("subject"),
    }

async def handle_get_user_by_email(arguments: dict, session=None, config=None) -> dict:
    """Retrieves user details by email address."""
    email = arguments.get("email")
    if not email:
        raise ToolExecutionError("email is required")

    async with _session_factory() as session:
        user = await user_repo.get_user_by_email(session, email)
        return user


async def handle_get_ticket_from_zoho(arguments: dict, session=None, config=None) -> dict:
    """Programmatic entry point for get_ticket_from_zoho.

    Takes `config` only so the dispatch table can call every handler the same
    way. NOT gated: this is keyed on a ticket id, not a national id, so there
    is no identity to check it against. It is deliberately absent from `tools`,
    so the model cannot reach it. Anyone enabling it must gate it first, or a
    guessed ticket id reads a stranger's ticket.
    """
    ticket_id = arguments.get("ticket_id")
    if not ticket_id:
        raise ToolExecutionError("ticket_id is required")

    adapter = get_zoho_desk_adapter()
    try:
        data = await adapter.get_ticket(ticket_id, session=session)
    except ZohoAdapterError as exc:
        raise ToolExecutionError(f"Failed to retrieve ticket: {exc}") from exc

    return {
        "success": True,
        "ticket_id": str(data.get("id") or ""),
        "ticket_number": data.get("ticketNumber"),
        "subject": data.get("subject"),
        "status": data.get("status"),
        "created_at": data.get("createdTime"),
        "resolution": data.get("resolution"),
    }


async def handle_get_tickets_from_db(arguments: dict, session=None, config=None) -> dict:
    """Programmatic entry point for get_tickets_from_db.

    `config` must carry configurable.thread_id and that chat must be verified
    for this national id, or the call is refused. Callers that pass no config
    get a refusal rather than someone else's tickets, which is the right way
    round for this to fail.
    """
    national_id = arguments.get("national_id")
    if not national_id:
        raise ToolExecutionError("national_id is required")

    status = TicketStatus(arguments["status"]) if arguments.get("status") else None
    result_str = await _get_tickets_from_db_impl(
        national_id=national_id,
        status=status,
        limit=arguments.get("limit", 10),
        config=config,
    )

    if result_str.startswith("REFUSED"):
        raise ToolExecutionError(result_str)

    return {"success": True, "message": result_str}


# Dispatch table — maps tool name to its handler (for backward compatibility)
TOOL_HANDLERS = {
    "create_ticket": handle_create_ticket,
    "get_ticket_from_zoho": handle_get_ticket_from_zoho,
    "get_tickets_from_db": handle_get_tickets_from_db,
    "get_user_by_email": handle_get_user_by_email,
}


async def execute_tool_call(name: str, arguments: dict, session=None, config=None) -> dict:
    """
    Single entry point for running any tool call the LLM produced.
    Raises ToolExecutionError on failure — caller (main agent loop) decides
    how to surface that back to the model/user.

    Args:
        name: The tool name to execute
        arguments: The arguments dict from the LLM
        session: Optional AsyncSession for database operations (ignored, session is managed internally)
        config: Runtime config carrying configurable.thread_id. Gated tools
            refuse without it, so pass it through or they will not run.
    """
    handler = TOOL_HANDLERS.get(name)
    if handler is None:
        raise ToolExecutionError(f"Unknown tool: {name}")
    return await handler(arguments, session=session, config=config)
