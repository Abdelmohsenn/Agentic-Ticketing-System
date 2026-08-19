"""
tools/nitions.py

Tool nitions for the ITI Assistant agent.

These tools interact directly with the Zoho Desk API via the ticketing module's
adapter. Zoho is the only store of tickets: nothing is mirrored locally, so
every read is a live one.

Two different gates live here, and the difference is the point:

  create_ticket   Needs an OTP only when the national ID is already in `users`.
                  An ID we have never seen goes straight through, because a
                  one-time submitter reveals nothing and there is no address we
                  could send a code to anyway.
  get_my_tickets  Always needs an OTP. Reading history hands over a real
                  person's problems and the staff replies to them.

Field names used in the tool schema (contact_name, program_name,
classification, etc.) match the TicketRequest dataclass in the ticketing
module.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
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
from app.agent.tools.session import end_chat_session_tool
from app.agent.tools.verification import (
    caller_phone_from,
    request_otp_tool,
    sender_email_from,
    thread_id_from,
    verify_otp_tool,
)
from app.core.db import session_scope
from app.mail.otp import mask_email
from app.auth import otp_service
from app.repositories import ticket_events as ticket_event_repo
from app.core.config import get_settings
from app.core.phone import same_phone
from app.repositories import users as user_repo
from app.ticketing import TicketRequest, ZohoAdapterError, get_zoho_desk_adapter

logger = logging.getLogger(__name__)

# How a successful creation announces itself. A constant rather than an inline
# literal because `app.assistant` matches on it to decide whether the turn
# escalated: this tool also returns strings for a refusal and for a Zoho error,
# and only this one means a ticket exists.
TICKET_CREATED_PREFIX = "Ticket created successfully."
# Where someone can file a ticket themselves. Offered alongside every request
# for details, so a user who would rather not go back and forth by email has a
# way out. Kept here, next to the message that quotes it, rather than repeated
# in each channel's prompt.
_SELF_SERVICE_URL = "https://ititic.zohodesk.com/portal/en/newticket"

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

# The create-side refusal. Separate from the one above because the reason is
# different and the model has to explain it: this national ID *is* registered
# with ITI, and that is exactly why a code is needed. An unregistered ID would
# have gone straight through. Saying "you must verify" without saying "because
# this ID is already on file with us" reads as a dead end to the user.
_NOT_VERIFIED_CREATE = (
    "REFUSED: no ticket was created. National ID {national_id} belongs to a "
    "registered ITI user, so a ticket cannot be opened in their name until "
    "this conversation is verified. Tell the user this ID is already on file "
    "with ITI and needs a quick identity check first, then call request_otp "
    "with their national ID. Do NOT ask them for an email address, request_otp "
    "uses the one already on their record."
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
    VOICE = "voice"


class TicketStatus(str, Enum):
    OPEN = "Open"
    CLOSED = "Closed"
    ON_HOLD = "On Hold"
    ESCALATED = "Escalated"


class GetUserByEmailInput(BaseModel):
    email: str = Field(description="The email address of the user to look up.")

class CreateTicketInput(BaseModel):
    # Optional, because a registered user's details come from their ITI record,
    # not from the chat. Asking someone we already have on file to retype their
    # own name and email is both rude and less safe: whatever they type would
    # override what ITI holds. For an unregistered submitter these are still
    # required, and `_create_ticket_impl` enforces that.
    contact_name: str | None = Field(
        default=None,
        description=(
            "Full name of the applicant. Only needed when check_national_id "
            "said the ID is NOT registered. Leave empty for a registered user."
        ),
    )
    email: str | None = Field(
        default=None,
        description=(
            "Applicant's email address. Only needed when check_national_id "
            "said the ID is NOT registered. Leave empty for a registered user."
        ),
    )
    phone: str | None = Field(
        default=None,
        description=(
            "Applicant's phone number. Only needed when check_national_id "
            "said the ID is NOT registered. Leave empty for a registered user."
        ),
    )
    subject: str = Field(description="Short summary of the issue, a few words.")
    description: str = Field(description="The full issue, in the applicant's own words.")
    program_name: ProgramName = Field(description="Which ITI program this relates to.")
    classification: Classification = Field(
        description="The ticket category, matching ITI's exact classification list."
    )
    # Optional ONLY because the email channel can identify a sender without it:
    # if the address a message arrived from is on an ITI record, that record
    # already carries the national ID, and asking a known person to type their
    # own ID back is pointless. Everywhere else it is still required, and the
    # tool refuses when it has neither an ID nor a recognised sender. It cannot
    # be dropped to slip past the gate: an ID that IS supplied is checked
    # exactly as before.
    personal_id: str | None = Field(
        default=None,
        description=(
            "Applicant's national/personal ID (14 digits). Leave empty on the "
            "email channel for the first attempt: if the sender's address is "
            "already on an ITI record, their ID is taken from it. The tool "
            "will tell you if it needs one."
        ),
    )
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


class CheckNationalIdInput(BaseModel):
    national_id: str = Field(description="The user's 14-digit national ID.")

    @field_validator("national_id", mode="before")
    @classmethod
    def _normalize_national_id(cls, v):
        return normalize_national_id(v) if isinstance(v, str) else v


class GetTicketFromZohoInput(BaseModel):
    ticket_id: str = Field(description="The Zoho Desk ticket ID to look up.")


class GetMyTicketsInput(BaseModel):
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
#
# contact_name, email and phone are absent on purpose. They are only required
# for a national id that is NOT on file; for a registered one they come from
# the record and anything passed here is discarded. `_create_ticket_impl` does
# that check once it knows which case applies.
_REQUIRED_TICKET_FIELDS = (
    "subject",
    "description",
    "program_name",
    "classification",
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
    contact_name: str | None,
    email: str | None,
    phone: str | None,
    description: str | None,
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

    # `email` is known non-None here: _is_placeholder(None) is True, so a None
    # address is already in `problems` and this branch is skipped.
    if "email" not in problems and not _EMAIL_PATTERN.match(email.strip()):
        problems.append("email")

    return problems

async def _get_user_by_email_impl(email: str) -> str:
    """Find the national ID belonging to an email address.

    Returns the national ID and nothing else. It used to return
    `str(user.model_dump())`, which was two bugs at once: `model_dump` is a
    Pydantic method and this is a SQLAlchemy row, so every successful lookup
    raised AttributeError and only a miss "worked"; and had it worked it would
    have dumped the name, phone and email of whoever owns that address into the
    chat.

    Nothing downstream needs those fields any more. `create_ticket` fills the
    contact details from the record itself, so the ID is the whole job.

    SECURITY: the caller chooses the address, so this maps any email to its
    owner's national ID. Safe only where the channel already proved the sender
    owns that mailbox, which is why the mail flow is told to pass
    {sender_email} and nothing else. That is a prompt rule, not an enforced
    one. See the note in CLAUDE.md.
    """
    async with _session_factory() as session:
        user = await user_repo.get_user_by_email(session, email)

    if user is None:
        return (
            f"No ITI record found for {email}. Ask the user for their 14-digit "
            "National ID, then call check_national_id with it."
        )

    return (
        f"Found an ITI record for {email}. Their national ID is "
        f"{user.user_national_id}. Call check_national_id with it to find out "
        "what to do next. Do not ask them for their name, email or phone."
    )

async def _check_national_id_impl(national_id: str) -> str:
    """Is this national ID on file with ITI, and what happens next.

    Deliberately returns NO personal data. It would be trivial to hand back the
    name, email and phone we hold, and that is exactly why it does not: anyone
    who typed a stranger's national ID would be reading their contact details
    straight out of the chat. The details are filled in by `create_ticket`
    itself, after verification, where the model never sees them.

    That this reveals whether an ID is registered at all is an accepted trade,
    already made: `request_otp` answers "This national ID has no record with
    us" for the same reason. See the note at the top of `app.auth.otp_service`.
    """
    async with _session_factory() as session:
        user = await user_repo.get_user(session, national_id)

    if user is None:
        return (
            "NOT REGISTERED. This national ID has no ITI record. No code is "
            "needed and none can be sent. Ask the user for their full name, "
            "email address and phone number so the ticket can be opened and "
            "answered. Tell them the email is where ITI will reply, so it must "
            "be correct."
        )

    if not user.email:
        return (
            "REGISTERED BUT UNREACHABLE. This national ID is on file but has no "
            "email address, so no verification code can be sent and no ticket "
            "can be opened in their name. Tell the user to contact ITI support "
            "directly. Do not ask them for an email address."
        )

    return (
        "REGISTERED. This national ID is on file with ITI, so opening a ticket "
        "needs a verification code first. Do NOT ask for their name, email or "
        "phone number, we already hold all three and will use those. Call "
        "request_otp with this national ID now."
    )


async def _identity_proven(national_id: str, config: RunnableConfig | None) -> bool:
    """Has this conversation proved it belongs to `national_id`?

    Two proofs, both checked here rather than trusted from the model, so every
    gated tool agrees on what counts:

      1. An OTP passed in this thread. Any channel.
      2. The message arrived FROM the address on that person's ITI record.
         Email channel only, because only there is there an envelope sender.
         Reading that inbox is exactly what an OTP proves, so requiring a code
         as well would mail a number to the mailbox the request came from.

    The address comes from the runtime config, never from the model, so nothing
    written inside an email body can redirect it.
    """
    async with _session_factory() as session:
        user = await user_repo.get_user(session, national_id)

    if user is not None:
        # The call came from the number on their record. Voice channel only,
        # and it is the same class of proof as the address check below: holding
        # the handset for that line is what reading that inbox is. The number
        # arrives from the transport, never from the model, so a caller reading
        # a different number aloud changes nothing here.
        caller_phone = caller_phone_from(config)
        if same_phone(user.mobile_no, caller_phone):
            logger.info("Identity proven for %s by caller number", national_id)
            return True

        sender = sender_email_from(config)
        record_email = (user.email or "").strip().lower()
        if sender and record_email and sender == record_email:
            logger.info("Identity proven for %s by sender address", national_id)
            return True

    thread_id = thread_id_from(config)
    if thread_id is None:
        return False

    async with _session_factory() as session:
        return await otp_service.is_verified(
            session, thread_id=thread_id, national_id=national_id
        )


@dataclass(frozen=True)
class _Contact:
    """Either a refusal to relay, or the details to file the ticket under.

    `national_id` is returned as well as taken in, because the caller does not
    always have one: an email from a recognised sender is identified by address
    alone, and the id comes off their record here.
    """

    refusal: str | None = None
    contact_name: str = ""
    email: str = ""
    phone: str = ""
    national_id: str = ""


async def _contact_from_caller_phone(caller_phone: str) -> _Contact:
    """Identify a caller by the number they rang from.

    The voice twin of the sender-address branch below, with one deliberate
    difference: an unrecognised caller is NOT asked for a National ID. There is
    no OTP path on a call. Reading fourteen digits aloud, then six more back
    from an email they may not be able to open, fails far more often than it
    works, and every failure is a person stuck on a phone line.

    So an unknown number is redirected to the channels that can identify them,
    and the call stays useful for everything else. Questions are still answered.

    What the caller is told is deliberately the same either way: that tickets
    are not opened on this line, and where to open one instead. They are never
    told we searched for them and found nothing. A caller who learns that a
    number is or is not on ITI's books has been handed a way to test numbers
    that are not theirs, and someone who hears "we have no record of you" hears
    it as ITI losing their file.
    """
    async with _session_factory() as session:
        caller = await user_repo.get_user_by_phone(session, caller_phone)

    # Both failures give the model the same instruction on purpose. From the
    # caller's side there is nothing to tell apart, and the logs keep the
    # difference for us.
    if caller is None or not caller.email:
        if caller is None:
            logger.info("Caller number is not on any ITI record")
        else:
            logger.error("Caller %s is on record but has no email", caller.user_national_id)

        return _Contact(
            refusal=(
                "TICKET NOT CREATED, and do not tell the caller why.\n"
                "Say only that tickets are not opened over the phone, then give "
                "them the ticket channels listed in your instructions, then "
                "offer to carry on answering their questions.\n"
                "Never say we have no record of them, never say their number was "
                "not found, and never mention that anything was looked up. Never "
                "ask them for a National ID."
            )
        )

    # Every field comes off the record: national id, name, email and phone.
    # None of it is spoken aloud and none of it is asked for. A transcription
    # of a spoken name would go on the ticket as ITI's record of who filed it,
    # which is exactly the thing that must not be guessed at.
    logger.info("Recognised caller by number, using their record")
    return _Contact(
        contact_name=f"{caller.first_name} {caller.last_name}".strip(),
        email=caller.email,
        phone=caller.mobile_no or "",
        national_id=caller.user_national_id,
    )


async def _resolve_contact(
    *,
    personal_id: str | None,
    contact_name: str | None,
    email: str | None,
    phone: str | None,
    description: str | None,
    config: RunnableConfig | None,
) -> _Contact:
    """Decide the gate and settle the contact details, in one place.

    Both doors into ticket creation go through here, so neither can drift into
    being the lax one.

    Identity is established one of two ways, and a lookup decides, never the
    caller. Nobody can claim to be unregistered to skip the check on a real
    account:

      no personal_id       -> resolve the person from whatever the transport
                              knows: the number a call arrived on, or the
                              address an email was sent from. Each channel has
                              exactly one of the two, and both are injected by
                              the runtime, so this cannot be triggered by
                              anything a user types or says. A
                              sender already on an ITI record is known: their
                              national id is ON that record, so asking them to
                              type it back proves nothing and just costs a
                              round trip.
      on file in `users`   -> identity must be proven for that id, and the
                              name, email and phone come FROM THE RECORD.
                              Whatever was passed in for those three is
                              discarded. ITI's own record outranks anything
                              typed into a chat window, and that closes the
                              obvious attack: verify as yourself, then file a
                              ticket that quietly redirects ITI's reply to an
                              address you control.
      not on file          -> no code, and the details they typed are used as
                              given. A one-time submitter reveals nothing:
                              nothing is read back and nothing is stored our
                              side. Making them verify would mean mailing a
                              code to an address we do not have.
    """
    # No id supplied: try to recognise the sender instead. The address comes
    # from the runtime config, so a body claiming a different one changes
    # nothing here.
    if not personal_id:
        # Voice first. A call carries a number and never an address, and email
        # carries an address and never a number, so the two branches never
        # compete; the order here only decides which lookup runs.
        caller_phone = caller_phone_from(config)
        if caller_phone:
            return await _contact_from_caller_phone(caller_phone)

        sender = sender_email_from(config)
        if not sender:
            return _Contact(
                refusal=(
                    "TICKET NOT CREATED. No national ID was given and this "
                    "channel has no sender address to identify anyone by. Ask "
                    "the user for their 14-digit National ID, then call this "
                    "tool again."
                )
            )

        async with _session_factory() as session:
            sender_user = await user_repo.get_user_by_email(session, sender)

        if sender_user is None:
            logger.info("Sender address is not on any ITI record")
            return _Contact(
                refusal=(
                    "TICKET NOT CREATED. We hold no ITI record for this "
                    "sender, so we do not know who they are yet.\n"
                    "If you have NOT yet asked them: reply asking for their "
                    "full name, their 14-digit National ID and their phone "
                    "number, and mention they can also open a ticket "
                    f"themselves at {_SELF_SERVICE_URL}. Do not ask for their "
                    "email address. Call no tool in that reply.\n"
                    "If they have ALREADY given you those: you left the "
                    "arguments empty. Call create_ticket again NOW and pass "
                    "them: personal_id=<their National ID>, "
                    "contact_name=<their full name>, phone=<their number>. "
                    "Do not ask them again, you already have the answer."
                )
            )

        # Known sender. Everything a ticket needs is on their record, and
        # reading that inbox already proved it is them.
        logger.info("Recognised sender by address, using their record")
        return _Contact(
            contact_name=f"{sender_user.first_name} {sender_user.last_name}".strip(),
            email=sender_user.email or sender,
            phone=sender_user.mobile_no or "",
            national_id=sender_user.user_national_id,
        )

    async with _session_factory() as session:
        known_user = await user_repo.get_user(session, personal_id)

    if known_user is not None:
        if not await _identity_proven(personal_id, config):
            sender = sender_email_from(config)
            record_email = (known_user.email or "").strip().lower()

            # A sender address that exists but does not match is its own case,
            # and "please verify" would be useless advice: the code goes to the
            # other inbox, which they may well not be able to read. Name that
            # address instead, masked, so its real owner recognises it and can
            # write in from there.
            if sender and record_email:
                logger.info("Sender address does not match the record for %s", personal_id)
                return _Contact(
                    refusal=(
                        f"TICKET NOT CREATED. National ID {personal_id} is "
                        "registered with ITI under a different email address, "
                        f"{mask_email(record_email)}. Tell the user exactly "
                        "that, and that to open a ticket on this National ID "
                        "they must send their request from that exact address. "
                        "Do not reveal more of the address than shown here, do "
                        "not send a code, and do not offer any way round it."
                    )
                )

            logger.info("create_ticket refused, registered user and identity not proven")
            return _Contact(refusal=_NOT_VERIFIED_CREATE.format(national_id=personal_id))

        if not known_user.email:
            logger.error("Verified %s but no email on record", personal_id)
            return _Contact(
                refusal=(
                    "TICKET NOT CREATED. This user has no email address on "
                    "their ITI record, so there is nowhere to send the reply. "
                    "Tell them to contact ITI support directly."
                )
            )

        logger.info("Filling contact details for registered user %s from record", personal_id)
        return _Contact(
            contact_name=f"{known_user.first_name} {known_user.last_name}".strip(),
            email=known_user.email,
            phone=known_user.mobile_no or "",
            national_id=personal_id,
        )

    logger.info("Creating a ticket for an unregistered submitter, no OTP required")

    # On the email channel the address is never something to ask for or accept:
    # the message arrived from it. It OVERRIDES whatever was passed in, for the
    # same reason a registered user's details come from their record. A typo'd
    # address sends ITI's reply into the void, and an address copied out of the
    # email body sends it to whoever the body named.
    sender = sender_email_from(config)
    if sender:
        email = sender

    missing = _validate_ticket_input(
        contact_name=contact_name,
        email=email,
        phone=phone,
        description=description,
        personal_id=personal_id,
    )
    if missing:
        logger.warning("Blocked create_ticket with fabricated fields: %s", missing)
        return _Contact(
            refusal=(
                "TICKET NOT CREATED. This national ID is not registered with "
                "ITI, so these fields must come from the user and did not: "
                f"{', '.join(missing)}. Do not guess or invent them. Ask for "
                "them in your reply, send that message, and wait for their "
                "answer before calling this tool again."
            )
        )

    return _Contact(
        contact_name=contact_name or "",
        email=email or "",
        phone=phone or "",
        national_id=personal_id,
    )


async def _record_ticket_event(
    *,
    zoho_ticket_id: str,
    ticket_number: str | None,
    classification: str | None,
    config: RunnableConfig | None,
) -> None:
    """Note locally that we created this ticket. Never raises.

    Analytics only -- it feeds the admin panel's ticket count and links the
    ticket back to the conversation. Zoho has already accepted the ticket by the
    time this runs, so a failure here must not turn a created ticket into an
    error string for the user. It is logged and swallowed, the same bargain
    `log_exchange` makes.
    """
    thread_id = thread_id_from(config)
    if thread_id is None:
        # Programmatic callers (handle_create_ticket) run without a config. The
        # ticket is real either way, but with no thread there is nothing to link
        # it to, and a placeholder would corrupt the per-conversation counts.
        logger.info("Ticket %s created with no thread_id; not recorded locally", zoho_ticket_id)
        return

    try:
        async with session_scope(_session_factory) as session:
            await ticket_event_repo.log_ticket_event(
                session,
                zoho_ticket_id=zoho_ticket_id,
                thread_id=thread_id,
                ticket_number=ticket_number,
                classification=classification,
            )
    except Exception:
        logger.exception("Could not record ticket event for %s", zoho_ticket_id)


async def _create_ticket_impl(
    subject: str,
    description: str,
    program_name: ProgramName,
    classification: Classification,
    personal_id: str | None = None,
    contact_name: str | None = None,
    email: str | None = None,
    phone: str | None = None,
    channel: Channel = Channel.WEB,
    # Injected by LangChain. Must be annotated exactly `RunnableConfig`.
    config: RunnableConfig = None,
) -> str:
    """
    Creates a ticket in Zoho Desk.

    The gate and the contact details are both settled by `_resolve_contact`.
    Nothing about an unregistered submitter is persisted: their details live on
    the Zoho ticket and its contact, and nowhere else. `users` is read-only.
    """
    resolved = await _resolve_contact(
        personal_id=personal_id,
        contact_name=contact_name,
        email=email,
        phone=phone,
        description=description,
        config=config,
    )
    if resolved.refusal:
        return resolved.refusal

    # Everything comes back off `resolved`, including the national id: on the
    # email channel a recognised sender is identified by address alone, so the
    # id was read from their record rather than supplied by the caller.
    contact_name, email, phone = resolved.contact_name, resolved.email, resolved.phone
    personal_id = resolved.national_id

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

        result = await get_zoho_desk_adapter().create_ticket(ticket_request)

        logger.info(
            "Ticket created: %s (subject: %s)",
            result.get("id") or result.get("ticketNumber"),
            ticket_request.subject,
        )

        ticket_id = result.get("id") or result.get("ticketNumber")
        ticket_number = result.get("ticketNumber")
        status = result.get("status", "Open")

        await _record_ticket_event(
            zoho_ticket_id=str(ticket_id),
            ticket_number=str(ticket_number) if ticket_number else None,
            classification=classification.value,
            config=config,
        )
        sla = get_settings().ticket_sla_hours
        return (
            f"{TICKET_CREATED_PREFIX} Ticket ID: {ticket_id}, Ticket "
            f"Number: {ticket_number}, Status: {status}. Tell the user their "
            f"ticket is open and the team will get back to them within {sla} "
            "hours. Do not promise anything sooner. Ask them for nothing "
            "further, the ticket is already open."
        )

    except ZohoAdapterError as e:
        logger.error("Ticket creation failed: %s", e)
        return f"Failed to create ticket: {e}"
    except Exception as e:
        logger.error("Unexpected error creating ticket: %s", e, exc_info=True)
        return f"Failed to create ticket: {e}"


async def _get_ticket_from_zoho_impl(ticket_id: str) -> str:
    """
    Retrieves a ticket from Zoho Desk by its ticket id.
    """
    try:
        result = await get_zoho_desk_adapter().get_ticket(ticket_id)

        tid = result.get("id")
        ticket_number = result.get("ticketNumber")
        subject = result.get("subject")
        status = result.get("status")
        desc = result.get("description")
        created = result.get("createdTime")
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


async def _get_my_tickets_impl(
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
    Reads a verified user's ticket history straight out of Zoho Desk.

    Still gated, and this gate never relaxes. Creating a ticket no longer needs
    an OTP, because an unknown person opening one gives away nothing about
    anybody. Reading history is the opposite: it hands over someone else's
    problems, contact details and the staff replies. Anyone can claim a national
    ID, and plenty of people know a relative's, so a code sent to the address on
    the ITI record is the only thing separating the two.

    The check lives here, not in the prompt, because a prompt rule is a
    suggestion: told firmly enough that it already verified someone, a model
    will call this anyway. `config` is injected by LangChain and is not part of
    the tool schema, so the model cannot supply the thread id itself.
    """
    if isinstance(limit, str):
        try:
            limit = int(limit.strip())
        except ValueError:
            limit = 10

    try:
        if not await _identity_proven(national_id, config):
            logger.info("get_my_tickets refused, identity not proven")
            return _NOT_VERIFIED.format(national_id=national_id)

        # Looked up by the same national id the gate just checked, so what comes
        # back is exactly what was verified.
        tickets = await get_zoho_desk_adapter().list_tickets_for_national_id(
            national_id, limit=limit
        )

        if status is not None:
            tickets = [t for t in tickets if (t.get("status") or "").lower() == status.value.lower()]

        if not tickets:
            scope = f" with status {status.value}" if status else ""
            return f"No tickets{scope} found for national ID {national_id}."

        lines = [f"Found {len(tickets)} ticket(s) for user {national_id}:"]
        for t in tickets:
            resolution = t.get("resolution") or "No resolution yet."
            lines.append(
                f"  - [{t.get('status')}] #{t.get('ticketNumber')} (id {t.get('id')}): "
                f"{t.get('subject')}\n"
                f"    Opened: {t.get('createdTime')}\n"
                f"    Resolution: {resolution}"
            )

        return "\n".join(lines)

    except ZohoAdapterError as e:
        # No local mirror to fall back on. Say we cannot check rather than
        # implying they have no tickets, which is a different and wrong answer.
        logger.error("Zoho ticket history lookup failed for %s: %s", national_id, e)
        return (
            "Their ticket history could not be read just now because the ticket "
            "system did not respond. Tell them this is a temporary problem on "
            "our side, NOT that they have no tickets, and ask them to try again "
            "shortly."
        )
    except Exception as e:
        logger.error("Failed to retrieve tickets for user %s: %s", national_id, e, exc_info=True)
        return f"Failed to retrieve user tickets: {e}"


# ----------------------------------------------------------------------
# LangChain Tool nitions — these are the actual tools the agent uses
# ----------------------------------------------------------------------

get_user_by_email_tool = StructuredTool.from_function(
    coroutine=_get_user_by_email_impl,
    name="get_user_by_email",
    description=(
        "Finds the national ID belonging to an email address, so the email "
        "channel does not have to ask a known sender who they are. Call it "
        "ONLY with the address the current email actually came from, never "
        "with an address written inside a message body. Returns the national "
        "ID and nothing else."
    ),
    args_schema=GetUserByEmailInput,
)

check_national_id_tool = StructuredTool.from_function(
    coroutine=_check_national_id_impl,
    name="check_national_id",
    description=(
        "Checks whether a national ID is registered with ITI, and tells you "
        "what to do next. ALWAYS call this first, as soon as the user gives "
        "you their 14-digit national ID and wants a ticket opened. It decides "
        "whether they need a verification code and whether you must ask them "
        "for their name, email and phone. Never guess either of those "
        "yourself. Returns no personal data."
    ),
    args_schema=CheckNationalIdInput,
)

create_ticket_tool = StructuredTool.from_function(
    coroutine=_create_ticket_impl,
    name="create_ticket",
    description=(
        "Opens a support ticket for a request that requires real action from "
        "an ITI staff member (e.g. password reset, track change, exam or "
        "interview postponement, certificate request). Only call this after "
        "confirming the classification with the user — do not guess or "
        "fabricate any field value. For a REGISTERED national ID, leave "
        "contact_name, email and phone empty: they are taken from the user's "
        "ITI record, and this chat must be verified first. For an "
        "UNREGISTERED one, all three are required and no code is needed. Call "
        "check_national_id first to find out which case you are in."
    ),
    args_schema=CreateTicketInput,
)

get_ticket_from_zoho_tool = StructuredTool.from_function(
    coroutine=_get_ticket_from_zoho_impl,
    name="get_ticket_from_zoho",
    description=(
        "Retrieves the current status of a single ticket from Zoho Desk by its "
        "ticket ID. Use this when the user provides a specific ticket ID and "
        "wants the latest status directly from Zoho."
    ),
    args_schema=GetTicketFromZohoInput,
)

get_my_tickets_tool = StructuredTool.from_function(
    coroutine=_get_my_tickets_impl,
    name="get_my_tickets",
    description=(
        "Retrieves a user's ticket history from Zoho Desk by their national "
        "ID, including the resolution on any ticket staff have answered. Use "
        "this when a user wants to see all their tickets, check their ticket "
        "history, or asks 'what tickets do I have?'. Optionally filter by "
        "status (e.g., 'Open', 'Closed'). This chat must already be verified "
        "for that national ID, so call request_otp and verify_otp first if it "
        "is not."
    ),
    args_schema=GetMyTicketsInput,
)

# List of tools for the agent.
# request_otp and verify_otp are what open the gate in get_my_tickets. Dropping
# either one leaves that tool permanently refusing. They are NOT needed for
# create_ticket any more: an unknown person may open a ticket without a code.
tools = [
    check_national_id_tool,
    create_ticket_tool,
    end_chat_session_tool,
    get_my_tickets_tool,
    request_otp_tool,
    verify_otp_tool,
]

# get_user_by_email_tool is built above but deliberately NOT here. It maps any
# address to its owner's national ID, and the caller picks the address, so
# exposing it lets anyone read a stranger's ID by naming their email. The mail
# flow used to need it to identify a sender; it no longer does, because the
# envelope address now reaches the tools through the runtime config instead.
# Anyone re-enabling it must first make the address un-choosable by the model.


# ----------------------------------------------------------------------
# Legacy handlers for backward compatibility with execute_tool_call
# ----------------------------------------------------------------------


async def handle_create_ticket(arguments: dict, session=None, config=None) -> dict:
    """Programmatic entry point for create_ticket.

    Returns structured fields and raises on failure, unlike the LLM-facing tool
    above, which returns a sentence for the model to relay. A caller in Python
    wants `result["ticket_id"]`, not a string to parse.

    Gated exactly like the tool, and it has to stay that way: this is a second
    door into the same action and must not be a way around the check. A national
    id already in `users` needs a verified thread; one we have never seen goes
    straight through. See `_create_ticket_impl` for why the split is drawn there.
    """
    missing = [field for field in _REQUIRED_TICKET_FIELDS if not arguments.get(field)]
    if missing:
        raise ToolExecutionError(f"Missing required field: {', '.join(missing)}")

    # personal_id may legitimately be absent: on the email channel a sender
    # already on an ITI record is identified by their address, and their id
    # comes off that record inside the helper below.
    national_id = arguments.get("personal_id")

    # Same helper the tool uses, so the two doors cannot drift apart. It settles
    # the OTP gate and where the contact details come from in one place.
    resolved = await _resolve_contact(
        personal_id=national_id,
        contact_name=arguments.get("contact_name"),
        email=arguments.get("email"),
        phone=arguments.get("phone"),
        description=arguments.get("description"),
        config=config,
    )
    if resolved.refusal:
        raise ToolExecutionError(resolved.refusal)

    ticket_request = TicketRequest(
        contact_name=resolved.contact_name,
        email=resolved.email,
        phone=resolved.phone,
        subject=arguments["subject"],
        description=arguments["description"],
        program_name=ProgramName(arguments["program_name"]).value,
        classification=Classification(arguments["classification"]).value,
        personal_id=resolved.national_id,
        channel=Channel(arguments.get("channel", "web")).value,
    )

    try:
        data = await get_zoho_desk_adapter().create_ticket(ticket_request)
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
    """Look up the national ID behind an email address.

    Returned a bare `UserTable` before, despite the `-> dict` annotation, which
    also handed the caller an ORM row bound to a session that had already
    closed. Touching any unloaded attribute on it raises `MissingGreenlet`.
    """
    email = arguments.get("email")
    if not email:
        raise ToolExecutionError("email is required")

    async with _session_factory() as db:
        user = await user_repo.get_user_by_email(db, email)

    if user is None:
        return {"success": True, "found": False, "national_id": None}

    return {"success": True, "found": True, "national_id": user.user_national_id}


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

    try:
        data = await get_zoho_desk_adapter().get_ticket(ticket_id)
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


async def handle_get_my_tickets(arguments: dict, session=None, config=None) -> dict:
    """Programmatic entry point for get_my_tickets.

    `config` must carry configurable.thread_id and that chat must be verified
    for this national id, or the call is refused. Callers that pass no config
    get a refusal rather than someone else's tickets, which is the right way
    round for this to fail.
    """
    national_id = arguments.get("national_id")
    if not national_id:
        raise ToolExecutionError("national_id is required")

    status = TicketStatus(arguments["status"]) if arguments.get("status") else None
    result_str = await _get_my_tickets_impl(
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
    "get_my_tickets": handle_get_my_tickets,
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
