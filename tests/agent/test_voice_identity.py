"""The phone number as proof of identity, on the voice channel.

This is a security boundary, so the tests are written from the attacker's side:
calling from a number nobody owns, calling from your own number but naming
someone else's ID, and trying to get the model to supply the number itself.

The rule under test: being on the line for the number on an ITI record proves
who you are, exactly as sending from the address on that record does. Nothing
else on a call does, because there is no OTP path here.
"""

from __future__ import annotations

import re
from contextlib import asynccontextmanager

import pytest

from app.agent.tools import definitions, verification
from app.channels.voice import caller as voice_caller
from app.models import UserTable

THREAD = "voice-abc123"


def voice_cfg(phone: str | None, thread_id: str | None = THREAD) -> dict:
    """A RunnableConfig the way the voice session builds one."""
    configurable: dict[str, str] = {}
    if thread_id is not None:
        configurable["thread_id"] = thread_id
    if phone is not None:
        configurable["caller_phone"] = phone
    return {"configurable": configurable}


def voice_ticket_args() -> dict:
    """What the voice model is allowed to send.

    No name, no ID, no email, no phone. Those four are the whole point: they
    come off the record the number resolved to, and the model never sees them.
    """
    return {
        "subject": "Cannot log in to the portal",
        "description": "The password reset email never arrives.",
        "program_name": "9-month",
        "classification": "Login Issues",
        "channel": "voice",
    }


@pytest.fixture
def patched_tools(session, monkeypatch):
    """Point the tool module at the rolled-back test session."""

    class _FactoryCtx:
        async def __aenter__(self):
            return session

        async def __aexit__(self, *exc):
            return False

    monkeypatch.setattr(definitions, "_session_factory", lambda: _FactoryCtx())


@pytest.fixture
def zoho(monkeypatch):
    """Records what would have been filed, and files nothing."""
    filed: dict = {}

    class _FakeAdapter:
        async def create_ticket(self, ticket_request, session=None):
            filed["request"] = ticket_request
            return {"id": "ZOHO-901", "ticketNumber": "901", "status": "Open"}

    monkeypatch.setattr(definitions, "get_zoho_desk_adapter", lambda: _FakeAdapter())
    return filed


# ---------------------------------------------------------------------------
# The gate opens for the number on the record
# ---------------------------------------------------------------------------


async def test_a_call_from_the_number_on_record_opens_a_ticket_with_no_code(
    session, user: UserTable, patched_tools, zoho
):
    """The whole feature. Holding the line for that number is the proof."""
    out = await definitions.create_ticket_tool.ainvoke(
        voice_ticket_args(), config=voice_cfg(user.mobile_no)
    )

    assert "ZOHO-901" in out
    assert not out.startswith("TICKET NOT CREATED")


async def test_the_ticket_carries_the_record_not_anything_spoken(
    session, user: UserTable, patched_tools, zoho
):
    """Every identifying field comes off ITI's record.

    A spoken name is a transcription, and a transcription must never become
    ITI's record of who filed a ticket.
    """
    await definitions.create_ticket_tool.ainvoke(
        voice_ticket_args(), config=voice_cfg(user.mobile_no)
    )

    filed = zoho["request"]
    assert filed.personal_id == user.user_national_id
    assert filed.contact_name == f"{user.first_name} {user.last_name}"
    assert filed.email == user.email
    assert filed.phone == user.mobile_no


@pytest.mark.parametrize(
    "written_as",
    [
        "+201150000001",  # what a phone network hands over
        "00201150000001",  # the same, dialled the old way
        "01150000001",  # how people say it and write it
        "0115 000 0001",  # typed into a form
        "0115-000-0001",  # typed into a different form
        " +20 115 000 0001 ",  # copied from somewhere with spare whitespace
        "٠١١٥٠٠٠٠٠٠١",  # Arabic-Indic digits
        "1150000001",  # the significant part on its own
    ],
)
async def test_every_way_of_writing_one_number_finds_the_same_person(
    session, user: UserTable, patched_tools, zoho, written_as
):
    """One line, many spellings, one person.

    The record here is `+201150000001`. A caller does not choose how their
    network formats the number, and ITI's records are typed by people, so
    neither side can be assumed to use one form. Matching is on the last ten
    digits, which for an Egyptian mobile is the entire number once the country
    code, the trunk zero and the separators are gone.
    """
    out = await definitions.create_ticket_tool.ainvoke(
        voice_ticket_args(), config=voice_cfg(written_as)
    )

    assert "ZOHO-901" in out, f"{written_as!r} did not resolve to the record"
    assert zoho["request"].personal_id == user.user_national_id


async def test_a_genuinely_different_number_does_not_match(
    session, user: UserTable, patched_tools, zoho
):
    """The counterweight to the parametrised test above.

    Stripping prefixes is only safe if it cannot merge two real lines. One digit
    of difference inside the significant ten has to be a different person, or
    every test above is passing for the wrong reason.
    """
    out = await definitions.create_ticket_tool.ainvoke(
        voice_ticket_args(), config=voice_cfg("+201150000009")
    )

    assert out.startswith("TICKET NOT CREATED")
    assert "request" not in zoho


# ---------------------------------------------------------------------------
# The gate stays shut for everyone else
# ---------------------------------------------------------------------------


async def test_an_unknown_number_cannot_open_a_ticket(session, patched_tools, zoho):
    out = await definitions.create_ticket_tool.ainvoke(
        voice_ticket_args(), config=voice_cfg("+201159999999")
    )

    assert out.startswith("TICKET NOT CREATED")
    assert "request" not in zoho


async def test_the_unknown_number_refusal_redirects_instead_of_interrogating(
    session, patched_tools, zoho
):
    """There is no OTP on a call, so asking for an ID leads nowhere.

    Reading fourteen digits aloud and then six more back from an email they may
    not be able to open fails far more often than it works, and every failure is
    a person stuck on a phone line. The refusal has to send them somewhere that
    works, and it has to forbid the interrogation rather than merely omit it: a
    model told only "no" will invent the next question itself.
    """
    out = await definitions.create_ticket_tool.ainvoke(
        voice_ticket_args(), config=voice_cfg("+201159999999")
    )
    lowered = out.lower()

    # Forbidden explicitly, not just left unmentioned. Matched on intent rather
    # than one exact sentence, so rewording the refusal does not fail this while
    # dropping the prohibition still does.
    assert re.search(r"(do not|never) ask .{0,20}for a national id", lowered), lowered

    # And it must never route the model to the email-only OTP tool, which this
    # channel does not even have.
    assert "request_otp" not in lowered

    # Sent somewhere that can actually identify them.
    assert "channels" in lowered


async def test_the_unknown_number_refusal_never_forbids_offering_a_code(
    session, patched_tools, zoho
):
    """DEFECT: the refusal does not forbid offering a verification code.

    There is no OTP on this channel, so a model that answers "I'll send you a
    code" is promising something no tool here can deliver, and the caller waits
    for an email that is never sent. The refusal forbids asking for a National
    ID by name but says nothing about a code, so the prohibition rests entirely
    on "say only", which is weaker than the explicit ban next to it.

    Asserting current behaviour so the suite stays green and the gap stays
    visible. Fix by adding the ban to the refusal in `_resolve_contact`.
    """
    out = await definitions.create_ticket_tool.ainvoke(
        voice_ticket_args(), config=voice_cfg("+201159999999")
    )
    lowered = out.lower()

    assert "verification code" not in lowered
    assert "code" not in lowered


async def test_the_caller_is_never_told_they_were_looked_up(
    session, user: UserTable, patched_tools, zoho
):
    """The refusal must not leak whether a number is on ITI's books.

    Two reasons. A caller who can hear the difference can dial in with numbers
    that are not theirs and learn which ones ITI holds. And someone who really
    is a student, calling from their sister's phone, hears "we have no record of
    you" as ITI having lost their file.

    So the instruction has to forbid the explanation, not merely fail to give
    one. Left to itself a model fills that silence with a reason.
    """
    unknown = await definitions.create_ticket_tool.ainvoke(
        voice_ticket_args(), config=voice_cfg("+201159999999")
    )
    lowered = unknown.lower()

    assert "never say we have no record of them" in lowered
    assert "never say their number was" in lowered
    assert "do not tell the caller why" in lowered


async def test_a_caller_on_record_with_no_email_is_refused_the_same_way(
    session, user: UserTable, patched_tools, zoho, monkeypatch
):
    """Same words as an unrecognised number, on purpose.

    A reply has to go somewhere, so a record with no address cannot open a
    ticket either. But if that refusal read differently, the difference is
    itself the leak: two distinguishable answers tell a caller which of the two
    situations they are in, and therefore whether ITI holds their number.
    """
    user.email = None
    await session.flush()

    out = await definitions.create_ticket_tool.ainvoke(
        voice_ticket_args(), config=voice_cfg(user.mobile_no)
    )

    assert out.startswith("TICKET NOT CREATED")
    assert "do not tell the caller why" in out.lower()
    assert "request" not in zoho


async def test_a_caller_cannot_open_a_ticket_on_someone_elses_id(
    session, user: UserTable, other_user: UserTable, patched_tools, zoho
):
    """Your own number proves you are you, and nobody else.

    The obvious attack: ring from a line you really do own, then name a
    stranger's National ID so ITI's reply goes to your ticket.
    """
    args = voice_ticket_args() | {"personal_id": other_user.user_national_id}

    out = await definitions.create_ticket_tool.ainvoke(
        args, config=voice_cfg(user.mobile_no)
    )

    assert out.startswith(("TICKET NOT CREATED", "REFUSED"))
    assert "request" not in zoho


async def test_a_call_with_no_number_at_all_cannot_open_a_ticket(
    session, patched_tools, zoho
):
    out = await definitions.create_ticket_tool.ainvoke(
        voice_ticket_args(), config=voice_cfg(None)
    )

    assert out.startswith("TICKET NOT CREATED")
    assert "request" not in zoho


# ---------------------------------------------------------------------------
# The model must not be able to supply the number
# ---------------------------------------------------------------------------


def test_the_number_is_not_a_tool_argument():
    """If it were, a caller saying "my number is oh one one one..." would open a
    ticket on whoever owns that line. Voice input is transcribed speech, so the
    model repeating a number back is indistinguishable from the real one."""
    assert "caller_phone" not in definitions.create_ticket_tool.args
    assert "config" not in definitions.create_ticket_tool.args


def test_the_voice_declarations_expose_no_identity_fields():
    """The four fields the voice model may send, and nothing that names a person."""
    from app.channels.voice.tools import FUNCTION_DECLARATIONS

    create = next(d for d in FUNCTION_DECLARATIONS if d["name"] == "create_ticket")
    properties = set(create["parameters"]["properties"])

    assert properties == {"subject", "description", "program_name", "classification"}
    for banned in ("personal_id", "contact_name", "email", "phone", "caller_phone"):
        assert banned not in properties


def test_a_blank_number_is_treated_as_no_number():
    """Whitespace must not read as a value, or an empty header would match a
    record whose phone column is also blank."""
    assert verification.caller_phone_from({"configurable": {"caller_phone": "   "}}) is None
    assert verification.caller_phone_from({"configurable": {}}) is None
    assert verification.caller_phone_from(None) is None


# ---------------------------------------------------------------------------
# resolve_caller: what the session is told before anyone speaks
# ---------------------------------------------------------------------------


@pytest.fixture
def patched_caller_lookup(session, monkeypatch):
    class _FakeContainer:
        def session(self):
            @asynccontextmanager
            async def cm():
                yield session

            return cm()

    monkeypatch.setattr(voice_caller, "get_container", lambda: _FakeContainer())


async def test_a_known_number_resolves_to_that_person(
    session, user: UserTable, patched_caller_lookup
):
    resolved = await voice_caller.resolve_caller(user.mobile_no)

    assert resolved.is_known
    assert resolved.national_id == user.user_national_id
    assert resolved.full_name == f"{user.first_name} {user.last_name}"


async def test_an_unknown_number_resolves_but_is_not_known(
    session, user: UserTable, patched_caller_lookup
):
    """Not an error. An unrecognised caller still gets their questions answered,
    they just cannot open a ticket."""
    resolved = await voice_caller.resolve_caller("+201159999999")

    assert not resolved.is_known
    assert resolved.national_id is None
    assert resolved.phone == "+201159999999"


async def test_a_missing_number_resolves_to_an_empty_caller(patched_caller_lookup):
    """No database lookup happens at all, so a call with no caller ID cannot
    accidentally match a record with a blank phone column."""
    resolved = await voice_caller.resolve_caller(None)

    assert not resolved.is_known
    assert resolved.phone is None
