"""The split gate on ticket creation.

`check_national_id` decides everything, and there are two doors into creation
(`_create_ticket_impl` and `handle_create_ticket`). Both go through
`_resolve_contact` so neither can drift into being the lax one, and this file
holds them to that.

Three cases, and the tests are written from the attacker's side where one
exists:

  registered + proven    -> the ticket is filed under the RECORD. Anything the
                            model passed for name, email or phone is discarded.
                            This is the one that matters: without it a verified
                            user could redirect ITI's reply to an address they
                            control.
  registered + unproven  -> refused.
  not registered         -> no code, the details they typed are used as given,
                            and nothing about them is stored our side.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import pytest
from sqlalchemy import text

from app.agent.tools import definitions, verification
from app.auth import otp_service
from app.models import UserTable

pytestmark = pytest.mark.asyncio

THREAD = "web-gate-1"

# Structurally plausible and deliberately NOT on file. It must not be filler:
# `_is_placeholder` rejects any run of six or more identical digits, so the
# all-zeros MISSING_NATIONAL_ID from helpers.py is refused as a fabricated
# field before the registered/unregistered branch is ever reached.
UNREGISTERED_ID = "29704049876543"

STRANGER = {
    "contact_name": "Sara Ali",
    "email": "sara.ali@example.com",
    "phone": "+201150009999",
}


def cfg(thread_id: str | None = THREAD) -> dict:
    return {"configurable": {"thread_id": thread_id}} if thread_id else {"configurable": {}}


def ticket_args(**overrides) -> dict:
    args = {
        "subject": "Cannot log in to the portal",
        "description": "The password reset email never arrives, tried twice.",
        "program_name": "9-month",
        "classification": "Login Issues",
        "channel": "web",
    }
    args.update(overrides)
    return args


@pytest.fixture
def patched_tools(session, monkeypatch):
    """Point both tool modules at the rolled-back test session."""

    @asynccontextmanager
    async def fake_open_session():
        yield session

    class _FactoryCtx:
        async def __aenter__(self):
            return session

        async def __aexit__(self, *exc):
            return False

    # verification.py goes through _open_session, definitions.py calls the
    # factory directly. Patch both.
    monkeypatch.setattr(verification, "_open_session", fake_open_session)
    monkeypatch.setattr(definitions, "_session_factory", lambda: _FactoryCtx())


@pytest.fixture
def outbox(monkeypatch):
    """Catches the OTP mail so a test can read the code back."""
    box: list[dict] = []

    async def fake_send(receiver, code, *, ttl_minutes):
        box.append({"to": receiver, "code": code})
        return True

    monkeypatch.setattr(otp_service, "send_otp_email", fake_send)
    return box


@pytest.fixture
def zoho(monkeypatch):
    """Records what would have been filed, and files nothing."""
    filed: dict = {}

    class _FakeAdapter:
        async def create_ticket(self, ticket_request, session=None):
            filed["request"] = ticket_request
            return {"id": "ZOHO-555", "ticketNumber": "555", "status": "Open"}

    monkeypatch.setattr(definitions, "get_zoho_desk_adapter", lambda: _FakeAdapter())
    return filed


async def _verify(session, user: UserTable, outbox, thread_id: str = THREAD):
    """Walk a user through the real OTP flow so a test starts out verified."""
    await verification._request_otp_impl(user.user_national_id)
    return await verification._verify_otp_impl(
        user.user_national_id,
        outbox[-1]["code"],
        config={"configurable": {"thread_id": thread_id}},
    )


def refused(out: str) -> bool:
    """Did the tool refuse?

    The refusals do not share one prefix: the gate says "REFUSED: no ticket was
    created", the fabricated-field and unknown-sender paths say "TICKET NOT
    CREATED". Both mean the same thing to the caller, and a test that knew only
    one of them would pass while the other silently filed a ticket.
    """
    return "TICKET NOT CREATED" in out or "REFUSED" in out


# ---------------------------------------------------------------------------
# Not registered: straight through, no code
# ---------------------------------------------------------------------------


async def test_an_unregistered_id_opens_a_ticket_with_no_verification(
    session, patched_tools, zoho
):
    """Nobody can be sent a code we have no address for.

    Making a one-time submitter verify would mean mailing a code to an address
    that is not on any record, which is impossible, so the gate does not apply.
    """
    out = await definitions.create_ticket_tool.ainvoke(
        ticket_args(personal_id=UNREGISTERED_ID, **STRANGER), config=cfg()
    )

    assert "TICKET NOT CREATED" not in out
    assert "request" in zoho, "no ticket reached Zoho"


async def test_an_unregistered_submitters_own_details_are_used_as_given(
    session, patched_tools, zoho
):
    """There is no record to override them with, so they stand."""
    await definitions.create_ticket_tool.ainvoke(
        ticket_args(personal_id=UNREGISTERED_ID, **STRANGER), config=cfg()
    )

    filed = zoho["request"]
    assert filed.contact_name == "Sara Ali"
    assert filed.email == "sara.ali@example.com"
    assert filed.phone == "+201150009999"
    assert filed.personal_id == UNREGISTERED_ID


async def test_nothing_about_an_unregistered_submitter_is_stored_our_side(
    session, patched_tools, zoho
):
    """`users` is read-only. Their details live on the Zoho ticket and nowhere else."""
    before = await session.scalar(text("SELECT count(*) FROM users"))

    await definitions.create_ticket_tool.ainvoke(
        ticket_args(personal_id=UNREGISTERED_ID, **STRANGER), config=cfg()
    )

    after = await session.scalar(text("SELECT count(*) FROM users"))
    assert after == before

    landed = await session.scalar(
        text("SELECT count(*) FROM users WHERE user_national_id = :nid"),
        {"nid": UNREGISTERED_ID},
    )
    assert landed == 0


@pytest.mark.parametrize(
    "missing_field", ["contact_name", "email", "phone"], ids=["name", "email", "phone"]
)
async def test_an_unregistered_ticket_is_refused_when_a_detail_is_absent(
    session, patched_tools, zoho, missing_field
):
    """All three have to come from the user, because none can be looked up."""
    details = dict(STRANGER)
    details.pop(missing_field)

    out = await definitions.create_ticket_tool.ainvoke(
        ticket_args(personal_id=UNREGISTERED_ID, **details), config=cfg()
    )

    assert refused(out)
    assert "request" not in zoho


async def test_the_refusal_names_which_details_are_missing(
    session, patched_tools, zoho
):
    """A refusal the model cannot act on just becomes another guess."""
    out = await definitions.create_ticket_tool.ainvoke(
        ticket_args(personal_id=UNREGISTERED_ID, contact_name="Sara Ali"),
        config=cfg(),
    )

    assert refused(out)
    assert "email" in out.lower()
    assert "phone" in out.lower()


async def test_the_model_is_told_not_to_invent_the_missing_details(
    session, patched_tools, zoho
):
    """Left to itself a model fills the blanks rather than asking."""
    out = await definitions.create_ticket_tool.ainvoke(
        ticket_args(personal_id=UNREGISTERED_ID), config=cfg()
    )

    assert "invent" in out.lower() or "guess" in out.lower()


async def test_filler_details_are_refused_rather_than_filed(
    session, patched_tools, zoho
):
    """A model that cannot ask will pad the fields instead.

    Repeated-digit filler is the tell, and a ticket filed on it reaches nobody.
    """
    out = await definitions.create_ticket_tool.ainvoke(
        ticket_args(
            personal_id=UNREGISTERED_ID,
            contact_name="Sara Ali",
            email="sara.ali@example.com",
            phone="0000000000",
        ),
        config=cfg(),
    )

    assert refused(out)
    assert "request" not in zoho


# ---------------------------------------------------------------------------
# Registered and unproven: refused
# ---------------------------------------------------------------------------


async def test_a_registered_id_is_refused_without_proof(
    session, user: UserTable, patched_tools, zoho, outbox
):
    """Knowing somebody's national ID is not the same as being them."""
    out = await definitions.create_ticket_tool.ainvoke(
        ticket_args(personal_id=user.user_national_id, **STRANGER), config=cfg()
    )

    assert refused(out)
    assert "request" not in zoho


async def test_claiming_to_be_unregistered_does_not_skip_the_check(
    session, user: UserTable, patched_tools, zoho, outbox
):
    """A lookup decides, never the caller.

    The obvious bypass is to pass a registered ID with a stranger's details and
    hope the code takes the unregistered branch. It must not: `users` is checked
    first and the branch is chosen from what is on file.
    """
    out = await definitions.create_ticket_tool.ainvoke(
        ticket_args(personal_id=user.user_national_id, **STRANGER), config=cfg()
    )

    assert refused(out)


# ---------------------------------------------------------------------------
# Registered and proven: the record wins
# ---------------------------------------------------------------------------


async def test_a_verified_user_files_under_their_own_record(
    session, user: UserTable, patched_tools, zoho, outbox
):
    await _verify(session, user, outbox)

    out = await definitions.create_ticket_tool.ainvoke(
        ticket_args(personal_id=user.user_national_id), config=cfg()
    )

    assert "TICKET NOT CREATED" not in out
    filed = zoho["request"]
    assert filed.contact_name == f"{user.first_name} {user.last_name}"
    assert filed.email == user.email
    assert filed.phone == user.mobile_no


async def test_a_verified_user_cannot_redirect_the_reply_to_another_address(
    session, user: UserTable, patched_tools, zoho, outbox
):
    """The attack this rule exists to stop.

    Verify as yourself, then file a ticket carrying somebody else's email, and
    ITI's answer -- which may quote the ticket back -- goes to them. The record
    outranks anything typed into a chat window, so all three fields are dropped.
    """
    await _verify(session, user, outbox)

    await definitions.create_ticket_tool.ainvoke(
        ticket_args(personal_id=user.user_national_id, **STRANGER), config=cfg()
    )

    filed = zoho["request"]
    assert filed.email == user.email
    assert filed.email != STRANGER["email"]
    assert filed.contact_name != STRANGER["contact_name"]
    assert filed.phone != STRANGER["phone"]


async def test_being_verified_for_one_id_does_not_file_under_another(
    session, user: UserTable, other_user: UserTable, patched_tools, zoho, outbox
):
    """Proof is per person, not per conversation."""
    await _verify(session, user, outbox)

    out = await definitions.create_ticket_tool.ainvoke(
        ticket_args(personal_id=other_user.user_national_id), config=cfg()
    )

    assert refused(out)
    assert "request" not in zoho


async def test_a_registered_user_with_no_email_on_record_is_refused(
    session, patched_tools, zoho
):
    """There is nowhere to send the reply, so the ticket would be a dead end.

    Identity is proven by the caller's number here, not by a code. It has to be:
    `request_otp` mails the address on the record, so a user with no address can
    never pass the OTP gate at all, and this branch would be unreachable.
    """
    from tests.helpers import make_user

    phone = "+201150007777"
    row = make_user("29812121212121", mobile_no=phone, email=None)
    session.add(row)
    await session.flush()

    out = await definitions.create_ticket_tool.ainvoke(
        ticket_args(personal_id=row.user_national_id),
        config={"configurable": {"thread_id": THREAD, "caller_phone": phone}},
    )

    assert refused(out)
    assert "no email" in out.lower()
    assert "request" not in zoho


# ---------------------------------------------------------------------------
# Both doors agree
# ---------------------------------------------------------------------------


async def test_the_programmatic_door_refuses_an_unproven_registered_id(
    session, user: UserTable, patched_tools, zoho, outbox
):
    """`handle_create_ticket` must not be the lax way in.

    It signals a refusal by raising rather than by returning the text, so the
    two doors differ in shape even though they share `_resolve_contact`. What
    matters is that neither files the ticket.
    """
    with pytest.raises(definitions.ToolExecutionError) as caught:
        await definitions.handle_create_ticket(
            {"personal_id": user.user_national_id, **ticket_args(), **STRANGER},
            config=cfg(),
        )

    assert refused(str(caught.value))
    assert "request" not in zoho


async def test_the_programmatic_door_also_files_a_stranger_under_the_record(
    session, user: UserTable, patched_tools, zoho, outbox
):
    """Same discard rule on both doors, or one of them becomes the way round."""
    await _verify(session, user, outbox)

    await definitions.handle_create_ticket(
        {"personal_id": user.user_national_id, **ticket_args(), **STRANGER},
        config=cfg(),
    )

    filed = zoho["request"]
    assert filed.email == user.email
    assert filed.email != STRANGER["email"]
