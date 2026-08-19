"""The OTP gate on the ticket tools.

This is the security boundary, so the tests are written from the attacker's
side: knowing a national id, claiming to be verified, verifying as someone
else, reusing another chat's verification.

Both tool modules open their own session, so `patched_tools` points them at the
test session instead. Nothing here talks to Gmail: the mailer is swapped for a
list.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import timedelta

import pytest

from app.agent.tools import definitions, verification
from app.auth import otp_service
from app.models import UserTable
from tests.helpers import EMAIL, MISSING_NATIONAL_ID, utc_now

THREAD = "web-session-1"
OTHER_THREAD = "whatsapp-session-9"


def cfg(thread_id: str | None) -> dict:
    """A RunnableConfig the way LangChain hands one to a tool."""
    if thread_id is None:
        return {}
    return {"configurable": {"thread_id": thread_id}}


def _through_schema(raw_code: str) -> str:
    """Push a raw code through the tool's own validator, the way LangChain does
    before it calls the coroutine."""
    return verification.VerifyOtpInput(national_id="29801011234567", code=raw_code).code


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
    box: list[dict] = []

    async def fake_send(receiver, code, *, ttl_minutes):
        box.append({"to": receiver, "code": code})
        return True

    monkeypatch.setattr(otp_service, "send_otp_email", fake_send)
    return box


@pytest.fixture
def otp_settings(monkeypatch):
    from app.core.config import get_settings

    s = get_settings()
    monkeypatch.setattr(s, "otp_max_attempts", 3)
    monkeypatch.setattr(s, "otp_verified_ttl_minutes", 30)
    return s


class _FakeTicket:
    """Stands in for a Zoho ticket. get_my_tickets reads history straight from
    Zoho now, so there is no local row to seed -- the fake adapter below is
    the fixture the old local-DB `ticket` fixture used to be."""

    ticket_id = "ZOHO-42"
    subject = "Cannot upload transcript"


@pytest.fixture
def ticket(monkeypatch):
    fake = _FakeTicket()

    class _FakeAdapter:
        async def list_tickets_for_national_id(self, national_id, limit=10):
            return [
                {
                    "id": fake.ticket_id,
                    "ticketNumber": "42",
                    "status": "Open",
                    "subject": fake.subject,
                    "createdTime": "2026-01-01T00:00:00Z",
                    "resolution": None,
                }
            ]

    monkeypatch.setattr(definitions, "get_zoho_desk_adapter", lambda: _FakeAdapter())
    return fake


async def _verify(session, user, outbox, thread_id=THREAD):
    """Walk a user through the real flow so a test starts out verified."""
    await verification._request_otp_impl(user.user_national_id)
    return await verification._verify_otp_impl(
        user.user_national_id, outbox[-1]["code"], config=cfg(thread_id)
    )


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------


async def test_tickets_are_refused_without_verification(
    session, user: UserTable, ticket, patched_tools, otp_settings
):
    """Knowing the national id must not be enough. This is the hole the whole
    feature exists to close."""
    out = await definitions._get_my_tickets_impl(user.user_national_id, config=cfg(THREAD))

    assert out.startswith("REFUSED")
    # Nothing about the real ticket may leak, not even its existence.
    assert ticket.subject not in out
    assert ticket.ticket_id not in out


async def test_tickets_are_returned_once_verified(
    session, user: UserTable, ticket, patched_tools, otp_settings, outbox
):
    await _verify(session, user, outbox)

    out = await definitions._get_my_tickets_impl(user.user_national_id, config=cfg(THREAD))

    assert not out.startswith("REFUSED")
    assert ticket.ticket_id in out


async def test_a_missing_config_refuses(
    session, user: UserTable, ticket, patched_tools, otp_settings, outbox
):
    """Fail closed. A caller that forgets the config gets nothing, rather than
    every chat sharing one verification."""
    await _verify(session, user, outbox)

    assert (await definitions._get_my_tickets_impl(user.user_national_id)).startswith(
        "REFUSED"
    )
    assert (
        await definitions._get_my_tickets_impl(user.user_national_id, config=cfg(None))
    ).startswith("REFUSED")


async def test_another_chat_cannot_reuse_the_verification(
    session, user: UserTable, ticket, patched_tools, otp_settings, outbox
):
    """Verifying on the web widget must not unlock the same person's WhatsApp."""
    await _verify(session, user, outbox, thread_id=THREAD)

    out = await definitions._get_my_tickets_impl(
        user.user_national_id, config=cfg(OTHER_THREAD)
    )

    assert out.startswith("REFUSED")


async def test_being_verified_does_not_unlock_a_different_person(
    session, user: UserTable, other_user: UserTable, patched_tools, otp_settings, outbox
):
    """The gate is per person. Verifying as Nour must not read Omar's tickets
    from the same chat."""
    await _verify(session, user, outbox)

    out = await definitions._get_my_tickets_impl(
        other_user.user_national_id, config=cfg(THREAD)
    )

    assert out.startswith("REFUSED")


async def test_the_gate_closes_again_when_verification_expires(
    session, user: UserTable, ticket, patched_tools, otp_settings, outbox, monkeypatch
):
    """A chat left open on a shared machine must not stay unlocked forever."""
    await _verify(session, user, outbox)

    # Move the grant into the past rather than sleeping for half an hour.
    grant = await otp_service.otp_repo.get_verification(
        session, thread_id=THREAD, national_id=user.user_national_id
    )
    grant.verified_until = utc_now() - timedelta(minutes=1)
    await session.flush()

    out = await definitions._get_my_tickets_impl(user.user_national_id, config=cfg(THREAD))

    assert out.startswith("REFUSED")


async def test_the_legacy_handler_also_refuses(
    session, user: UserTable, ticket, patched_tools, otp_settings
):
    """execute_tool_call is a second way into the same function. It must not be
    a way around the gate.

    The handler raises rather than returning a refusal string: a Python caller
    that ignores a return value would carry on regardless, where an exception
    stops it.
    """
    with pytest.raises(definitions.ToolExecutionError, match="REFUSED"):
        await definitions.handle_get_my_tickets({"national_id": user.user_national_id})


# ---------------------------------------------------------------------------
# create_ticket sits behind the same gate
# ---------------------------------------------------------------------------


def _ticket_args(national_id: str) -> dict:
    return {
        "contact_name": "Mohamed Ibrahim",
        "email": "mohamed@example.com",
        "phone": "01150000123",
        "subject": "Cannot upload transcript",
        "description": "The upload button does nothing on the portal.",
        "program_name": "9-month",
        "classification": "Submit Issues",
        "personal_id": national_id,
    }


async def test_creating_a_ticket_is_refused_without_verification(
    session, user: UserTable, patched_tools, otp_settings
):
    """Opening a ticket in someone else's name is as damaging as reading
    theirs, so it sits behind the same gate."""
    out = await definitions.create_ticket_tool.ainvoke(
        _ticket_args(user.user_national_id), config=cfg(THREAD)
    )

    assert out.startswith("REFUSED")


async def test_creating_a_ticket_is_refused_with_no_config(
    session, user: UserTable, patched_tools, otp_settings
):
    out = await definitions._create_ticket_impl(**_normalised(user.user_national_id))

    assert out.startswith("REFUSED")


def _normalised(national_id: str) -> dict:
    """Ticket args as the schema would hand them to the impl."""
    validated = definitions.CreateTicketInput(**_ticket_args(national_id))
    return validated.model_dump()


async def test_the_national_id_is_optional_only_for_a_recognised_email_sender():
    """personal_id is optional in the schema now -- the email channel omits it
    on the first attempt and lets a recognised sender's address stand in for
    it (see _resolve_contact). That must not become a way to skip the gate:
    omitting it on any OTHER channel, where there is no sender address to
    identify anyone by, is still refused.
    """
    schema = definitions.CreateTicketInput.model_json_schema()
    assert "personal_id" not in schema["required"]

    args = _normalised("x")
    args["personal_id"] = None

    # The web/WhatsApp config shape: a thread id but no sender address, so
    # there is nothing to identify anyone by once personal_id is missing.
    out = await definitions._create_ticket_impl(**args, config=cfg(THREAD))
    assert out.startswith("TICKET NOT CREATED")


async def test_the_legacy_create_handler_also_refuses(
    session, user: UserTable, patched_tools, otp_settings
):
    with pytest.raises(definitions.ToolExecutionError, match="REFUSED"):
        await definitions.handle_create_ticket(_ticket_args(user.user_national_id))


async def test_a_verified_chat_can_open_a_ticket(
    session, user: UserTable, patched_tools, otp_settings, outbox, monkeypatch
):
    """The gate has to open, not just close.

    Every other create_ticket test here asserts a refusal, so a gate that
    refused unconditionally would pass all of them. Zoho is mocked, since this
    is about the gate and not the API call.
    """
    await _verify(session, user, outbox)

    called = {}

    class _FakeAdapter:
        async def create_ticket(self, ticket_request, session=None):
            called["personal_id"] = ticket_request.personal_id
            return {"id": "ZOHO-777", "ticketNumber": "777", "status": "Open"}

    monkeypatch.setattr(definitions, "get_zoho_desk_adapter", lambda: _FakeAdapter())

    out = await definitions.create_ticket_tool.ainvoke(
        _ticket_args(user.user_national_id), config=cfg(THREAD)
    )

    assert not out.startswith("REFUSED")
    assert "ZOHO-777" in out
    assert called["personal_id"] == user.user_national_id


# ---------------------------------------------------------------------------
# thread_id must come from the runtime, never from the model
# ---------------------------------------------------------------------------


def test_the_model_cannot_pass_a_thread_id():
    """If thread_id were in either schema, anyone could claim another chat's
    verification just by naming it."""
    for tool in (verification.request_otp_tool, verification.verify_otp_tool):
        assert "thread_id" not in tool.args
        assert "config" not in tool.args

    assert "thread_id" not in definitions.get_my_tickets_tool.args
    assert "config" not in definitions.get_my_tickets_tool.args


async def test_config_injection_reaches_the_tools(
    session, user: UserTable, ticket, patched_tools, otp_settings, outbox
):
    """Call the real tool objects, not the impl functions underneath them.

    DEFECT this covers: the impls were first annotated `config: RunnableConfig
    | None = None`. LangChain matches that annotation to decide whether to
    inject the runtime config, and the union form does not match, so config
    arrived as None and every tool refused. Every test here passed anyway,
    because they all called the impls directly and handed config over as a
    plain argument. Only a call through the tool catches it.
    """
    cfg_web = cfg(THREAD)

    await verification.request_otp_tool.ainvoke(
        {"national_id": user.user_national_id}, config=cfg_web
    )
    verdict = await verification.verify_otp_tool.ainvoke(
        {"national_id": user.user_national_id, "code": outbox[-1]["code"]},
        config=cfg_web,
    )
    assert "verified" in verdict.lower()

    out = await definitions.get_my_tickets_tool.ainvoke(
        {"national_id": user.user_national_id}, config=cfg_web
    )
    assert not out.startswith("REFUSED")
    assert ticket.ticket_id in out


async def test_the_tool_still_refuses_a_different_chat(
    session, user: UserTable, ticket, patched_tools, otp_settings, outbox
):
    """The same path as above, but the gate must still hold through the tool."""
    await verification.request_otp_tool.ainvoke(
        {"national_id": user.user_national_id}, config=cfg(THREAD)
    )
    await verification.verify_otp_tool.ainvoke(
        {"national_id": user.user_national_id, "code": outbox[-1]["code"]},
        config=cfg(THREAD),
    )

    out = await definitions.get_my_tickets_tool.ainvoke(
        {"national_id": user.user_national_id}, config=cfg(OTHER_THREAD)
    )
    assert out.startswith("REFUSED")


def test_thread_id_extraction_rejects_junk():
    assert verification.thread_id_from(None) is None
    assert verification.thread_id_from({}) is None
    assert verification.thread_id_from({"configurable": {}}) is None
    assert verification.thread_id_from({"configurable": {"thread_id": None}}) is None
    assert verification.thread_id_from({"configurable": {"thread_id": "  "}}) is None
    assert verification.thread_id_from({"configurable": {"thread_id": "web-1"}}) == "web-1"


def test_both_otp_tools_are_registered():
    """Without these two the gate can never open and ticket lookup is dead."""
    names = {t.name for t in definitions.tools}
    assert {"request_otp", "verify_otp", "get_my_tickets"} <= names


# ---------------------------------------------------------------------------
# The tools themselves
# ---------------------------------------------------------------------------


async def test_request_otp_takes_only_the_national_id(
    session, user: UserTable, patched_tools, otp_settings, outbox
):
    """No email field in the schema at all.

    If the model could pass one, an impostor would give their own address,
    receive the code, and verify as someone else. The address has to come from
    the record.
    """
    assert list(verification.request_otp_tool.args.keys()) == ["national_id"]

    out = await verification.request_otp_tool.ainvoke(
        {"national_id": user.user_national_id}, config=cfg(THREAD)
    )
    assert outbox[-1]["to"] == EMAIL
    assert EMAIL not in out
    assert "associated with your records" in out


async def test_request_otp_tells_the_truth_about_an_unknown_id(
    session, user: UserTable, patched_tools, otp_settings, outbox
):
    """No code, and no pretending one was sent."""
    out = await verification._request_otp_impl(MISSING_NATIONAL_ID)

    assert out == "This national ID has no record with us."
    assert "has been sent" not in out
    assert outbox == []


async def test_verify_otp_without_a_thread_refuses(
    session, user: UserTable, patched_tools, otp_settings, outbox
):
    await verification._request_otp_impl(user.user_national_id)

    out = await verification._verify_otp_impl(
        user.user_national_id, outbox[-1]["code"], config=None
    )

    assert "unavailable" in out.lower()
    assert not await otp_service.is_verified(
        session, thread_id=THREAD, national_id=user.user_national_id
    )


async def test_a_wrong_code_does_not_verify(
    session, user: UserTable, patched_tools, otp_settings, outbox
):
    await verification._request_otp_impl(user.user_national_id)

    await verification._verify_otp_impl(user.user_national_id, "000000", config=cfg(THREAD))

    assert not await otp_service.is_verified(
        session, thread_id=THREAD, national_id=user.user_national_id
    )


async def test_a_pasted_code_with_spaces_still_works(
    session, user: UserTable, patched_tools, otp_settings, outbox
):
    """People paste "482 913" straight out of the email."""
    await verification._request_otp_impl(user.user_national_id)
    code = outbox[-1]["code"]

    await verification._verify_otp_impl(
        user.user_national_id,
        _through_schema(f"{code[:3]} {code[3:]}"),
        config=cfg(THREAD),
    )

    assert await otp_service.is_verified(
        session, thread_id=THREAD, national_id=user.user_national_id
    )
