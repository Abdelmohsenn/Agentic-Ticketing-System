"""The ticket flow end to end, with every internal component real.

The unit suites each hold one piece: `test_verification_tools.py` holds the OTP
gate, `test_create_ticket_gate.py` holds the split gate, `test_zoho_history.py`
holds the history lookup. All of them pass while the pieces still fail to line
up, because each one stubs the neighbour it does not care about.

This file stubs nothing internal. One conversation walks the whole documented
path -- check the ID, get a code, send it back, open a ticket, read it again --
against a real Postgres, the real repositories, the real OTP service and the
real tool layer. Only two things are faked, and both are outside the process:

  the mailer  -- otherwise every run sends real email;
  Zoho HTTP   -- via httpx.MockTransport, so the adapter's own request handling
                 still runs for real against responses this file controls.

What this catches that the unit suites cannot: a code that verifies but does not
unlock creation, a ticket filed under the wrong id, a verification that does not
carry from one tool to the next, and a history lookup that cannot find the
ticket the same conversation just opened.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import httpx
import pytest

from app.agent.tools import definitions, verification
from app.auth import otp_service
from app.models import UserTable
from app.ticketing.zoho import adapter as zoho_adapter
from tests.helpers import make_user

pytestmark = pytest.mark.asyncio

THREAD = "integration-thread-1"
OTHER_THREAD = "integration-thread-2"

UNREGISTERED_ID = "29704049876543"


# ---------------------------------------------------------------------------
# The world outside the process
# ---------------------------------------------------------------------------


@pytest.fixture
def outbox(monkeypatch):
    """Every OTP email that would have been sent."""
    box: list[dict] = []

    async def fake_send(receiver, code, *, ttl_minutes):
        box.append({"to": receiver, "code": code})
        return True

    monkeypatch.setattr(otp_service, "send_otp_email", fake_send)
    return box


@pytest.fixture
def zoho(monkeypatch):
    """A Zoho Desk that remembers what was filed and can hand it back.

    Deliberately stateful rather than a stub returning fixed JSON: the point of
    this file is that the ticket the flow creates is the ticket the flow can
    then read, so the fake has to actually store it.
    """
    filed: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path

        if request.method == "POST" and path.endswith("/tickets"):
            import json

            body = json.loads(request.content)
            ticket = {
                "id": f"ZOHO-{len(filed) + 1}",
                "ticketNumber": str(900 + len(filed)),
                "status": "Open",
                "subject": body.get("subject"),
                "cf": body.get("cf", {}),
            }
            filed.append(ticket)
            return httpx.Response(200, json=ticket)

        if path.endswith("/resolution"):
            return httpx.Response(204)

        if path.endswith("/tickets/search"):
            wanted = request.url.params.get("customField1", "")
            national_id = wanted.split(":", 1)[-1]
            matching = [
                t for t in filed if t["cf"].get("cf_personal_id") == national_id
            ]
            if not matching:
                return httpx.Response(204)
            return httpx.Response(200, json={"data": matching})

        # Contact lookup / creation, which create_ticket does first.
        if "contacts" in path:
            if request.method == "POST":
                return httpx.Response(200, json={"id": "CONTACT-1"})
            return httpx.Response(200, json={"data": [{"id": "CONTACT-1"}]})

        return httpx.Response(200, json={})

    real_client = httpx.AsyncClient

    def _client(*args, **kwargs):
        kwargs.pop("timeout", None)
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(zoho_adapter.httpx, "AsyncClient", _client)
    monkeypatch.setattr(zoho_adapter, "BASE_BACKOFF_SECONDS", 0.0)

    class _FakeAuth:
        async def auth_header(self) -> dict:
            return {"Authorization": "Zoho-oauthtoken fake"}

        async def force_refresh(self) -> str:
            return "fake"

    monkeypatch.setattr(zoho_adapter, "get_zoho_auth", lambda: _FakeAuth())
    monkeypatch.setattr(
        definitions,
        "get_zoho_desk_adapter",
        lambda: zoho_adapter.ZohoDeskAdapter(
            dc="com", org_id="org-1", auth_manager=_FakeAuth()
        ),
    )
    return filed


@pytest.fixture
def wired(session, monkeypatch):
    """Point every tool module at the rolled-back test session."""

    @asynccontextmanager
    async def fake_open_session():
        yield session

    class _FactoryCtx:
        async def __aenter__(self):
            return session

        async def __aexit__(self, *exc):
            return False

    monkeypatch.setattr(verification, "_open_session", fake_open_session)
    monkeypatch.setattr(definitions, "_session_factory", lambda: _FactoryCtx())


def cfg(thread_id: str = THREAD) -> dict:
    return {"configurable": {"thread_id": thread_id}}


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


# ---------------------------------------------------------------------------
# The documented happy path, in order, in one conversation
# ---------------------------------------------------------------------------


async def test_a_registered_user_walks_the_whole_flow(
    session, user: UserTable, wired, outbox, zoho
):
    """Check the ID, get a code, send it back, open a ticket, read it again.

    Every step uses the tool the model would call, in the order the system
    prompt tells it to, and each step's result is what unlocks the next.
    """
    national_id = user.user_national_id

    # 1. The ID alone. It must reveal nothing about the person.
    checked = await definitions.check_national_id_tool.ainvoke(
        {"national_id": national_id}, config=cfg()
    )
    assert user.email not in checked
    assert user.first_name not in checked

    # 2. Reading history is refused until a code has been passed.
    before = await definitions.get_my_tickets_tool.ainvoke(
        {"national_id": national_id}, config=cfg()
    )
    assert "REFUSED" in before or "not verified" in before.lower()

    # 3. The code goes to the address on the record, which we never supplied.
    await verification.request_otp_tool.ainvoke(
        {"national_id": national_id}, config=cfg()
    )
    assert outbox[-1]["to"] == user.email

    # 4. Send it back.
    verdict = await verification.verify_otp_tool.ainvoke(
        {"national_id": national_id, "code": outbox[-1]["code"]}, config=cfg()
    )
    assert "verified" in verdict.lower()

    # 5. Now the ticket opens, filed under the record.
    created = await definitions.create_ticket_tool.ainvoke(
        ticket_args(personal_id=national_id), config=cfg()
    )
    assert "TICKET NOT CREATED" not in created
    assert "REFUSED" not in created
    assert len(zoho) == 1

    # 6. And the same conversation can now read that ticket back.
    history = await definitions.get_my_tickets_tool.ainvoke(
        {"national_id": national_id}, config=cfg()
    )
    assert "Cannot log in to the portal" in history


async def test_the_ticket_that_was_filed_is_the_one_that_is_read_back(
    session, user: UserTable, wired, outbox, zoho
):
    """The join between creating and reading is `cf_personal_id`.

    If create stamps one value and the history search looks for another, both
    unit suites still pass and the user is told they have no tickets.
    """
    national_id = user.user_national_id

    await verification.request_otp_tool.ainvoke(
        {"national_id": national_id}, config=cfg()
    )
    await verification.verify_otp_tool.ainvoke(
        {"national_id": national_id, "code": outbox[-1]["code"]}, config=cfg()
    )
    await definitions.create_ticket_tool.ainvoke(
        ticket_args(personal_id=national_id), config=cfg()
    )

    assert zoho[0]["cf"]["cf_personal_id"] == national_id

    history = await definitions.get_my_tickets_tool.ainvoke(
        {"national_id": national_id}, config=cfg()
    )
    assert zoho[0]["ticketNumber"] in history


async def test_a_verified_conversation_can_open_more_than_one_ticket(
    session, user: UserTable, wired, outbox, zoho
):
    """Verification lasts the conversation, not a single call."""
    national_id = user.user_national_id

    await verification.request_otp_tool.ainvoke(
        {"national_id": national_id}, config=cfg()
    )
    await verification.verify_otp_tool.ainvoke(
        {"national_id": national_id, "code": outbox[-1]["code"]}, config=cfg()
    )

    await definitions.create_ticket_tool.ainvoke(
        ticket_args(personal_id=national_id, subject="First issue"), config=cfg()
    )
    await definitions.create_ticket_tool.ainvoke(
        ticket_args(personal_id=national_id, subject="Second issue"), config=cfg()
    )

    assert len(zoho) == 2

    history = await definitions.get_my_tickets_tool.ainvoke(
        {"national_id": national_id}, config=cfg()
    )
    assert "First issue" in history
    assert "Second issue" in history


# ---------------------------------------------------------------------------
# The unregistered path, which never touches the OTP service at all
# ---------------------------------------------------------------------------


async def test_an_unregistered_submitter_goes_from_nothing_to_a_ticket(
    session, wired, outbox, zoho
):
    """No code is sent, and nothing about them is stored our side."""
    checked = await definitions.check_national_id_tool.ainvoke(
        {"national_id": UNREGISTERED_ID}, config=cfg()
    )
    assert checked  # the tool says which case applies

    created = await definitions.create_ticket_tool.ainvoke(
        ticket_args(
            personal_id=UNREGISTERED_ID,
            contact_name="Sara Ali",
            email="sara.ali@example.com",
            phone="+201150009999",
        ),
        config=cfg(),
    )

    assert "TICKET NOT CREATED" not in created
    assert len(zoho) == 1
    assert outbox == [], "an unregistered submitter must never be mailed a code"

    from sqlalchemy import text

    stored = await session.scalar(
        text("SELECT count(*) FROM users WHERE user_national_id = :nid"),
        {"nid": UNREGISTERED_ID},
    )
    assert stored == 0


async def test_an_unregistered_submitter_still_cannot_read_history(
    session, wired, outbox, zoho
):
    """Creating without a code does not imply reading without one.

    Opening a ticket reveals nothing back; reading history hands over real
    personal data, so it needs a code no matter who is asking.
    """
    await definitions.create_ticket_tool.ainvoke(
        ticket_args(
            personal_id=UNREGISTERED_ID,
            contact_name="Sara Ali",
            email="sara.ali@example.com",
            phone="+201150009999",
        ),
        config=cfg(),
    )

    history = await definitions.get_my_tickets_tool.ainvoke(
        {"national_id": UNREGISTERED_ID}, config=cfg()
    )

    assert "REFUSED" in history or "not verified" in history.lower()


# ---------------------------------------------------------------------------
# The boundaries hold across the whole flow, not just inside one tool
# ---------------------------------------------------------------------------


async def test_verification_does_not_leak_into_another_conversation(
    session, user: UserTable, wired, outbox, zoho
):
    """A second chat that knows the same ID starts from zero.

    This is the cross-tool version of the check: the first thread verifies AND
    opens a ticket, so there is real history for the second one to steal.
    """
    national_id = user.user_national_id

    await verification.request_otp_tool.ainvoke(
        {"national_id": national_id}, config=cfg(THREAD)
    )
    await verification.verify_otp_tool.ainvoke(
        {"national_id": national_id, "code": outbox[-1]["code"]}, config=cfg(THREAD)
    )
    await definitions.create_ticket_tool.ainvoke(
        ticket_args(personal_id=national_id), config=cfg(THREAD)
    )

    # A different thread, same national id, no code of its own.
    stolen = await definitions.get_my_tickets_tool.ainvoke(
        {"national_id": national_id}, config=cfg(OTHER_THREAD)
    )
    assert "Cannot log in to the portal" not in stolen

    blocked = await definitions.create_ticket_tool.ainvoke(
        ticket_args(personal_id=national_id), config=cfg(OTHER_THREAD)
    )
    assert "REFUSED" in blocked or "TICKET NOT CREATED" in blocked
    assert len(zoho) == 1, "the second thread filed a ticket it should not have"


async def test_verifying_as_one_person_does_not_open_another_persons_flow(
    session, user: UserTable, other_user: UserTable, wired, outbox, zoho
):
    """Proof is per person. One thread, two IDs, only one of them unlocked."""
    await verification.request_otp_tool.ainvoke(
        {"national_id": user.user_national_id}, config=cfg()
    )
    await verification.verify_otp_tool.ainvoke(
        {"national_id": user.user_national_id, "code": outbox[-1]["code"]},
        config=cfg(),
    )

    blocked = await definitions.create_ticket_tool.ainvoke(
        ticket_args(personal_id=other_user.user_national_id), config=cfg()
    )

    assert "REFUSED" in blocked or "TICKET NOT CREATED" in blocked
    assert zoho == []


async def test_a_wrong_code_leaves_the_whole_flow_shut(
    session, user: UserTable, wired, outbox, zoho
):
    """A failed verification must not half-open anything downstream."""
    national_id = user.user_national_id

    await verification.request_otp_tool.ainvoke(
        {"national_id": national_id}, config=cfg()
    )
    await verification.verify_otp_tool.ainvoke(
        {"national_id": national_id, "code": "000000"}, config=cfg()
    )

    blocked = await definitions.create_ticket_tool.ainvoke(
        ticket_args(personal_id=national_id), config=cfg()
    )
    assert "REFUSED" in blocked or "TICKET NOT CREATED" in blocked

    history = await definitions.get_my_tickets_tool.ainvoke(
        {"national_id": national_id}, config=cfg()
    )
    assert "REFUSED" in history or "not verified" in history.lower()

    assert zoho == []


# ---------------------------------------------------------------------------
# The email channel, where the address is the proof
# ---------------------------------------------------------------------------


async def test_a_known_sender_opens_a_ticket_with_nothing_asked_for(
    session, wired, outbox, zoho
):
    """No ID, no name, no code -- the envelope sender is the whole check.

    Everything on the ticket has to come off the record, including the national
    id, which the caller never supplied.
    """
    row = make_user("29806061111111", mobile_no="+201150004444", email="known@example.com")
    session.add(row)
    await session.flush()

    created = await definitions.create_ticket_tool.ainvoke(
        ticket_args(channel="email"),
        config={"configurable": {"thread_id": THREAD, "sender_email": "known@example.com"}},
    )

    assert "TICKET NOT CREATED" not in created
    assert len(zoho) == 1
    assert zoho[0]["cf"]["cf_personal_id"] == row.user_national_id
    assert outbox == [], "no code is ever sent on the email channel"


async def test_a_stranger_writing_about_someone_elses_id_is_turned_away(
    session, user: UserTable, wired, outbox, zoho
):
    """The masked-address refusal, reached through the real tool.

    Someone who knows a national id writes in from their own address. They are
    told which address owns it, masked, and no code is offered.
    """
    refusal = await definitions.create_ticket_tool.ainvoke(
        ticket_args(personal_id=user.user_national_id, channel="email"),
        config={
            "configurable": {
                "thread_id": THREAD,
                "sender_email": "attacker@example.com",
            }
        },
    )

    assert "TICKET NOT CREATED" in refusal
    assert user.email not in refusal, "the full address was revealed"
    assert "*" in refusal, "the owning address should be named but masked"
    assert zoho == []
    assert outbox == []
