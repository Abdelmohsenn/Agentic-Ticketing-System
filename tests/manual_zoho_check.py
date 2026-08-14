"""Create a real ticket in Zoho Desk, then read it back. A manual script.

Named so pytest ignores it. This cannot be an automated test: it calls the live
Zoho API with real credentials and leaves a real ticket in the Desk every time
it runs. The automated Zoho tests live in tests/unit/test_ticketing.py and mock
the adapter, so they need no credentials at all.

    uv run python tests/manual_zoho_check.py

Needs ZOHO_CLIENT_ID, ZOHO_CLIENT_SECRET, ZOHO_REFRESH_TOKEN, ZOHO_ORG_ID,
ZOHO_DEPARTMENT_ID and ZOHO_DC in .env. Get a refresh token with
scripts/get_zoho_refresh_token.py.

It creates the ticket with no database session, so nothing is written locally.
"""

import asyncio
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from app.ticketing import (
    TicketRequest,
    ZohoAdapterError,
    get_zoho_desk_adapter,
)

TEST_TICKET = TicketRequest(
    contact_name="Test User",
    email="test@example.com",
    phone="+201234567890",
    subject="[TEST] Integration Test Ticket",
    description="Created by tests/manual_zoho_check.py. Please ignore or delete.",
    program_name="Others",
    classification="Others",
    personal_id="12345678901234",
    channel="web",
)


async def main() -> int:
    try:
        adapter = get_zoho_desk_adapter()
        print(f"adapter ready (org {adapter.org_id}, dc {adapter.dc})")
        token = await adapter.auth.force_refresh()
        print(f"fresh access token: {token[:20]}...")
    except Exception as exc:
        print(f"FAILED to initialise the adapter: {exc}")
        return 1

    print(f"\ncreating: {TEST_TICKET.subject}")
    try:
        created = await adapter.create_ticket(TEST_TICKET)
    except ZohoAdapterError as exc:
        print(f"FAILED to create: {exc}")
        return 1

    ticket_id = created.get("id")
    print(f"  id     : {ticket_id}")
    print(f"  number : {created.get('ticketNumber')}")
    print(f"  status : {created.get('status')}")

    print(f"\nreading back {ticket_id}")
    try:
        found = await adapter.get_ticket(ticket_id)
    except ZohoAdapterError as exc:
        print(f"FAILED to retrieve: {exc}")
        return 1

    print(f"  subject: {found.get('subject')}")
    print(f"  status : {found.get('status')}")
    print(f"  created: {found.get('createdTime')}")

    print(f"\nOK. Ticket {created.get('ticketNumber')} is now in Zoho Desk.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
