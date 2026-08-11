"""
scripts/test_zoho_integration.py

Simple script to test real Zoho Desk integration.
Creates a test ticket and then retrieves it.

Run with: uv run python scripts/test_zoho_integration.py
"""

import asyncio
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from app.ticketing import get_zoho_desk_adapter, TicketRequest, ZohoAdapterError


async def main():
    print("=" * 60)
    print("Zoho Desk Integration Test")
    print("=" * 60)

    try:
        adapter = get_zoho_desk_adapter()
        print(f"Adapter initialized (org_id: {adapter.org_id}, dc: {adapter.dc})")

        # Force a fresh token to ensure we're using the new refresh token
        print("Forcing token refresh...")
        token = await adapter.auth.force_refresh()
        print(f"Got fresh access token: {token[:20]}...")
    except Exception as e:
        print(f"Failed to initialize adapter: {e}")
        return

    # Create a test ticket
    test_ticket = TicketRequest(
        contact_name="Test User",
        email="test@example.com",
        phone="+201234567890",
        subject="[TEST] Integration Test Ticket",
        description="This is a test ticket created by the integration test script. Please ignore or delete.",
        program_name="Others",
        classification="Others",
        personal_id="12345678901234",
        channel="web",
    )

    print("\n--- Creating Test Ticket ---")
    print(f"Subject: {test_ticket.subject}")
    print(f"Contact: {test_ticket.contact_name} ({test_ticket.email})")

    try:
        # Create ticket (no session = no DB persistence)
        result = await adapter.create_ticket(test_ticket)

        ticket_id = result.get("id")
        ticket_number = result.get("ticketNumber")
        status = result.get("status")

        print(f"\nTicket created successfully!")
        print(f"  Ticket ID: {ticket_id}")
        print(f"  Ticket Number: {ticket_number}")
        print(f"  Status: {status}")

    except ZohoAdapterError as e:
        print(f"\nFailed to create ticket: {e}")
        return

    # Retrieve the ticket
    print("\n--- Retrieving Ticket ---")
    print(f"Fetching ticket ID: {ticket_id}")

    try:
        retrieved = await adapter.get_ticket(ticket_id)

        print(f"\nTicket retrieved successfully!")
        print(f"  ID: {retrieved.get('id')}")
        print(f"  Number: {retrieved.get('ticketNumber')}")
        print(f"  Subject: {retrieved.get('subject')}")
        print(f"  Status: {retrieved.get('status')}")
        print(f"  Created: {retrieved.get('createdTime')}")

    except ZohoAdapterError as e:
        print(f"\nFailed to retrieve ticket: {e}")
        return

    print("\n" + "=" * 60)
    print("Integration test completed successfully!")
    print("=" * 60)
    print(f"\nYou should now see ticket '{ticket_number}' in your Zoho Desk.")


if __name__ == "__main__":
    asyncio.run(main())