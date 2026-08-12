"""
scripts/test_agent_tools.py

Test script to verify the agent tools work with the database.
Tests the get_tickets_from_db tool to retrieve tickets for a user.

Run with: uv run python scripts/test_agent_tools.py
"""

import asyncio
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from app.agent.tools.definitions import (
    _get_tickets_from_db_impl,
    _get_ticket_from_zoho_impl,
    get_tickets_from_db_tool,
)


async def test_get_tickets_from_db():
    """Test retrieving tickets from the database for a user."""
    print("=" * 60)
    print("Testing get_tickets_from_db Tool")
    print("=" * 60)

    # The national ID of the test user we created
    national_id = "12345678901234"

    print(f"\nQuerying tickets for user: {national_id}")

    try:
        # Test using the implementation directly
        result = await _get_tickets_from_db_impl(national_id=national_id)
        print(f"\nResult:\n{result}")

    except Exception as e:
        print(f"\nError: {e}")


async def test_get_ticket_from_zoho():
    """Test retrieving a specific ticket from Zoho."""
    print("\n" + "=" * 60)
    print("Testing get_ticket_from_zoho Tool")
    print("=" * 60)

    # Use a ticket ID from our earlier tests
    ticket_id = "1446267000000438001"

    print(f"\nQuerying ticket from Zoho: {ticket_id}")

    try:
        result = await _get_ticket_from_zoho_impl(ticket_id=ticket_id)
        print(f"\nResult:\n{result}")

    except Exception as e:
        print(f"\nError: {e}")


async def test_agent_invocation():
    """Test the full agent with a user query."""
    print("\n" + "=" * 60)
    print("Testing Full Agent Invocation")
    print("=" * 60)

    from app.agent.agent import agent

    national_id = "12345678901234"
    user_message = f"Show me all my tickets. My national ID is {national_id}"

    print(f"\nUser: {user_message}")

    try:
        response = await agent.ainvoke(
            {"messages": [{"role": "user", "content": user_message}]},
            config={"configurable": {"thread_id": "test-thread-1"}},
        )

        # Get the last assistant message
        last_message = response["messages"][-1]
        print(f"\nAgent: {last_message.content}")

    except Exception as e:
        print(f"\nError invoking agent: {e}")
        import traceback
        traceback.print_exc()


async def main():
    # Test database query tool directly
    await test_get_tickets_from_db()

    # Test Zoho query tool directly
    await test_get_ticket_from_zoho()

    # Test full agent
    await test_agent_invocation()

    print("\n" + "=" * 60)
    print("Tool tests completed!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())