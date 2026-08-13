"""Walk the identity gate end to end against the real database. A manual script.

Named so pytest ignores it. It needs a live Postgres with a real user row, and
it sends a real OTP email, so it cannot be an automated test. The automated
versions live in tests/agent/test_verification_tools.py and use a rolled-back
session with the mailer stubbed out.

    uv run python tests/manual_gate_check.py
    uv run python tests/manual_gate_check.py --national-id 29801011234567

What it proves, in order:

    1. Asking for tickets with no verification is REFUSED.
    2. request_otp mails a code to the address on the record.
    3. The code verifies the conversation.
    4. The same query now returns the tickets.
    5. A different conversation is still REFUSED.

Step 3 reads the code straight out of otp_codes rather than your inbox. Codes
are stored in plain text on purpose, so this is the same value that was
emailed. That is a debugging convenience, not a way in: the gate itself still
went through the real service.

This replaces the old scripts/test_agent_tools.py, which predated the gate and
would now just print REFUSED four times.
"""

import argparse
import asyncio
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from sqlalchemy import text  # noqa: E402

from app.agent.tools._session import session_factory  # noqa: E402
from app.agent.tools.definitions import _get_tickets_from_db_impl  # noqa: E402
from app.agent.tools.verification import _request_otp_impl, _verify_otp_impl  # noqa: E402

THREAD = "manual-check-thread"
OTHER_THREAD = "manual-check-other-thread"
DEFAULT_NATIONAL_ID = "29801011234567"


def cfg(thread_id: str) -> dict:
    """A RunnableConfig shaped the way LangChain hands one to a tool."""
    return {"configurable": {"thread_id": thread_id}}


async def live_code(national_id: str) -> str | None:
    async with session_factory() as session:
        return await session.scalar(
            text(
                "SELECT code FROM otp_codes "
                "WHERE user_national_id = :nid AND consumed_at IS NULL "
                "ORDER BY otp_id DESC LIMIT 1"
            ),
            {"nid": national_id},
        )


def step(number: int, title: str) -> None:
    print(f"\n--- {number}. {title} ---")


async def main(national_id: str) -> int:
    step(1, "tickets before verifying (expect REFUSED)")
    before = await _get_tickets_from_db_impl(national_id, config=cfg(THREAD))
    print(before)
    if not before.startswith("REFUSED"):
        print("\nPROBLEM: the gate let this through. Stopping.")
        return 1

    step(2, "request a code")
    print(await _request_otp_impl(national_id))

    code = await live_code(national_id)
    if code is None:
        print("\nNo live code was stored. Is that national ID on file with an email?")
        return 1
    print(f"code read from the database: {code}")

    step(3, "verify")
    print(await _verify_otp_impl(national_id, code, config=cfg(THREAD)))

    step(4, "tickets after verifying (expect real data)")
    after = await _get_tickets_from_db_impl(national_id, config=cfg(THREAD))
    print(after)
    if after.startswith("REFUSED"):
        print("\nPROBLEM: still refused after a correct code.")
        return 1

    step(5, "a different conversation (expect REFUSED)")
    other = await _get_tickets_from_db_impl(national_id, config=cfg(OTHER_THREAD))
    print(other)
    if not other.startswith("REFUSED"):
        print("\nPROBLEM: verification leaked into another conversation.")
        return 1

    print("\nOK. The gate closed, opened for the right chat, and stayed shut for the other one.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--national-id", default=DEFAULT_NATIONAL_ID)
    args = parser.parse_args()

    raise SystemExit(asyncio.run(main(args.national_id)))
