"""Send one real OTP email. A manual script, not a pytest test.

The name matters. `testpaths = ["tests"]` means pytest collects anything called
`test_*.py`, and everything here runs on import, so under the old name
`test_otp.py` a real email went out on every `uv run pytest`. Same reasoning as
`debug_retrieval.py`. Do not rename it back.

This checks the SMTP path only, no database involved. Run it on purpose:

    uv run python tests/manual_otp_check.py

Change RECEIVER below, or set OTP_TEST_RECEIVER in .env to override it without
editing this file.
"""

import asyncio
import os
import sys
from pathlib import Path

# Allow running the file directly, without installing the package.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from app.auth.otp_service import generate_code  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.mail.otp import MailNotConfiguredError, send_otp_email  # noqa: E402

RECEIVER = os.getenv("OTP_TEST_RECEIVER", "mohamedibrahiim14@gmail.com")


async def main() -> int:
    settings = get_settings()
    code = generate_code()

    print(f"sender   : {settings.sender_email}")
    print(f"smtp     : {settings.smtp_server}:{settings.smtp_port}")
    print(f"receiver : {RECEIVER}")
    print(f"code     : {code}\n")

    try:
        delivered = await send_otp_email(RECEIVER, code, ttl_minutes=settings.otp_ttl_minutes)
    except MailNotConfiguredError as exc:
        print(f"NOT CONFIGURED: {exc}")
        return 1

    if not delivered:
        print("FAILED. The reason was logged above.")
        return 1

    print(f"SENT. The code is {code}. Check the inbox, and the spam folder.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
