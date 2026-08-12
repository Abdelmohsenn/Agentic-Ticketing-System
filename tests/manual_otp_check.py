"""Send one real OTP email. A manual script, not a pytest test.

The name matters. `testpaths = ["tests"]` means pytest collects anything called
`test_*.py`, and everything here runs on import, so under the old name
`test_otp.py` a real email went out on every `uv run pytest`. Same reasoning as
`debug_retrieval.py`. Do not rename it back.

Run it on purpose:

    uv run python tests/manual_otp_check.py

Change RECEIVER below, or set OTP_TEST_RECEIVER in .env to override it without
editing this file.
"""

import os
import sys
from pathlib import Path

# Allow running the file directly, without installing the package.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from app.mail.otp import send_otp_email  # noqa: E402

RECEIVER = os.getenv("OTP_TEST_RECEIVER", "mohamedibrahiim14@gmail.com")


def main() -> int:
    print(f"Sending an OTP to {RECEIVER} ...")

    otp = send_otp_email(RECEIVER)
    if otp is None:
        print("FAILED. The reason is printed above.")
        return 1

    print(f"SENT. The code is {otp}. Check the inbox, and the spam folder.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
