"""Watch the Gmail inbox and reply to new mail. A manual script, not a test.

The name matters. `testpaths = ["tests"]` means pytest collects anything called
`test_*.py`, and collecting a file imports it, which runs everything at the top
level. Under the old name `test_listening_mail.py` the listener started during
collection and never stopped, so `uv run pytest` hung forever and no test in the
project could run. Same reasoning as `debug_retrieval.py` and
`manual_otp_check.py`. Do not rename it back.

Run it on purpose. It loops until you press Ctrl+C:

    uv run python tests/manual_mail_listener.py

Needs SENDER_EMAIL, SENDER_PASSWORD, IMAP_SERVER, IMAP_PORT and
CHECK_INTERVAL_SECONDS in .env.
"""

import sys
from pathlib import Path

# Allow running the file directly, without installing the package.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from app.channels.email.handler import EmailService  # noqa: E402


def main() -> int:
    service = EmailService()
    print(f"Listening on {service.sender_email}. Ctrl+C to stop.")

    try:
        service.listen_for_new_emails()
    except KeyboardInterrupt:
        print("\nStopped.")

    return 0


# The guard is the second half of the fix. Even if someone renames this file
# back to test_*.py, importing it will no longer start the listener.
if __name__ == "__main__":
    raise SystemExit(main())
