from pathlib import Path
import sys

# Allow `python tests/test_otp.py` without installing the package.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from app.channels.email.handler import EmailService

email_service = EmailService()
email_service.listen_for_new_emails()