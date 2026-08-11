from pathlib import Path
import sys

# Allow `python tests/test_otp.py` without installing the package.
_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from app.mail.otp import send_otp_email

test_receiver = "m7mdcena77@gmail.com"
result = send_otp_email(test_receiver)
if result:
    print(f"OTP generated for {test_receiver}: {result}")
else:
    print("OTP sending failed — see error above.")
