# import resend
# import random
# import os
# from dotenv import load_dotenv

# load_dotenv()

# resend.api_key = os.getenv("RESEND_API_KEY")
# SENDER_EMAIL = os.getenv("SENDER_EMAIL")  


# def generate_otp(length=6):
#     """Generate a numeric OTP of given length."""
#     return ''.join(str(random.randint(0, 9)) for _ in range(length))


# def send_otp_email(receiver_email):
#     """Send an OTP to the given email address. Returns the OTP on success, None on failure."""
#     otp = generate_otp()
#     subject = "Your OTP Code"
#     body = f"Your OTP code is: {otp} \n\nThis code will expire in 5 minutes. Do not share it with anyone."

#     try:
#         resend.Emails.send({
#             "from": f"Ticketing System <{SENDER_EMAIL}>",
#             "to": receiver_email,
#             "subject": subject,
#             "text": body,
#         })
#         print(f"OTP sent successfully to {receiver_email}")
#         return otp
#     except Exception as e:
#         print(f"Failed to send OTP: {e}")
#         return None


import smtplib
import random
import os
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from dotenv import load_dotenv

load_dotenv()

SENDER_EMAIL = os.getenv("SENDER_EMAIL")
SENDER_PASSWORD = os.getenv("SENDER_PASSWORD")
SMTP_SERVER = os.getenv("SMTP_SERVER", "smtp.gmail.com")
SMTP_PORT = int(os.getenv("SMTP_PORT", 587))


def generate_otp(length: int = 6) -> str:
    """Generate a numeric OTP of given length."""
    return ''.join(str(random.randint(0, 9)) for _ in range(length))


def send_otp_email(receiver_email: str):
    """
    Generate an OTP and send it to receiver_email via Gmail SMTP.
    Returns the OTP string on success, or None on failure.
    """
    if not SENDER_EMAIL or not SENDER_PASSWORD:
        print("Missing SENDER_EMAIL or SENDER_PASSWORD in environment (.env) — cannot send email.")
        return None

    otp = generate_otp()
    subject = "[ITI Ticketing System] Your verification code"
    body = (
        f"Your OTP code is: {otp}\n\n"
        "This code will expire in 5 minutes. Do not share it with anyone.\n\n"
        "This is an automated message — please do not reply to this email."
    )

    msg = MIMEMultipart()
    msg["From"] = f"ITI Ticketing System - No Reply <{SENDER_EMAIL}>"
    msg["To"] = receiver_email
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))

    try:
        with smtplib.SMTP(SMTP_SERVER, SMTP_PORT, timeout=10) as server:
            server.starttls()
            server.login(SENDER_EMAIL, SENDER_PASSWORD)
            server.sendmail(SENDER_EMAIL, receiver_email, msg.as_string())
        print(f"OTP sent successfully to {receiver_email}")
        return otp
    except smtplib.SMTPAuthenticationError:
        print("Failed to send OTP: authentication failed. Check SENDER_EMAIL/SENDER_PASSWORD "
              "(must be a Gmail App Password, not your normal password).")
        return None
    except Exception as e:
        print(f"Failed to send OTP: {e}")
        return None



    