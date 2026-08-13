import email
import imaplib
import smtplib
import time
from email.header import decode_header
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from app.core.config import get_settings


class EmailService:
    """
    Handles sending emails (SMTP) and listening for new
    incoming emails (IMAP) on a single Gmail account.
    """

    def __init__(self, settings=None):
        # Read through Settings rather than os.getenv. Every value has a
        # default there, so a line missing from .env falls back instead of
        # raising TypeError on int(None) the moment this class is constructed.
        settings = settings or get_settings()

        self.sender_email = settings.sender_email
        self.sender_password = settings.sender_password

        self.smtp_server = settings.smtp_server
        self.smtp_port = settings.smtp_port

        self.imap_server = settings.imap_server
        self.imap_port = settings.imap_port

        self.check_interval_seconds = settings.check_interval_seconds

        if not self.sender_email or not self.sender_password:
            print("Warning: SENDER_EMAIL or SENDER_PASSWORD missing from environment (.env).")

    # ------------------------------------------------------------------
    # SENDING (SMTP)
    # ------------------------------------------------------------------
    def generate_mail_response(self, subject: str, body: str) -> tuple[str, str]:
        """
        Generate a response to email.
        """
        response_subject = f"Re: {subject}"
        response_body = "Thank you for your email. We will get back to you soon."
        return response_subject, response_body

    def send_email(self, receiver_email: str, subject: str, body: str) -> bool:
        """
        Send a plain text email.
        Returns True on success, False on failure.
        """
        msg = MIMEMultipart()
        msg["From"] = f"ITI Ticketing System - No Reply <{self.sender_email}>"
        msg["To"] = receiver_email
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "plain"))

        try:
            with smtplib.SMTP(self.smtp_server, self.smtp_port, timeout=10) as server:
                server.starttls()
                server.login(self.sender_email, self.sender_password)
                server.sendmail(self.sender_email, receiver_email, msg.as_string())
            print(f"Email sent successfully to {receiver_email}")
            return True
        except smtplib.SMTPAuthenticationError:
            print(
                "Failed to send email: authentication failed. Check SENDER_EMAIL/SENDER_PASSWORD "
                "(must be a Gmail App Password, not your normal password)."
            )
            return False
        except Exception as e:
            print(f"Failed to send email: {e}")
            return False

    # ------------------------------------------------------------------
    # LISTENING (IMAP)
    # ------------------------------------------------------------------

    @staticmethod
    def _decode_mime_words(s: str) -> str:
        """Decode subject/sender headers that may be MIME-encoded."""
        if not s:
            return ""
        decoded_parts = decode_header(s)
        return "".join(
            part.decode(enc or "utf-8") if isinstance(part, bytes) else part
            for part, enc in decoded_parts
        )

    @staticmethod
    def _get_email_body(msg) -> str:
        """Extract plain text body from an email message."""
        if msg.is_multipart():
            for part in msg.walk():
                content_type = part.get_content_type()
                disposition = str(part.get("Content-Disposition"))
                if content_type == "text/plain" and "attachment" not in disposition:
                    try:
                        return part.get_payload(decode=True).decode(errors="ignore")
                    except Exception:
                        continue
            return ""
        else:
            try:
                return msg.get_payload(decode=True).decode(errors="ignore")
            except Exception:
                return ""

    def fetch_unseen_emails(self) -> list:
        """Connect to Gmail via IMAP and return a list of unseen emails."""
        results = []

        if not self.sender_email or not self.sender_password:
            print("Missing SENDER_EMAIL or SENDER_PASSWORD — cannot check inbox.")
            return results

        try:
            mail = imaplib.IMAP4_SSL(self.imap_server, self.imap_port)
            mail.login(self.sender_email, self.sender_password)
            mail.select("inbox")

            status, data = mail.search(None, "UNSEEN")
            if status != "OK":
                mail.logout()
                return results

            email_ids = data[0].split()
            for eid in email_ids:
                # BODY.PEEK[] fetches without marking seen until we decide to.
                status, msg_data = mail.fetch(eid, "(BODY.PEEK[])")
                if status != "OK":
                    continue

                raw_email = msg_data[0][1]
                msg = email.message_from_bytes(raw_email)

                results.append(
                    {
                        "id": eid.decode(),
                        "from": self._decode_mime_words(msg.get("From")),
                        "subject": self._decode_mime_words(msg.get("Subject")),
                        "body": self._get_email_body(msg).strip(),
                    }
                )
                # Mark seen so the next poll does not pick it up again.
                mail.store(eid, "+FLAGS", "\\Seen")

            mail.logout()
        except imaplib.IMAP4.error as e:
            print(f"IMAP login/search failed: {e}")
        except Exception as e:
            print(f"Error fetching emails: {e}")

        return results

    def listen_for_new_emails(self, on_new_email=None):
        """
        Continuously poll the inbox for new unseen emails.

        on_new_email: optional callback function called with each new
        email dict ({"id", "from", "subject", "body"}). If not provided,
        emails are just printed to console.
        """
        print(
            f"Listening for new emails on {self.sender_email} "
            f"every {self.check_interval_seconds}s..."
        )
        while True:
            # Only the emails from this poll — never re-process old ones.
            new_emails = self.fetch_unseen_emails()
            for mail_item in new_emails:
                if on_new_email:
                    on_new_email(mail_item)
                response_subject, response_body = self.generate_mail_response(
                    mail_item["subject"], mail_item["body"]
                )
                self.send_email(mail_item["from"], response_subject, response_body)

            time.sleep(self.check_interval_seconds)
