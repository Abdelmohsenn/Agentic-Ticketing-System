import asyncio
import email
import html as html_lib
import imaplib
import logging
import re
import smtplib
from email.header import decode_header
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import parseaddr

from app.core.config import get_settings

logger = logging.getLogger(__name__)

ERROR_REPLY = (
    "<p>Sorry, something went wrong on our end. Please try again shortly.</p>"
)

# First strong character in a block picks RTL vs LTR. Without this, Arabic
# replies render as LTR: periods land on the left and mixed English terms
# shuffle through the sentence.
_BLOCK_OPEN_RE = re.compile(r"<(p|li|h2|h3|div)(\s[^>]*)?>", re.IGNORECASE)
_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_RLM = "\u200f"


def _with_dir_auto(html: str) -> str:
    """Put dir=auto on each block that does not already set dir."""

    def repl(match: re.Match[str]) -> str:
        tag, attrs = match.group(1), match.group(2) or ""
        if re.search(r"\bdir\s*=", attrs, re.IGNORECASE):
            return match.group(0)
        return f'<{tag} dir="auto"{attrs}>'

    return _BLOCK_OPEN_RE.sub(repl, html)


def _normalize_html_body(body: str) -> str:
    """Accept the agent's HTML body; strip markdown fences if it wrapped them."""
    text = (body or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:html)?\s*", "", text, count=1, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()
    if "<" in text and ">" in text:
        return _with_dir_auto(text)
    return _with_dir_auto(f"<p>{html_lib.escape(text)}</p>")


def _bidi_plain(text: str) -> str:
    """Mark Arabic lines RTL so plaintext clients do not LTR-shuffle them."""
    lines = []
    for line in text.split("\n"):
        if _ARABIC_RE.search(line) and not line.startswith(_RLM):
            lines.append(_RLM + line)
        else:
            lines.append(line)
    return "\n".join(lines)


def _html_to_plain(html_body: str) -> str:
    text = re.sub(r"(?i)<br\s*/?>", "\n", html_body)
    text = re.sub(r"(?i)</p>", "\n\n", text)
    text = re.sub(r"(?i)</li>", "\n", text)
    text = re.sub(r"<[^>]+>", "", text)
    return _bidi_plain(html_lib.unescape(text).strip())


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
    @staticmethod
    def reply_subject(subject: str) -> str:
        """"Re: X" — but never "Re: Re: X" once a thread gets going."""
        subject = (subject or "").strip()
        if not subject:
            return "Re: (no subject)"
        if subject.lower().startswith("re:"):
            return subject
        return f"Re: {subject}"

    def send_email(
        self,
        receiver_email: str,
        subject: str,
        body: str,
        *,
        in_reply_to: str | None = None,
        references: str | None = None,
    ) -> bool:
        """
        Send a multipart email. `body` is HTML from the mail agent.
        Returns True on success, False on failure.

        in_reply_to/references carry the incoming Message-ID so the reply is
        threaded under the original by the recipient's mail client, rather
        than showing up as an unrelated message.
        """
        html_body = _normalize_html_body(body)
        plain_body = _html_to_plain(html_body)
        msg = MIMEMultipart("alternative")
        msg["From"] = f"ITI Ticketing System - No Reply <{self.sender_email}>"
        msg["To"] = receiver_email
        msg["Subject"] = subject
        if in_reply_to:
            msg["In-Reply-To"] = in_reply_to
        if references:
            msg["References"] = references
        msg.attach(MIMEText(plain_body, "plain", "utf-8"))
        msg.attach(MIMEText(html_body, "html", "utf-8"))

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

                from_header = self._decode_mime_words(msg.get("From"))

                results.append(
                    {
                        "id": eid.decode(),
                        "from": from_header,
                        # The bare address, without the display name. Display
                        # names change between clients; the address is what
                        # stays stable enough to key a session on.
                        "from_address": parseaddr(from_header)[1].lower(),
                        "subject": self._decode_mime_words(msg.get("Subject")),
                        "body": self._get_email_body(msg).strip(),
                        "message_id": (msg.get("Message-ID") or "").strip(),
                        "in_reply_to": (msg.get("In-Reply-To") or "").strip(),
                        "references": (msg.get("References") or "").strip(),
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

    # ------------------------------------------------------------------
    # SESSIONS
    # ------------------------------------------------------------------

    @staticmethod
    def session_id_for(mail_item: dict) -> str:
        """Which conversation an incoming mail belongs to.

        A reply carries the thread's earlier Message-IDs in References (or at
        minimum In-Reply-To), so the first of those identifies the thread root
        and stays constant for every message in that thread. Keying on it means
        a reply continues the conversation while a fresh email starts a new
        one, which is what a sender sees in their own client.

        A first message has neither header, so its own Message-ID becomes the
        root that its replies will point back at. Falling back to the sender's
        address covers mail with no usable Message-ID at all -- rare, but it
        must not collapse every such sender into one shared session.
        """
        references = mail_item.get("references", "")
        if references:
            return f"mail:{references.split()[0]}"

        in_reply_to = mail_item.get("in_reply_to", "")
        if in_reply_to:
            return f"mail:{in_reply_to.split()[0]}"

        message_id = mail_item.get("message_id", "")
        if message_id:
            return f"mail:{message_id}"

        return f"mail-sender:{mail_item.get('from_address') or mail_item.get('from', '')}"

    @staticmethod
    def _reply_references(mail_item: dict) -> str:
        """The References header to put on our reply.

        RFC 5322: append the message being replied to onto whatever chain it
        already carried, so the whole thread stays walkable.
        """
        existing = mail_item.get("references", "")
        message_id = mail_item.get("message_id", "")
        parts = [p for p in (existing, message_id) if p]
        return " ".join(parts)

    async def reply_to(self, mail_item: dict, assistant) -> bool:
        """Answer one email with the assistant and send the reply.

        Returns True if a reply was sent. An assistant failure still sends
        something back -- the mail is already marked seen, so a silent return
        would drop the sender's question entirely.
        """
        session_id = self.session_id_for(mail_item)
        recipient = mail_item.get("from_address") or mail_item.get("from", "")
        if not recipient:
            logger.warning("Skipping mail %s: no usable sender address", mail_item.get("id"))
            return False

        question = mail_item.get("body", "").strip()
        if not question:
            # Nothing to answer -- an empty body would just make the agent
            # guess at what was asked.
            logger.info("Skipping mail %s from %s: empty body", mail_item.get("id"), recipient)
            return False

        logger.info("Answering mail %s from %s (session %s)", mail_item.get("id"), recipient, session_id)

        try:
            if getattr(assistant, "is_mail", False):
                answer = await assistant.answer_mail(
                    question,
                    session_id=session_id,
                    sender_email=recipient,
                    subject=mail_item.get("subject", ""),
                )
            else:
                answer = await assistant.answer(question, session_id=session_id, channel="email")
        except Exception:
            logger.exception("Assistant failed for session %s", session_id)
            answer = ERROR_REPLY

        # smtplib blocks; keep it off the event loop.
        return await asyncio.to_thread(
            self.send_email,
            recipient,
            self.reply_subject(mail_item.get("subject", "")),
            answer,
            in_reply_to=mail_item.get("message_id") or None,
            references=self._reply_references(mail_item) or None,
        )

    async def listen_for_new_emails(self, assistant, on_new_email=None):
        """
        Continuously poll the inbox for new unseen emails and answer each
        one with the assistant.
        """
        print(
            f"Listening for new emails on {self.sender_email} "
            f"every {self.check_interval_seconds}s..."
        )
        while True:
            # imaplib blocks too, so the poll itself also goes to a thread.
            new_emails = await asyncio.to_thread(self.fetch_unseen_emails)

            for mail_item in new_emails:
                if on_new_email:
                    on_new_email(mail_item)
                try:
                    await self.reply_to(mail_item, assistant)
                except Exception:
                    # One bad message must not end the poll loop.
                    logger.exception("Failed handling mail %s", mail_item.get("id"))

            await asyncio.sleep(self.check_interval_seconds)
