"""Who is on the other end, resolved from the number they arrived on.

Channel-neutral on purpose. Voice gets a number from caller ID and WhatsApp
gets one from Meta's webhook, but both are asking the same question -- is this
number on ITI's records, and whose is it -- so the answer lives here rather
than in either channel.

Resolved up front rather than inside a tool, for two reasons. The greeting can
use their name, and someone we cannot identify can be told what this channel
cannot do in the first sentence instead of after a wasted minute describing a
problem we were never going to file.

Matching is on the last 10 digits, so every way of writing one number finds the
same person: `01150000123`, `+201150000123`, `0115 000 0123`, `٠١١٥٠٠٠٠١٢٣`.
See `app.core.phone`.

What they hear does not change either way. They are never told whether they
were found, because someone who can tell the difference can test numbers that
are not theirs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from app.core.container import get_container
from app.core.phone import phone_key
from app.repositories import users as user_repo

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Caller:
    """The person we are talking to, as far as ITI's records know them.

    `phone` is the raw number the message or call arrived on, kept as the
    transport gave it. It is the only field the tools trust; the rest of this
    object is convenience for the greeting.
    """

    phone: str | None = None
    national_id: str | None = None
    first_name: str = ""
    last_name: str = ""

    @property
    def is_known(self) -> bool:
        return self.national_id is not None

    @property
    def full_name(self) -> str:
        return f"{self.first_name} {self.last_name}".strip()


async def resolve_caller(raw_phone: str | None) -> Caller:
    """Look up whoever is calling from `raw_phone`.

    An absent or unmatched number is not an error. It produces a Caller with no
    national id, which is what the prompt and the ticket gate both read as
    "cannot open a ticket, can still answer questions".
    """
    phone = (raw_phone or "").strip()

    # Short of 10 digits there is nothing to match on, so the lookup is skipped
    # rather than run against a key that would match arbitrary rows.
    if phone_key(phone) is None:
        logger.info("Contact arrived with no usable phone number")
        return Caller(phone=phone or None)

    async with get_container().session() as session:
        user = await user_repo.get_user_by_phone(session, phone)

    if user is None:
        logger.info("Contact from an unrecognised number")
        return Caller(phone=phone)

    logger.info("Contact from %s, on record", user.user_national_id)
    return Caller(
        phone=phone,
        national_id=user.user_national_id,
        first_name=user.first_name,
        last_name=user.last_name,
    )
