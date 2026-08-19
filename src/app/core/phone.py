"""One way to compare two Egyptian mobile numbers.

The same line reaches us written half a dozen ways, and every one of them is the
same person:

    01150000123        how people say it and how ITI's records hold it
    +201150000123      what a phone network hands over
    00201150000123     the same, dialled the old way
    0115 000 0123      how someone types it into a form
    ٠١١٥٠٠٠٠١٢٣        Arabic-Indic digits

Underneath all of that is one 10-digit number starting with 1. That is the only
part worth comparing, so everything else is thrown away: separators, the country
code, the trunk zero, the script the digits are written in.

Ten digits is not an arbitrary cut. An Egyptian mobile IS ten significant digits
(`1` then nine more), so taking the last ten cannot merge two different lines
into one. It is the whole number, with the dialling instructions removed.

This lives in `core` rather than next to `normalize_phone` because the
repository layer needs it too, and repositories must not import from the agent.
"""

from __future__ import annotations

import re

# Both the Arabic-Indic and the Extended Arabic-Indic ranges. Keypads and
# copy-paste from Arabic pages produce these constantly.
_ARABIC_INDIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")

# The significant part of an Egyptian mobile number.
PHONE_KEY_LENGTH = 10


def phone_key(value: str | None) -> str | None:
    """The last 10 digits of `value`, or None if there are not 10.

    None means "this cannot identify anybody" and must never be treated as a
    value to match on. Two records with no phone number are not the same person,
    so callers have to check for None rather than compare the result blindly.
    """
    if not value:
        return None

    digits = re.sub(r"\D", "", value.translate(_ARABIC_INDIC_DIGITS))
    if len(digits) < PHONE_KEY_LENGTH:
        return None

    return digits[-PHONE_KEY_LENGTH:]


def same_phone(left: str | None, right: str | None) -> bool:
    """True when both reduce to the same 10 digits.

    False when either is missing or too short, which is what stops a record with
    a blank phone column matching a call that arrived with no number.
    """
    left_key = phone_key(left)
    return left_key is not None and left_key == phone_key(right)
