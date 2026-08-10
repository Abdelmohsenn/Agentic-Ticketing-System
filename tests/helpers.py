"""Shared test data builders.

Kept out of conftest so test modules can import them directly without pytest
importing conftest twice under two different module names.
"""

from __future__ import annotations

from datetime import date

from app.models import UserTable
from app.schemas import Ticket

# Egyptian national IDs are 14 digits. These are structurally plausible but
# fake. mobile_no carries a UNIQUE constraint, so each helper needs its own.
NATIONAL_ID = "29801011234567"
OTHER_NATIONAL_ID = "29905052345678"
MISSING_NATIONAL_ID = "00000000000000"


def make_user(
    national_id: str = NATIONAL_ID,
    *,
    first_name: str = "Nour",
    last_name: str = "Hassan",
    mobile_no: str = "+201150000001",
    grad_date: date | None = None,
) -> UserTable:
    return UserTable(
        user_national_id=national_id,
        first_name=first_name,
        last_name=last_name,
        mobile_no=mobile_no,
        grad_date=grad_date,
    )


def make_ticket(
    ticket_id: str = "ZOHO-1001",
    national_id: str = NATIONAL_ID,
    *,
    status: str = "open",
    category: str = "application",
    subject: str = "Cannot upload transcript",
    content: str = "The upload button does nothing.",
    source: str = "web",
    program_name: str | None = "Undergraduate 2026",
) -> Ticket:
    """A ticket shaped as it would arrive from Zoho Desk."""
    return Ticket(
        ticket_id=ticket_id,
        user_national_id=national_id,
        category=category,
        subject=subject,
        content=content,
        status=status,
        source=source,
        program_name=program_name,
    )
