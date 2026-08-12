"""Shared test data builders.

Kept out of conftest so test modules can import them directly without pytest
importing conftest twice under two different module names.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from app.core.config import get_settings
from app.models import OtpCodeTable, UserTable
from app.rag.models import Document, DocumentChunk
from app.schemas import Ticket

EMBEDDING_DIM = get_settings().embedding_dim

# Egyptian national IDs are 14 digits. These are structurally plausible but
# fake. mobile_no carries a UNIQUE constraint, so each helper needs its own.
NATIONAL_ID = "29801011234567"
OTHER_NATIONAL_ID = "29905052345678"
MISSING_NATIONAL_ID = "00000000000000"

EMAIL = "nour.hassan@example.com"
OTHER_EMAIL = "omar.fathy@example.com"


def make_user(
    national_id: str = NATIONAL_ID,
    *,
    first_name: str = "Nour",
    last_name: str = "Hassan",
    mobile_no: str = "+201150000001",
    grad_date: date | None = None,
    email: str | None = EMAIL,
) -> UserTable:
    return UserTable(
        user_national_id=national_id,
        first_name=first_name,
        last_name=last_name,
        mobile_no=mobile_no,
        grad_date=grad_date,
        email=email,
    )


def utc_now() -> datetime:
    """Timezone-aware now. The timestamp columns are DateTime(timezone=True),
    and asyncpg rejects a naive datetime on those."""
    return datetime.now(timezone.utc)


def make_otp_code(
    national_id: str = NATIONAL_ID,
    *,
    code: str = "123456",
    sent_to: str = EMAIL,
    expires_in: timedelta = timedelta(minutes=5),
    expires_at: datetime | None = None,
) -> OtpCodeTable:
    """A code row. Pass a negative `expires_in` to build an already-dead one."""
    return OtpCodeTable(
        user_national_id=national_id,
        code=code,
        sent_to=sent_to,
        expires_at=expires_at if expires_at is not None else utc_now() + expires_in,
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


# ---------------------------------------------------------------------------
# Knowledge-base builders
# ---------------------------------------------------------------------------


def make_vector(*components: float, dim: int = EMBEDDING_DIM) -> list[float]:
    """Build a `dim`-wide vector from the leading components, zero-padded.

    Tests use unit vectors in the first few dimensions so cosine distance is
    exactly predictable: make_vector(1, 0) against make_vector(0, 1) has
    cosine distance 1.0, against itself 0.0, and against make_vector(0.8, 0.6)
    exactly 0.2.
    """
    if len(components) > dim:
        raise ValueError(f"{len(components)} components exceeds dim {dim}")
    return list(components) + [0.0] * (dim - len(components))


def make_document(
    source_path: str = "/kb/handbook.docx",
    *,
    title: str = "Handbook",
    content_hash: str = "a" * 64,
) -> Document:
    return Document(source_path=source_path, title=title, content_hash=content_hash)


def make_chunk(
    document_id,
    *,
    chunk_index: int = 0,
    content: str = "Applications open in September.",
    embedding: list[float] | None = None,
    metadata: dict | None = None,
) -> DocumentChunk:
    return DocumentChunk(
        document_id=document_id,
        chunk_index=chunk_index,
        content=content,
        embedding=embedding if embedding is not None else make_vector(1.0),
        chunk_metadata=metadata if metadata is not None else {},
    )
