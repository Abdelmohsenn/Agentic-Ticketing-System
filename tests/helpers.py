"""Shared test data builders.

Kept out of conftest so test modules can import them directly without pytest
importing conftest twice under two different module names.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

from app.core.config import get_settings
from app.models import InquiryTable, OtpCodeTable, UserSummaryTable, UserTable
from app.rag.models import Document, DocumentChunk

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
    return datetime.now(UTC)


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


def make_inquiry(
    *,
    thread_id: str = "web-thread-1",
    question: str = "When do applications open?",
    answer: str = "Applications open in September.",
    channel: str | None = "web",
    is_inquiry: bool | None = True,
    chunks_found: int | None = 3,
    escalated: bool = False,
    tools_used: list[str] | None = None,
    asked_at: datetime | None = None,
) -> InquiryTable:
    """One audit row.

    `asked_at` is settable and every ordering test must set it. The column
    defaults to `now()`, and in Postgres that is the time the *transaction*
    started -- so rows written inside one test share a timestamp to the
    microsecond and come back in arbitrary order.
    """
    row = InquiryTable(
        thread_id=thread_id,
        question=question,
        answer=answer,
        channel=channel,
        is_inquiry=is_inquiry,
        chunks_found=chunks_found,
        escalated=escalated,
        tools_used=tools_used,
    )
    if asked_at is not None:
        row.asked_at = asked_at
    return row


def make_user_summary(
    national_id: str = NATIONAL_ID,
    *,
    summary: str = "Asked twice about the 9-month track and once about fees.",
) -> UserSummaryTable:
    return UserSummaryTable(user_national_id=national_id, summary=summary)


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
