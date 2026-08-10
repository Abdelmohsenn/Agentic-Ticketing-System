"""Schema-level guarantees for the knowledge-base tables.

Companion to tests/test_schema_constraints.py, which covers the ticketing side.
Same approach: bypass the ORM where it would emulate the database's behaviour,
and use raw SQL for cascades so it is `ON DELETE CASCADE` being asserted rather
than SQLAlchemy's in-Python cascade.
"""

from __future__ import annotations

import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, StatementError
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag.models import Document, DocumentChunk
from app.repositories.errors import (
    FOREIGN_KEY_VIOLATION,
    NOT_NULL_VIOLATION,
    UNIQUE_VIOLATION,
    sqlstate,
)
from tests.helpers import EMBEDDING_DIM, make_chunk, make_document, make_vector

# A real UUID object, not a string — the column is UUID-typed and asyncpg
# raises a DataError rather than a FK violation if handed a str.
MISSING_UUID = uuid.UUID("00000000-0000-0000-0000-000000000000")


async def _expect_integrity_error(session: AsyncSession, row: object) -> IntegrityError:
    with pytest.raises(IntegrityError) as exc_info:
        async with session.begin_nested():
            session.add(row)
            await session.flush()

    return exc_info.value


async def _count(session: AsyncSession, table: str) -> int:
    return (await session.execute(text(f"SELECT count(*) FROM {table}"))).scalar_one()


# ---------------------------------------------------------------------------
# NOT NULL
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("column", ["source_path", "title", "content_hash"])
async def test_documents_required_columns_reject_null(
    session: AsyncSession, column: str
) -> None:
    row = make_document()
    setattr(row, column, None)

    exc = await _expect_integrity_error(session, row)
    assert sqlstate(exc) == NOT_NULL_VIOLATION


@pytest.mark.parametrize("column", ["content", "embedding", "chunk_index"])
async def test_chunks_required_columns_reject_null(
    session: AsyncSession, document: Document, column: str
) -> None:
    row = make_chunk(document.id)
    setattr(row, column, None)

    exc = await _expect_integrity_error(session, row)
    assert sqlstate(exc) == NOT_NULL_VIOLATION


async def test_chunk_metadata_rejects_null(
    session: AsyncSession, document: Document
) -> None:
    """Raw SQL, because the ORM cannot express this.

    `chunk_metadata` has `default=dict`, so assigning None makes SQLAlchemy
    substitute an empty dict rather than send NULL. Only a direct INSERT
    actually reaches the NOT NULL constraint.
    """
    with pytest.raises(IntegrityError) as exc_info:
        async with session.begin_nested():
            await session.execute(
                text(
                    "INSERT INTO document_chunks "
                    "(id, document_id, chunk_index, content, embedding, "
                    " chunk_metadata, created_at) "
                    "SELECT gen_random_uuid(), :doc, 0, 'x', "
                    # EMBEDDING_DIM is an int from settings, so inlining it is
                    # safe. Binding it would make asyncpg infer ARRAY[text].
                    f"       array_fill(0::real, ARRAY[{EMBEDDING_DIM}])::vector, "
                    "        NULL, now()"
                ),
                {"doc": document.id},
            )

    assert sqlstate(exc_info.value) == NOT_NULL_VIOLATION


# ---------------------------------------------------------------------------
# Uniqueness
# ---------------------------------------------------------------------------


@pytest.mark.filterwarnings("ignore::sqlalchemy.exc.SAWarning")
async def test_document_content_hash_is_unique(
    session: AsyncSession, document: Document
) -> None:
    """This constraint is what makes ingestion idempotent — without it a
    re-ingest would silently duplicate the whole knowledge base."""
    duplicate = make_document("/kb/copy.docx", title="Copy")
    duplicate.content_hash = document.content_hash

    exc = await _expect_integrity_error(session, duplicate)
    assert sqlstate(exc) == UNIQUE_VIOLATION
    assert "uq_documents_content_hash" in str(exc.orig)


async def test_chunk_index_is_unique_per_document(
    session: AsyncSession, document: Document
) -> None:
    session.add(make_chunk(document.id, chunk_index=0, content="first"))
    await session.flush()

    duplicate = make_chunk(document.id, chunk_index=0, content="clash")

    exc = await _expect_integrity_error(session, duplicate)
    assert sqlstate(exc) == UNIQUE_VIOLATION
    assert "uq_document_chunks_doc_idx" in str(exc.orig)


async def test_same_chunk_index_is_allowed_in_different_documents(
    session: AsyncSession, document: Document
) -> None:
    other = make_document("/kb/other.docx", title="Other", content_hash="b" * 64)
    session.add(other)
    await session.flush()

    session.add_all(
        [
            make_chunk(document.id, chunk_index=0, content="mine"),
            make_chunk(other.id, chunk_index=0, content="theirs"),
        ]
    )
    await session.flush()

    assert await _count(session, "document_chunks") == 2


# ---------------------------------------------------------------------------
# Foreign keys and cascade
# ---------------------------------------------------------------------------


async def test_chunks_require_an_existing_document(session: AsyncSession) -> None:
    row = make_chunk(MISSING_UUID)

    exc = await _expect_integrity_error(session, row)
    assert sqlstate(exc) == FOREIGN_KEY_VIOLATION


async def test_deleting_a_document_cascades_to_its_chunks(
    session: AsyncSession, document: Document
) -> None:
    """Raw SQL DELETE, so this asserts the database constraint rather than
    SQLAlchemy's delete-orphan cascade."""
    session.add_all(
        [
            make_chunk(document.id, chunk_index=0, content="one"),
            make_chunk(document.id, chunk_index=1, content="two"),
        ]
    )
    await session.flush()
    assert await _count(session, "document_chunks") == 2

    session.expunge_all()
    await session.execute(
        text("DELETE FROM documents WHERE id = :id"), {"id": document.id}
    )

    assert await _count(session, "documents") == 0
    assert await _count(session, "document_chunks") == 0


async def test_deleting_a_chunk_leaves_the_document_intact(
    session: AsyncSession, chunk: DocumentChunk
) -> None:
    session.expunge_all()
    await session.execute(
        text("DELETE FROM document_chunks WHERE id = :id"), {"id": chunk.id}
    )

    assert await _count(session, "document_chunks") == 0
    assert await _count(session, "documents") == 1


async def test_knowledge_base_is_independent_of_ticketing(
    session: AsyncSession, document: Document, user, ticket
) -> None:
    """The two halves share a database but nothing else — deleting a user must
    not touch the knowledge base."""
    session.add(make_chunk(document.id))
    await session.flush()
    session.expunge_all()

    await session.execute(text("DELETE FROM users"))

    assert await _count(session, "tickets") == 0
    assert await _count(session, "documents") == 1
    assert await _count(session, "document_chunks") == 1


# ---------------------------------------------------------------------------
# Vector column
# ---------------------------------------------------------------------------


async def test_embedding_rejects_wrong_dimension(
    session: AsyncSession, document: Document
) -> None:
    """A model swap without a migration fails loudly rather than corrupting
    the index.

    pgvector's SQLAlchemy type catches the width mismatch client-side, so this
    surfaces as a StatementError before the statement ever reaches Postgres —
    the column is still vector(1024), the check just happens earlier.
    """
    row = make_chunk(document.id, embedding=[0.1] * (EMBEDDING_DIM - 1))

    with pytest.raises(StatementError, match="expected 1024 dimensions"):
        async with session.begin_nested():
            session.add(row)
            await session.flush()


async def test_database_column_is_fixed_width(session: AsyncSession) -> None:
    """The server-side half of the guarantee above."""
    column_type = (
        await session.execute(
            text(
                "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                "WHERE attrelid = 'document_chunks'::regclass "
                "AND attname = 'embedding'"
            )
        )
    ).scalar_one()

    assert column_type == f"vector({EMBEDDING_DIM})"


async def test_embedding_accepts_exact_dimension(
    session: AsyncSession, document: Document
) -> None:
    session.add(make_chunk(document.id, embedding=make_vector(0.3, 0.4)))
    await session.flush()

    assert await _count(session, "document_chunks") == 1


async def test_hnsw_cosine_index_exists(session: AsyncSession) -> None:
    """The index the retriever depends on. Without it search still works but
    degrades to a sequential scan as the knowledge base grows."""
    definition = (
        await session.execute(
            text(
                "SELECT indexdef FROM pg_indexes "
                "WHERE tablename = 'document_chunks' "
                "AND indexname = 'ix_document_chunks_embedding_cosine'"
            )
        )
    ).scalar_one_or_none()

    assert definition is not None, "HNSW index is missing"
    assert "hnsw" in definition.lower()
    assert "vector_cosine_ops" in definition.lower()
