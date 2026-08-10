"""Persistence behaviour of the knowledge-base tables.

The ticketing side has a repository layer to test; the knowledge base does not
yet, so these exercise the models directly — insert, read back, relationships,
and the JSONB metadata round-trip.
"""

from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.rag.models import Document, DocumentChunk
from tests.helpers import EMBEDDING_DIM, make_chunk, make_document, make_vector


async def test_document_persists_with_generated_id(session: AsyncSession) -> None:
    doc = make_document()
    session.add(doc)
    await session.flush()

    assert isinstance(doc.id, uuid.UUID)
    assert doc.created_at is not None
    assert doc.updated_at is not None


async def test_document_round_trips(session: AsyncSession, document: Document) -> None:
    found = await session.get(Document, document.id)

    assert found is not None
    assert found.title == "Handbook"
    assert found.source_path == "/kb/handbook.docx"


async def test_chunk_stores_full_width_embedding(
    session: AsyncSession, document: Document
) -> None:
    chunk = make_chunk(document.id, embedding=make_vector(0.5, 0.5))
    session.add(chunk)
    await session.flush()
    session.expunge_all()

    found = await session.get(DocumentChunk, chunk.id)
    assert found is not None
    assert len(found.embedding) == EMBEDDING_DIM
    assert found.embedding[0] == 0.5
    assert found.embedding[1] == 0.5
    assert found.embedding[2] == 0.0


async def test_chunk_metadata_round_trips_as_jsonb(
    session: AsyncSession, document: Document
) -> None:
    payload = {"page": "3", "section": "eligibility", "lang": "ar"}
    chunk = make_chunk(document.id, metadata=payload)
    session.add(chunk)
    await session.flush()
    session.expunge_all()

    found = await session.get(DocumentChunk, chunk.id)
    assert found is not None
    assert found.chunk_metadata == payload


async def test_chunk_metadata_defaults_to_empty_dict(
    session: AsyncSession, chunk: DocumentChunk
) -> None:
    assert chunk.chunk_metadata == {}


async def test_document_loads_its_chunks(
    session: AsyncSession, document: Document
) -> None:
    session.add_all(
        [
            make_chunk(document.id, chunk_index=0, content="first"),
            make_chunk(document.id, chunk_index=1, content="second"),
        ]
    )
    await session.flush()
    session.expunge_all()

    stmt = (
        select(Document)
        .where(Document.id == document.id)
        .options(selectinload(Document.chunks))
    )
    loaded = (await session.execute(stmt)).scalar_one()

    assert {c.content for c in loaded.chunks} == {"first", "second"}


async def test_chunks_are_scoped_to_their_document(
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

    stmt = select(DocumentChunk).where(DocumentChunk.document_id == document.id)
    rows = list((await session.execute(stmt)).scalars().all())

    assert [c.content for c in rows] == ["mine"]
