"""Behaviour of app.rag.retrieval.pgvector.PgVectorRetriever.

Vectors here are unit vectors in the first two dimensions, so cosine distance
is exact and the expected ordering is arithmetic rather than a guess:

    make_vector(1, 0) vs make_vector(1, 0)      -> distance 0.0,  score 1.0
    make_vector(1, 0) vs make_vector(0.8, 0.6)  -> distance 0.2,  score 0.8
    make_vector(1, 0) vs make_vector(0, 1)      -> distance 1.0,  score 0.0

No embedding model is loaded — that would mean a multi-gigabyte download for
a test about SQL ordering.
"""

from __future__ import annotations

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag.models import Document
from app.rag.retrieval.pgvector import PgVectorRetriever
from tests.helpers import make_chunk, make_document, make_vector

QUERY = make_vector(1.0, 0.0)


async def _seed_three(session: AsyncSession, document: Document) -> None:
    """Exact match, near match, and orthogonal — inserted out of order so the
    test cannot pass by accident of insertion sequence."""
    session.add_all(
        [
            make_chunk(
                document.id,
                chunk_index=0,
                content="orthogonal",
                embedding=make_vector(0.0, 1.0),
            ),
            make_chunk(
                document.id,
                chunk_index=1,
                content="exact",
                embedding=make_vector(1.0, 0.0),
            ),
            make_chunk(
                document.id,
                chunk_index=2,
                content="near",
                embedding=make_vector(0.8, 0.6),
            ),
        ]
    )
    await session.flush()


async def test_search_orders_by_cosine_distance(
    session: AsyncSession, document: Document
) -> None:
    await _seed_three(session, document)

    results = await PgVectorRetriever(session).search(QUERY, top_k=5)

    assert [r.content for r in results] == ["exact", "near", "orthogonal"]


async def test_search_scores_are_one_minus_distance(
    session: AsyncSession, document: Document
) -> None:
    await _seed_three(session, document)

    results = await PgVectorRetriever(session).search(QUERY, top_k=5)
    by_content = {r.content: r.score for r in results}

    assert by_content["exact"] == pytest.approx(1.0, abs=1e-6)
    assert by_content["near"] == pytest.approx(0.8, abs=1e-6)
    assert by_content["orthogonal"] == pytest.approx(0.0, abs=1e-6)


async def test_search_respects_top_k(
    session: AsyncSession, document: Document
) -> None:
    await _seed_three(session, document)

    results = await PgVectorRetriever(session).search(QUERY, top_k=2)

    assert [r.content for r in results] == ["exact", "near"]


async def test_search_returns_empty_when_nothing_indexed(
    session: AsyncSession,
) -> None:
    assert await PgVectorRetriever(session).search(QUERY) == []


async def test_search_result_carries_document_metadata(
    session: AsyncSession, document: Document
) -> None:
    session.add(
        make_chunk(
            document.id,
            content="only",
            embedding=QUERY,
            metadata={"section": "deadlines"},
        )
    )
    await session.flush()

    result = (await PgVectorRetriever(session).search(QUERY))[0]

    assert result.document_id == str(document.id)
    assert result.metadata["title"] == "Handbook"
    assert result.metadata["source_path"] == "/kb/handbook.docx"
    # Chunk metadata is merged over the document fields.
    assert result.metadata["section"] == "deadlines"


async def test_search_spans_multiple_documents(session: AsyncSession) -> None:
    first = make_document("/kb/a.docx", title="A", content_hash="a" * 64)
    second = make_document("/kb/b.docx", title="B", content_hash="b" * 64)
    session.add_all([first, second])
    await session.flush()

    session.add_all(
        [
            make_chunk(first.id, content="from A", embedding=make_vector(1.0, 0.0)),
            make_chunk(second.id, content="from B", embedding=make_vector(0.8, 0.6)),
        ]
    )
    await session.flush()

    results = await PgVectorRetriever(session).search(QUERY, top_k=5)

    assert [r.content for r in results] == ["from A", "from B"]
    assert {r.metadata["title"] for r in results} == {"A", "B"}
