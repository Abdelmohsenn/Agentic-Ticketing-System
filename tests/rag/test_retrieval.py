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


# ---------------------------------------------------------------------------
# Metadata filtering — how track/section scoping is enforced in SQL
# ---------------------------------------------------------------------------


async def _seed_mixed(session: AsyncSession, document: Document) -> None:
    """Two scoped chunks that are a poor vector match, and two unscoped ones
    that are a perfect match. Any filter that is applied correctly must return
    the poor matches and drop the perfect ones."""
    session.add_all(
        [
            make_chunk(
                document.id,
                chunk_index=0,
                content="backend certifications",
                embedding=make_vector(0.0, 1.0),  # orthogonal to QUERY
                metadata={"track": "Backend", "section": "Certifications"},
            ),
            make_chunk(
                document.id,
                chunk_index=1,
                content="backend overview",
                embedding=make_vector(0.0, 1.0),
                metadata={"track": "Backend", "section": "Track Overview"},
            ),
            make_chunk(
                document.id,
                chunk_index=2,
                content="unscoped exact match",
                embedding=make_vector(1.0, 0.0),  # identical to QUERY
                metadata={},
            ),
            make_chunk(
                document.id,
                chunk_index=3,
                content="frontend overview",
                embedding=make_vector(1.0, 0.0),
                metadata={"track": "Frontend", "section": "Track Overview"},
            ),
        ]
    )
    await session.flush()


async def test_filter_restricts_results_to_matching_metadata(
    session: AsyncSession, document: Document
) -> None:
    await _seed_mixed(session, document)

    results = await PgVectorRetriever(session).search(
        QUERY, top_k=10, filters={"track": "Backend"}
    )

    assert {r.content for r in results} == {"backend certifications", "backend overview"}


async def test_filtering_happens_before_the_limit_is_applied(
    session: AsyncSession, document: Document
) -> None:
    """The killer case: the two highest-scoring chunks do not match the filter.
    If LIMIT were applied before WHERE, this returns nothing and the bot says
    "no relevant context" for a question it has a perfect answer to."""
    await _seed_mixed(session, document)

    results = await PgVectorRetriever(session).search(
        QUERY, top_k=2, filters={"track": "Backend"}
    )

    assert len(results) == 2
    assert all(r.metadata["track"] == "Backend" for r in results)


async def test_multiple_filter_keys_must_all_match(
    session: AsyncSession, document: Document
) -> None:
    await _seed_mixed(session, document)

    results = await PgVectorRetriever(session).search(
        QUERY, top_k=10, filters={"track": "Backend", "section": "Certifications"}
    )

    assert [r.content for r in results] == ["backend certifications"]


async def test_chunks_missing_the_filter_key_are_excluded(
    session: AsyncSession, document: Document
) -> None:
    """Q&A and docx chunks carry no `track`, so a track-scoped question can
    never surface them — even when one holds the actual answer."""
    await _seed_mixed(session, document)

    results = await PgVectorRetriever(session).search(
        QUERY, top_k=10, filters={"track": "Backend"}
    )

    assert "unscoped exact match" not in {r.content for r in results}


async def test_filter_matching_nothing_returns_empty(
    session: AsyncSession, document: Document
) -> None:
    await _seed_mixed(session, document)

    results = await PgVectorRetriever(session).search(
        QUERY, top_k=10, filters={"track": "Nonexistent"}
    )

    assert results == []


async def test_empty_filter_dict_is_ignored(
    session: AsyncSession, document: Document
) -> None:
    """`filters or None` in main.py means {} arrives as None, but the retriever
    must also treat a literal {} as "no filter" rather than "match nothing"."""
    await _seed_mixed(session, document)

    results = await PgVectorRetriever(session).search(QUERY, top_k=10, filters={})

    assert len(results) == 4


# ---------------------------------------------------------------------------
# min_score
# ---------------------------------------------------------------------------


async def test_min_score_drops_weak_matches(
    session: AsyncSession, document: Document
) -> None:
    await _seed_mixed(session, document)

    results = await PgVectorRetriever(session).search(QUERY, top_k=10, min_score=0.5)

    # Only the two exact matches clear 0.5; the orthogonal pair scores 0.0.
    assert len(results) == 2
    assert all(r.score >= 0.5 for r in results)


async def test_min_score_is_inclusive_at_the_boundary(
    session: AsyncSession, document: Document
) -> None:
    """`distance <= 1 - min_score`, so a chunk scoring exactly min_score is
    kept. Off-by-one here would silently drop borderline-relevant context."""
    session.add(
        make_chunk(
            document.id,
            content="exactly at the boundary",
            embedding=make_vector(0.8, 0.6),  # score 0.8
        )
    )
    await session.flush()

    results = await PgVectorRetriever(session).search(QUERY, top_k=10, min_score=0.8)

    assert [r.content for r in results] == ["exactly at the boundary"]


async def test_default_min_score_keeps_everything(
    session: AsyncSession, document: Document
) -> None:
    """min_score defaults to 0.0 and the guard is `> 0.0`, so orthogonal chunks
    scoring exactly 0.0 are still returned. Retrieval never returns empty just
    because nothing was relevant — the LLM is handed weak context instead."""
    await _seed_mixed(session, document)

    results = await PgVectorRetriever(session).search(QUERY, top_k=10)

    assert len(results) == 4
    assert min(r.score for r in results) == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# list_metadata_values
# ---------------------------------------------------------------------------


async def test_list_metadata_values_returns_each_value_once(
    session: AsyncSession, document: Document
) -> None:
    await _seed_mixed(session, document)

    assert sorted(await PgVectorRetriever(session).list_metadata_values("track")) == [
        "Backend",
        "Frontend",
    ]


async def test_list_metadata_values_skips_chunks_without_the_key(
    session: AsyncSession, document: Document
) -> None:
    await _seed_mixed(session, document)

    values = await PgVectorRetriever(session).list_metadata_values("track")

    assert None not in values
    assert "" not in values


async def test_list_metadata_values_for_an_unknown_key_is_empty(
    session: AsyncSession, document: Document
) -> None:
    await _seed_mixed(session, document)

    assert await PgVectorRetriever(session).list_metadata_values("nonexistent") == []


async def test_list_metadata_values_on_an_empty_database(session: AsyncSession) -> None:
    assert await PgVectorRetriever(session).list_metadata_values("track") == []
