"""Behaviour of app.rag.ingestion.pipeline.

`chunk_text` and `extract_text` are pure and tested directly. `ingest_file`
gets a fake embedder injected — the real one is a ~2GB multilingual model, and
nothing here is testing the quality of the vectors, only that the right rows
land in the right tables.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from docx import Document as DocxDocument
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag.ingestion import pipeline
from app.rag.models import Document, DocumentChunk
from tests.helpers import EMBEDDING_DIM, make_vector


class FakeEmbedder:
    """Deterministic stand-in for E5EmbeddingProvider.

    Returns a distinct unit vector per input so chunks stay distinguishable,
    and records what it was asked to embed.
    """

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [make_vector(*([0.0] * i + [1.0])) for i in range(len(texts))]

    async def embed_query(self, text: str) -> list[float]:
        return make_vector(1.0)


@pytest.fixture
def fake_embedder(monkeypatch: pytest.MonkeyPatch) -> FakeEmbedder:
    embedder = FakeEmbedder()
    monkeypatch.setattr(pipeline, "get_embedding_provider", lambda: embedder)
    return embedder


@pytest.fixture
def docx_file(tmp_path: Path) -> Path:
    path = tmp_path / "handbook.docx"
    doc = DocxDocument()
    doc.add_paragraph("Applications open in September.")
    doc.add_paragraph("")  # blank paragraphs must be dropped
    doc.add_paragraph("The deadline is 30 November.")
    doc.save(str(path))
    return path


# ---------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------


def test_extract_text_joins_paragraphs_and_drops_blanks(docx_file: Path) -> None:
    text = pipeline.extract_text(docx_file)

    assert text == "Applications open in September.\nThe deadline is 30 November."


def test_chunk_text_splits_with_overlap() -> None:
    text = "abcdefghij" * 10  # 100 chars

    chunks = pipeline.chunk_text(text, chunk_size=40, overlap=10)

    assert chunks[0] == text[:40]
    # Each chunk restarts `overlap` characters before the previous one ended.
    assert chunks[1].startswith(text[30:40])
    assert "".join(c[:30] for c in chunks).startswith(text[:30])


def test_chunk_text_returns_single_chunk_when_text_is_short() -> None:
    assert pipeline.chunk_text("short", chunk_size=800, overlap=100) == ["short"]


# ---------------------------------------------------------------------------
# ingest_file
# ---------------------------------------------------------------------------


async def test_ingest_file_creates_document_and_chunks(
    session: AsyncSession, docx_file: Path, fake_embedder: FakeEmbedder
) -> None:
    result = await pipeline.ingest_file(session, docx_file)
    assert result == "ingested"

    doc = (await session.execute(select(Document))).scalar_one()
    assert doc.title == "handbook"
    assert doc.source_path == str(docx_file)
    assert len(doc.content_hash) == 64

    chunk_count = (
        await session.execute(select(func.count()).select_from(DocumentChunk))
    ).scalar_one()
    assert chunk_count >= 1


async def test_ingest_file_stores_embeddings_at_full_width(
    session: AsyncSession, docx_file: Path, fake_embedder: FakeEmbedder
) -> None:
    await pipeline.ingest_file(session, docx_file)

    chunk = (await session.execute(select(DocumentChunk))).scalars().first()
    assert chunk is not None
    assert len(chunk.embedding) == EMBEDDING_DIM


async def test_ingest_file_numbers_chunks_in_order(
    session: AsyncSession, tmp_path: Path, fake_embedder: FakeEmbedder
) -> None:
    path = tmp_path / "long.docx"
    doc = DocxDocument()
    doc.add_paragraph("x" * 2000)  # forces several chunks at CHUNK_SIZE=800
    doc.save(str(path))

    await pipeline.ingest_file(session, path)

    stmt = select(DocumentChunk).order_by(DocumentChunk.chunk_index)
    chunks = list((await session.execute(stmt)).scalars().all())

    assert len(chunks) > 1
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


async def test_ingest_file_is_idempotent_on_content(
    session: AsyncSession, docx_file: Path, fake_embedder: FakeEmbedder
) -> None:
    """Same content hash means the second pass is a no-op — re-running the
    ingest over an unchanged folder must not duplicate anything."""
    assert await pipeline.ingest_file(session, docx_file) == "ingested"
    assert await pipeline.ingest_file(session, docx_file) == "unchanged"

    doc_count = (
        await session.execute(select(func.count()).select_from(Document))
    ).scalar_one()
    assert doc_count == 1


async def test_unchanged_file_does_not_call_the_embedder_again(
    session: AsyncSession, docx_file: Path, fake_embedder: FakeEmbedder
) -> None:
    await pipeline.ingest_file(session, docx_file)
    calls_after_first = len(fake_embedder.calls)

    await pipeline.ingest_file(session, docx_file)

    assert len(fake_embedder.calls) == calls_after_first


async def test_different_content_creates_a_second_document(
    session: AsyncSession, tmp_path: Path, fake_embedder: FakeEmbedder
) -> None:
    first = tmp_path / "a.docx"
    d1 = DocxDocument()
    d1.add_paragraph("Applications open in September.")
    d1.save(str(first))

    second = tmp_path / "b.docx"
    d2 = DocxDocument()
    d2.add_paragraph("Something completely different.")
    d2.save(str(second))

    assert await pipeline.ingest_file(session, first) == "ingested"
    assert await pipeline.ingest_file(session, second) == "ingested"

    doc_count = (
        await session.execute(select(func.count()).select_from(Document))
    ).scalar_one()
    assert doc_count == 2
