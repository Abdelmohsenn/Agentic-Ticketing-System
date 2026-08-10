"""Heading-aware .docx chunking.

The point of chunking by heading is that a chunk should be a whole coherent
section instead of an arbitrary 800-character window. These tests check that
promise against documents shaped the way real Word files are — nested headings,
a preamble before the first heading, a title, sections that overrun.

Several tests document behaviour that loses content. They are named after the
defect and assert what the code currently does, so the suite stays green while
the problem stays visible.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from docx import Document as DocxDocument
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag.ingestion import pipeline
from app.rag.models import DocumentChunk
from tests.conftest import FakeEmbedder


def build_docx(path: Path, blocks: list[tuple[str, str]]) -> Path:
    """`blocks` is a list of (kind, text) where kind is "h" or "p"."""
    doc = DocxDocument()
    for kind, text in blocks:
        if kind == "h":
            doc.add_heading(text, level=1)
        else:
            doc.add_paragraph(text)
    doc.save(str(path))
    return path


# ---------------------------------------------------------------------------
# extract_docx_sections
# ---------------------------------------------------------------------------


def test_sections_group_body_under_the_preceding_heading(tmp_path: Path) -> None:
    path = build_docx(
        tmp_path / "d.docx",
        [("h", "Eligibility"), ("p", "Any graduate."), ("h", "Deadlines"), ("p", "July.")],
    )

    assert pipeline.extract_docx_sections(path) == [
        ("Eligibility", "Any graduate."),
        ("Deadlines", "July."),
    ]


def test_multiple_paragraphs_join_into_one_section(tmp_path: Path) -> None:
    path = build_docx(
        tmp_path / "d.docx", [("h", "H"), ("p", "Line one."), ("p", "Line two.")]
    )

    assert pipeline.extract_docx_sections(path) == [("H", "Line one.\nLine two.")]


def test_text_before_the_first_heading_is_kept(tmp_path: Path) -> None:
    """Losing the preamble would drop a document's opening summary, which is
    often the most quotable paragraph in it."""
    path = build_docx(
        tmp_path / "d.docx", [("p", "About the programme."), ("h", "H"), ("p", "Body.")]
    )

    assert pipeline.extract_docx_sections(path) == [
        (None, "About the programme."),
        ("H", "Body."),
    ]


def test_blank_paragraphs_are_dropped(tmp_path: Path) -> None:
    path = build_docx(
        tmp_path / "d.docx", [("h", "H"), ("p", "  "), ("p", "Real text."), ("p", "")]
    )

    assert pipeline.extract_docx_sections(path) == [("H", "Real text.")]


def test_consecutive_headings_silently_discard_the_earlier_one(tmp_path: Path) -> None:
    """DEFECT: a heading is only committed once body text follows it. Two
    headings in a row — "Section 1" then "1.1 Overview", which is how nested
    Word documents are written — drop the outer heading entirely. Its text is
    never indexed and never appears in any chunk's metadata."""
    path = build_docx(
        tmp_path / "d.docx",
        [("h", "Section 1"), ("h", "1.1 Overview"), ("p", "Body under 1.1.")],
    )

    sections = pipeline.extract_docx_sections(path)

    assert sections == [("1.1 Overview", "Body under 1.1.")]
    assert "Section 1" not in [heading for heading, _ in sections]


def test_a_document_of_only_headings_yields_no_sections(tmp_path: Path) -> None:
    """DEFECT: headings are never emitted on their own, so a table-of-contents
    style document produces nothing and falls back to character chunking."""
    path = build_docx(tmp_path / "d.docx", [("h", "H1"), ("h", "H2")])

    assert pipeline.extract_docx_sections(path) == []


def test_word_title_style_is_not_treated_as_a_heading(tmp_path: Path) -> None:
    """DEFECT / fragility: detection is `style.name.startswith("Heading")`.
    Word's "Title" style does not match, so a document whose only structural
    marker is its title gets no sections at all. The same brittleness applies
    to Word installations that localise style names — an Arabic-authored file
    whose styles are not literally called "Heading N" loses all structure
    silently, with no error and no warning."""
    path = tmp_path / "d.docx"
    doc = DocxDocument()
    doc.add_heading("Programme Handbook", level=0)  # style "Title", not "Heading 1"
    doc.add_paragraph("Body.")
    doc.save(str(path))

    assert pipeline.extract_docx_sections(path) == [(None, "Programme Handbook\nBody.")]
    assert pipeline.chunk_docx_by_header(path) is None


# ---------------------------------------------------------------------------
# chunk_docx_by_header
# ---------------------------------------------------------------------------


def test_returns_none_when_the_document_has_no_headings(tmp_path: Path) -> None:
    """None is the signal for "fall back to character chunking" — returning an
    empty list instead would silently index nothing."""
    path = build_docx(tmp_path / "d.docx", [("p", "Just prose."), ("p", "More prose.")])

    assert pipeline.chunk_docx_by_header(path) is None


def test_chunk_text_repeats_the_heading_so_it_is_embedded(tmp_path: Path) -> None:
    """The heading is the strongest retrieval signal in the section; it has to
    be inside the embedded text, not only in the metadata."""
    path = build_docx(tmp_path / "d.docx", [("h", "Selection Process"), ("p", "Interview.")])

    (content, metadata), = pipeline.chunk_docx_by_header(path)

    assert content == "Selection Process\nInterview."
    assert metadata == {"source_type": "docx_section", "heading": "Selection Process"}


def test_preamble_chunk_carries_a_null_heading(tmp_path: Path) -> None:
    """Anything filtering on `heading` has to cope with JSON null, not just
    missing."""
    path = build_docx(tmp_path / "d.docx", [("p", "Preamble."), ("h", "H"), ("p", "Body.")])

    chunks = pipeline.chunk_docx_by_header(path)

    assert chunks[0] == ("Preamble.", {"source_type": "docx_section", "heading": None})


def test_an_oversized_section_is_split_but_keeps_its_heading(tmp_path: Path) -> None:
    """A section running past CHUNK_SIZE must not be embedded whole — but every
    piece should still be attributable to its heading."""
    body = "x" * (pipeline.CHUNK_SIZE * 2)
    path = build_docx(tmp_path / "d.docx", [("h", "Long"), ("p", body)])

    chunks = pipeline.chunk_docx_by_header(path)

    assert len(chunks) > 1
    assert all(len(content) <= pipeline.CHUNK_SIZE for content, _ in chunks)
    assert all(metadata["heading"] == "Long" for _, metadata in chunks)


def test_only_the_first_piece_of_a_split_section_contains_the_heading_text(
    tmp_path: Path,
) -> None:
    """Consequence of splitting after joining: pieces 2..n lose the heading
    from their embedded text and rely on metadata alone. Retrieval scores them
    lower than the first piece for the same question."""
    body = "y" * (pipeline.CHUNK_SIZE * 2)
    path = build_docx(tmp_path / "d.docx", [("h", "Certifications"), ("p", body)])

    chunks = pipeline.chunk_docx_by_header(path)

    assert chunks[0][0].startswith("Certifications")
    assert not any("Certifications" in content for content, _ in chunks[1:])


# ---------------------------------------------------------------------------
# chunk_text — the fallback
# ---------------------------------------------------------------------------


def test_chunks_overlap_by_exactly_the_configured_amount() -> None:
    text = "abcdefghij" * 10  # 100 chars

    chunks = pipeline.chunk_text(text, chunk_size=40, overlap=10)

    assert chunks[0] == text[0:40]
    assert chunks[1] == text[30:70]
    assert chunks[2] == text[60:100]


def test_short_text_is_a_single_chunk() -> None:
    assert pipeline.chunk_text("short", chunk_size=800, overlap=100) == ["short"]


def test_empty_text_produces_no_chunks() -> None:
    """Feeds straight into a document with zero chunks — see the phantom
    document test in test_json_ingestion.py."""
    assert pipeline.chunk_text("") == []


def test_default_settings_cannot_produce_a_non_advancing_loop() -> None:
    """chunk_text advances by (chunk_size - overlap). At <= 0 the loop never
    terminates and the process hangs with no error.

    Nothing in chunk_text validates this, so raising the default CHUNK_OVERLAP
    to CHUNK_SIZE — or passing a bad pair from a caller — is an unguarded way
    to hang ingestion. This asserts the shipped defaults stay safe."""
    assert pipeline.CHUNK_SIZE - pipeline.CHUNK_OVERLAP > 0


# ---------------------------------------------------------------------------
# ingest_file — which strategy actually runs
# ---------------------------------------------------------------------------


async def test_ingest_file_uses_the_heading_path_when_headings_exist(
    session: AsyncSession, tmp_path: Path, fake_embedder: FakeEmbedder
) -> None:
    path = build_docx(
        tmp_path / "d.docx",
        [("h", "Eligibility"), ("p", "Any graduate."), ("h", "Deadlines"), ("p", "July.")],
    )

    await pipeline.ingest_file(session, path)
    await session.flush()
    session.expunge_all()

    chunks = list((await session.execute(select(DocumentChunk))).scalars().all())

    assert len(chunks) == 2
    assert {c.chunk_metadata["heading"] for c in chunks} == {"Eligibility", "Deadlines"}


async def test_ingest_file_falls_back_to_char_chunking_without_headings(
    session: AsyncSession, tmp_path: Path, fake_embedder: FakeEmbedder
) -> None:
    path = build_docx(tmp_path / "d.docx", [("p", "Plain prose with no structure.")])

    await pipeline.ingest_file(session, path)
    await session.flush()
    session.expunge_all()

    chunks = list((await session.execute(select(DocumentChunk))).scalars().all())

    assert len(chunks) == 1
    assert chunks[0].chunk_metadata == {}


async def test_chunking_strategy_does_not_change_the_content_hash(
    session: AsyncSession, tmp_path: Path, fake_embedder: FakeEmbedder
) -> None:
    """The hash is over the flat text, so switching strategies cannot make an
    already-ingested document look new. The flip side is that improving the
    chunker never re-chunks anything already in the database."""
    path = build_docx(tmp_path / "d.docx", [("h", "H"), ("p", "Body.")])

    assert await pipeline.ingest_file(session, path) == "ingested"
    assert await pipeline.ingest_file(session, path) == "unchanged"


@pytest.mark.parametrize("text", ["نص عربي بدون عناوين", "混合 текст"])
async def test_non_latin_text_survives_the_round_trip(
    session: AsyncSession, tmp_path: Path, fake_embedder: FakeEmbedder, text: str
) -> None:
    """The knowledge base is largely Arabic; a mangled encoding anywhere in the
    chain would be invisible until retrieval quality collapsed."""
    path = build_docx(tmp_path / "d.docx", [("h", "عنوان"), ("p", text)])

    await pipeline.ingest_file(session, path)
    await session.flush()
    session.expunge_all()

    chunk = (await session.execute(select(DocumentChunk))).scalars().one()

    assert text in chunk.content
    assert chunk.chunk_metadata["heading"] == "عنوان"
