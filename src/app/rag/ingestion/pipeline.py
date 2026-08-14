import asyncio
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.container import get_container
from app.rag.embeddings.provider import get_embedding_provider
from app.rag.models import Document, DocumentChunk

logger = logging.getLogger(__name__)

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# A chunk is (content, metadata) — metadata is stored as-is in chunk_metadata (JSONB).
ChunkPair = tuple[str, dict[str, Any]]


# ---------------------------------------------------------------------------
# Extraction — pure functions, no database and no embedder
# ---------------------------------------------------------------------------


def extract_text(path: Path) -> str:
    docx = DocxDocument(str(path))
    paragraphs = [p.text.strip() for p in docx.paragraphs if p.text.strip()]
    return "\n".join(paragraphs)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


def _is_heading(paragraph: Any) -> bool:
    """True if a paragraph is styled as a Word heading or title.

    Matches on `style_id` first: it is the built-in, language-independent
    identifier ("Heading1", "Title", ...) that Word assigns regardless of the
    document's display locale. `style.name` is only a fallback for styles
    that don't carry a recognisable id (e.g. custom templates), since it can
    be localised and silently fail to match on non-English installations.
    """
    style = paragraph.style
    style_id = getattr(style, "style_id", None) or ""
    if style_id.startswith("Heading") or style_id == "Title":
        return True
    name = style.name or ""
    return name.startswith("Heading") or name == "Title"


def extract_docx_sections(path: Path) -> list[tuple[str | None, str]]:
    """Group a docx's paragraphs by Word heading style: (heading, body) pairs.

    Body text preceding the first heading is kept as a section with heading=None.
    A heading is always emitted as its own section, even with no body text
    following it (e.g. consecutive nested headings, or a table-of-contents
    style document) — an empty body string, not a dropped heading.
    """
    docx = DocxDocument(str(path))
    sections: list[tuple[str | None, str]] = []
    heading: str | None = None
    body: list[str] = []
    in_heading_section = False

    for p in docx.paragraphs:
        text = p.text.strip()
        if not text:
            continue
        if _is_heading(p):
            if in_heading_section or body:
                sections.append((heading, "\n".join(body)))
            heading = text
            body = []
            in_heading_section = True
        else:
            body.append(text)

    if body or in_heading_section:
        sections.append((heading, "\n".join(body)))

    return sections


def chunk_docx_by_header(path: Path) -> list[ChunkPair] | None:
    """Chunk a docx by its Word heading structure, one chunk per section.

    Returns None if the document has no heading-styled paragraphs at all, so
    the caller can fall back to fixed-size chunking.
    """
    sections = extract_docx_sections(path)
    if not any(heading is not None for heading, _ in sections):
        return None

    chunks: list[ChunkPair] = []
    for heading, body in sections:
        if heading and body:
            text = f"{heading}\n{body}"
        else:
            text = heading or body
        # A section can still run long (everything up to the next heading);
        # split it further rather than embedding an oversized chunk.
        pieces = chunk_text(text) if len(text) > CHUNK_SIZE else [text]
        for piece in pieces:
            chunks.append((piece, {"source_type": "docx_section", "heading": heading}))
    return chunks


def _format_value(value: Any) -> str:
    """Render a JSON scalar/list/dict as readable text for embedding.

    A null carries no information for the model and would otherwise show up
    as the literal text "None" inside an embedded chunk, so it renders as
    nothing — dropped from lists and dicts entirely rather than kept as an
    empty placeholder entry.
    """
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "; ".join(_format_value(item) for item in value if item is not None)
    if isinstance(value, dict):
        return "; ".join(
            f"{k}: {_format_value(v)}" for k, v in value.items() if v is not None
        )
    return str(value)


def extract_qa_chunks(data: list[dict[str, Any]]) -> list[ChunkPair]:
    """kb_9month.json shape: a flat list of Q&A records.

    A record missing `question` or `answer` is skipped with a warning rather
    than raised: this file is maintained by non-engineers, and one bad record
    should not cost every valid record around it its place in the index.
    """
    chunks: list[ChunkPair] = []
    for item in data:
        question = item.get("question")
        answer = item.get("answer")
        if not question or not answer:
            logger.warning(
                "Skipping malformed QA record (id=%s): missing question or answer",
                item.get("id"),
            )
            continue
        content = f"Q: {question}\nA: {answer}"
        metadata = {
            "source_type": "qa",
            "qa_id": item.get("id"),
            "language": item.get("language"),
            "program": item.get("program"),
            "category": item.get("category"),
            "status": item.get("status"),
            "last_updated": item.get("last_updated"),
        }
        chunks.append((content, metadata))
    return chunks


def extract_tracks_chunks(data: dict[str, Any]) -> list[ChunkPair]:
    """Tracks_Merged-V2.json shape: Program + Scope[category][track][section].

    The nesting depth is not guaranteed by anything upstream — a hand-edited
    file can flatten a level. A track whose value isn't the expected section
    mapping is skipped with a warning naming it, rather than raising deep in
    the loop and losing every other track in the file.
    """
    program = data.get("Program", "")
    scope = data.get("Scope", {})
    total_tracks = sum(len(tracks) for tracks in scope.values())

    chunks: list[ChunkPair] = []
    for category, tracks in scope.items():
        for track_name, sections in tracks.items():
            if not isinstance(sections, dict):
                logger.warning(
                    "Skipping track %r in category %r: expected a section mapping, got %s",
                    track_name,
                    category,
                    type(sections).__name__,
                )
                continue
            for section_name, value in sections.items():
                content = (
                    f"Program: {program}\n"
                    f"Category: {category}\n"
                    f"Track: {track_name}\n"
                    f"Section: {section_name}\n"
                    f"{_format_value(value)}"
                )
                metadata = {
                    "source_type": "track",
                    "program": program,
                    "category": category,
                    "track": track_name,
                    "section": section_name,
                    "total_tracks": total_tracks,
                }
                chunks.append((content, metadata))
    return chunks


def extract_json_chunks(path: Path) -> list[ChunkPair]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return extract_qa_chunks(data)
    if isinstance(data, dict) and "Scope" in data:
        return extract_tracks_chunks(data)
    raise ValueError(f"Unrecognized JSON structure in {path}")


# ---------------------------------------------------------------------------
# Persistence — async; the session is supplied by the caller
# ---------------------------------------------------------------------------


async def _persist_document(
    session: AsyncSession,
    path: Path,
    content_hash: str,
    chunk_pairs: list[ChunkPair],
) -> str:
    """Shared tail of every ingest path. Returns "ingested", "unchanged", or
    "skipped" for a source with no chunks to embed.

    Idempotent on (content, path): re-running the same file at the same path
    is skipped, so re-running over the same folder costs nothing. Identity is
    not the content hash alone — two different paths with identical bytes
    (a copy or a rename) are distinct sources and both get ingested, rather
    than the second one being silently reported "unchanged" and vanishing
    from the index.

    A source with no chunks (e.g. an empty file) is reported "skipped" and
    creates no Document row: an "ingested" document with zero chunks would
    occupy its content hash while contributing nothing to retrieval.
    """
    if not chunk_pairs:
        return "skipped"

    existing = await session.scalar(
        select(Document).where(
            Document.content_hash == content_hash, Document.source_path == str(path)
        )
    )
    if existing is not None:
        return "unchanged"

    texts = [content for content, _ in chunk_pairs]
    embeddings = await get_embedding_provider().embed_documents(texts)

    document = Document(source_path=str(path), title=path.stem, content_hash=content_hash)
    session.add(document)
    await session.flush()

    # strict=True: if the embedder returns a different number of vectors than we
    # sent chunks, fail loudly instead of silently dropping the tail.
    for i, ((content, metadata), embedding) in enumerate(zip(chunk_pairs, embeddings, strict=True)):
        session.add(
            DocumentChunk(
                document_id=document.id,
                chunk_index=i,
                content=content,
                embedding=embedding,
                chunk_metadata=metadata,
            )
        )

    return "ingested"


async def ingest_file(session: AsyncSession, path: Path) -> str:
    """Ingest one .docx.

    Chunks by Word heading structure where the document has headings, so a
    chunk is a whole section and carries its heading as metadata. Documents
    with no headings fall back to fixed-size character chunking.

    The hash is taken over the flat text either way, so which strategy ran does
    not affect whether the document is considered already ingested.
    """
    text = extract_text(path)
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

    header_chunks = chunk_docx_by_header(path)
    chunk_pairs: list[ChunkPair] = (
        header_chunks if header_chunks is not None else [(chunk, {}) for chunk in chunk_text(text)]
    )

    return await _persist_document(session, path, content_hash, chunk_pairs)


async def ingest_json_file(session: AsyncSession, path: Path) -> str:
    """Ingest one .json knowledge-base source.

    Hashes the raw bytes rather than the extracted text, so reformatting the
    file counts as a change and triggers a re-ingest.
    """
    chunk_pairs = extract_json_chunks(path)
    content_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    return await _persist_document(session, path, content_hash, chunk_pairs)


async def ingest_directory(directory: Path) -> dict[str, int]:
    """Ingest every .docx and .json in `directory`, one transaction per file so
    a bad source cannot roll back the ones already processed."""
    summary = {"ingested": 0, "unchanged": 0, "skipped": 0}
    container = get_container()

    for path in sorted(directory.glob("*.docx")):
        async with container.session() as session:
            result = await ingest_file(session, path)

        summary[result] += 1
        print(f"[{result}] {path.name}")

    for path in sorted(directory.glob("*.json")):
        async with container.session() as session:
            result = await ingest_json_file(session, path)

        summary[result] += 1
        print(f"[{result}] {path.name}")

    return summary


if __name__ == "__main__":
    kb_dir = Path(__file__).resolve().parents[4] / "data" / "kb_sources"
    asyncio.run(ingest_directory(kb_dir))
