import asyncio
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.container import get_container
from app.rag.embeddings.provider import get_embedding_provider
from app.rag.models import Document, DocumentChunk

logger = logging.getLogger(__name__)

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# Keys inside a track object that identify the track rather than describe it.
# They sit beside the sections in the JSON but must never become chunks.
TRACK_META_KEYS = frozenset({"Track_ID"})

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
            chunks.extend(
                extract_one_track(program, category, track_name, sections, total_tracks)
            )
    return chunks


def extract_one_track(
    program: str,
    category: str,
    track_name: str,
    sections: dict[str, Any],
    total_tracks: int,
) -> list[ChunkPair]:
    """Chunk a single track's sections.

    Split out of extract_tracks_chunks so one track can be re-chunked on its
    own after an admin uploads a replacement document, without walking the
    whole file.
    """
    chunks: list[ChunkPair] = []
    track_id = sections.get("Track_ID")

    for section_name, value in sections.items():
        # Identity/bookkeeping keys live alongside the sections but are not
        # content. Emitting one as its own chunk would embed "Section: Track_ID"
        # and let it compete in retrieval as though it were an answer.
        if section_name in TRACK_META_KEYS:
            continue

        header = (
            f"Program: {program}\n"
            f"Category: {category}\n"
            f"Track: {track_name}\n"
            f"Section: {section_name}\n"
        )
        metadata = {
            "source_type": "track",
            "program": program,
            "category": category,
            "track": track_name,
            "section": section_name,
            "total_tracks": total_tracks,
        }
        # Only when present. The filters in pgvector use JSONB containment,
        # which excludes any chunk missing a key being filtered on, so writing
        # "track_id": None would quietly change what an unrelated filter matches.
        if track_id is not None:
            metadata["track_id"] = track_id

        course_blocks = _course_category_blocks(value)
        if course_blocks:
            chunks.extend(_chunk_course_categories(header, metadata, course_blocks))
            continue

        chunks.append((f"{header}{_format_value(value)}", metadata))

    return chunks


def _course_category_blocks(value: Any) -> list[dict[str, Any]] | None:
    """Recognise the course-listing shape: a list of per-category course blocks.

    Matched structurally rather than by section name, so renaming the section
    in the source file does not silently turn the split back off.
    """
    if not isinstance(value, list) or not value:
        return None
    if not all(isinstance(item, dict) for item in value):
        return None
    if not all("Category" in item and "Key Courses" in item for item in value):
        return None
    return value


def _chunk_course_categories(
    header: str, metadata: dict[str, Any], blocks: list[dict[str, Any]]
) -> list[ChunkPair]:
    """One chunk per course category instead of one for the whole curriculum.
    """
    chunks: list[ChunkPair] = []

    for block in blocks:
        name = str(block.get("Category") or "Courses").strip()
        courses = [c for c in (block.get("Key Courses") or []) if c]

        details = [f"{k}: {_format_value(v)}" for k, v in block.items() if k not in ("Category", "Key Courses") and v]

        lines = [f"{header}Course category: {name}"]
        if details:
            lines.append("; ".join(details))
        lines.append(f"Number of courses in {name}: {len(courses)}")
        if courses:
            lines.append(f"Courses: {'; '.join(str(c) for c in courses)}")

        chunks.append(
            (
                "\n".join(lines),
                {**metadata, "course_category": name, "course_count": len(courses)},
            )
        )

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


async def _needs_embedding(session: AsyncSession, content_hash: str) -> bool:
    """Read-only: is there anything to embed for this content?

    A document already carrying this hash means `_persist_document` will report
    "unchanged" whatever its path, so the embeddings would be thrown away. This
    writes nothing and runs one query, so its transaction lasts milliseconds.

    It does not make the decision, `_persist_document` still does. It only says
    whether spending minutes of CPU first is worth it.
    """
    existing = await session.scalar(select(Document).where(Document.content_hash == content_hash))
    return existing is None


async def _persist_document(
    session: AsyncSession,
    path: Path,
    content_hash: str,
    chunk_pairs: list[ChunkPair],
    embeddings: list[list[float]] | None = None,
) -> str:
    """Shared tail of every ingest path. Returns "ingested", "unchanged", or
    "skipped" for a source with no chunks to embed.


    A source with no chunks (e.g. an empty file) is reported "skipped" and
    creates no Document row: an "ingested" document with zero chunks would
    occupy its path while contributing nothing to retrieval.

    `embeddings` lets the caller do the embedding beforehand, outside any
    transaction. Left as None it embeds here, which keeps the small callers
    (and every test) working unchanged. `ingest_directory` passes them in,
    because embedding a large file inside an open transaction is what breaks
    against a managed Postgres. See the note there.

    Either way the document row and all its chunks are written in one
    transaction, so a document can never exist with no chunks under it.
    """
    if not chunk_pairs:
        return "skipped"

    source_path = str(path.resolve())
    existing = await session.scalar(select(Document).where(Document.source_path == source_path))

    if existing is None:
        existing = await session.scalar(
            select(Document).where(Document.content_hash == content_hash)
        )
        if existing is not None:
            existing.source_path = source_path

    if existing is not None:
        if existing.content_hash == content_hash and existing.source_path == source_path:
            return "unchanged"

        # The file changed. Drop the old chunks before writing the new ones,
        # or the stale generation stays behind and is retrieved alongside.
        await session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == existing.id)
        )
        existing.content_hash = content_hash
        existing.title = path.stem
        document = existing
        await session.flush()
    else:
        document = Document(source_path=source_path, title=path.stem, content_hash=content_hash)
        session.add(document)
        await session.flush()

    if embeddings is None:
        texts = [content for content, _ in chunk_pairs]
        embeddings = await get_embedding_provider().embed_documents(texts)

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


def read_json_source(path: Path) -> tuple[list[ChunkPair], str]:
    """The chunks and content hash of one .json source. No database, no embedder.

    Hashes the raw bytes rather than the extracted text, so reformatting the
    file counts as a change and triggers a re-ingest.

    Split out so `ingest_json_file` and `ingest_directory` cannot drift on how
    a source is read or hashed.
    """
    return extract_json_chunks(path), hashlib.sha256(path.read_bytes()).hexdigest()


async def ingest_json_file(session: AsyncSession, path: Path) -> str:
    """Ingest one .json knowledge-base source into the caller's transaction.

    Embeds inline, inside whatever transaction the caller has open. That is
    fine for a handful of chunks. `ingest_directory` deliberately does not use
    this, see the note there.
    """
    chunk_pairs, content_hash = read_json_source(path)
    return await _persist_document(session, path, content_hash, chunk_pairs)


async def ingest_directory(directory: Path) -> dict[str, int]:
    """Ingest all .json files in a directory, returning a summary of results.

    Three phases per file, and the order is the whole point.

    Embedding is minutes of CPU work. Doing it with a transaction open leaves
    the database idle inside that transaction for the entire time, and a
    managed Postgres hangs up on exactly that: Neon's
    `idle_in_transaction_session_timeout` is five minutes, so a 435-chunk file
    died on the commit with "connection is closed". Local Postgres ships with
    that timeout disabled, which is why this only appeared after the move.

    So: a millisecond read to see whether there is anything to do, then the
    embedding with nothing held at all, then a short write.
    """
    summary = {"ingested": 0, "unchanged": 0, "skipped": 0}
    container = get_container()

    for path in sorted(directory.glob("*.json")):
        chunk_pairs, content_hash = read_json_source(path)
        embeddings: list[list[float]] | None = None

        if chunk_pairs:
            # Phase 1. Read only, and closed again before the slow part starts.
            async with container.session() as session:
                needed = await _needs_embedding(session, content_hash)

            # Phase 2. The slow part, outside every session on purpose.
            if needed:
                texts = [content for content, _ in chunk_pairs]
                embeddings = await get_embedding_provider().embed_documents(texts)

        # Phase 3. Seconds, not minutes. `embeddings` stays None when phase 1
        # said the content is already stored, and _persist_document returns
        # "unchanged" before it would ever reach the embedder.
        async with container.session() as session:
            result = await _persist_document(
                session, path, content_hash, chunk_pairs, embeddings=embeddings
            )

        summary[result] += 1
        print(f"[{result}] {path.name}")

    return summary


if __name__ == "__main__":
    kb_dir = Path(__file__).resolve().parents[4] / "data" / "kb_sources"
    asyncio.run(ingest_directory(kb_dir))
