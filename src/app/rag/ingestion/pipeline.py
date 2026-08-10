import hashlib
import json
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from sqlalchemy import select

from app.core.db import get_session
from app.rag.embeddings.provider import get_embedding_provider
from app.rag.models import Document, DocumentChunk

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# A chunk is (content, metadata) — metadata is stored as-is in chunk_metadata (JSONB).
ChunkPair = tuple[str, dict[str, Any]]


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


def extract_docx_sections(path: Path) -> list[tuple[str | None, str]]:
    """Group a docx's paragraphs by Word heading style: (heading, body) pairs.

    Body text preceding the first heading is kept as a section with heading=None.
    """
    docx = DocxDocument(str(path))
    sections: list[tuple[str | None, str]] = []
    heading: str | None = None
    body: list[str] = []

    for p in docx.paragraphs:
        text = p.text.strip()
        if not text:
            continue
        if p.style.name.startswith("Heading"):
            if body:
                sections.append((heading, "\n".join(body)))
                body = []
            heading = text
        else:
            body.append(text)

    if body:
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
        text = f"{heading}\n{body}" if heading else body
        # A section can still run long (everything up to the next heading);
        # split it further rather than embedding an oversized chunk.
        pieces = chunk_text(text) if len(text) > CHUNK_SIZE else [text]
        for piece in pieces:
            chunks.append((piece, {"source_type": "docx_section", "heading": heading}))
    return chunks


def _format_value(value: Any) -> str:
    """Render a JSON scalar/list/dict as readable text for embedding."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "; ".join(_format_value(item) for item in value)
    if isinstance(value, dict):
        return "; ".join(f"{k}: {_format_value(v)}" for k, v in value.items())
    return str(value)


def extract_qa_chunks(data: list[dict[str, Any]]) -> list[ChunkPair]:
    """kb_9month.json shape: a flat list of Q&A records."""
    chunks: list[ChunkPair] = []
    for item in data:
        content = f"Q: {item['question']}\nA: {item['answer']}"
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
    """Tracks_Merged-V2.json shape: Program + Scope[category][track][section]."""
    program = data.get("Program", "")
    scope = data.get("Scope", {})
    total_tracks = sum(len(tracks) for tracks in scope.values())

    chunks: list[ChunkPair] = []
    for category, tracks in scope.items():
        for track_name, sections in tracks.items():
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


def _persist_document(path: Path, content_hash: str, chunk_pairs: list[ChunkPair]) -> str:
    with get_session() as session:
        existing = session.scalar(select(Document).where(Document.content_hash == content_hash))
        if existing is not None:
            return "unchanged"

        texts = [content for content, _ in chunk_pairs]
        embeddings = get_embedding_provider().embed_documents(texts)

        document = Document(source_path=str(path), title=path.stem, content_hash=content_hash)
        session.add(document)
        session.flush()

        for i, ((content, metadata), embedding) in enumerate(zip(chunk_pairs, embeddings)):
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


def ingest_file(path: Path) -> str:
    text = extract_text(path)
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

    header_chunks = chunk_docx_by_header(path)
    chunk_pairs = header_chunks if header_chunks is not None else [(c, {}) for c in chunk_text(text)]

    return _persist_document(path, content_hash, chunk_pairs)


def ingest_json_file(path: Path) -> str:
    chunk_pairs = extract_json_chunks(path)
    content_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    return _persist_document(path, content_hash, chunk_pairs)


def ingest_directory(directory: Path) -> dict[str, int]:
    summary = {"ingested": 0, "unchanged": 0}
    # for path in sorted(directory.glob("*.docx")):
    #     result = ingest_file(path)
    #     summary[result] += 1
    #     print(f"[{result}] {path.name}")
    for path in sorted(directory.glob("*.json")):
        result = ingest_json_file(path)
        summary[result] += 1
        print(f"[{result}] {path.name}")
    return summary


if __name__ == "__main__":
    kb_dir = Path(__file__).resolve().parents[4] / "data" / "kb_sources"
    ingest_directory(kb_dir)
