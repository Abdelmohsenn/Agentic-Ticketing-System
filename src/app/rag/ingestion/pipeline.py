import hashlib
from pathlib import Path

from docx import Document as DocxDocument
from sqlalchemy import select

from app.core.db import get_session
from app.rag.embeddings.provider import get_embedding_provider
from app.rag.models import Document, DocumentChunk

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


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


def ingest_file(path: Path) -> str:
    text = extract_text(path)
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()

    with get_session() as session:
        existing = session.scalar(select(Document).where(Document.content_hash == content_hash))
        if existing is not None:
            return "unchanged"

        chunks = chunk_text(text)
        embeddings = get_embedding_provider().embed_documents(chunks)

        document = Document(source_path=str(path), title=path.stem, content_hash=content_hash)
        session.add(document)
        session.flush()

        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            session.add(
                DocumentChunk(
                    document_id=document.id,
                    chunk_index=i,
                    content=chunk,
                    embedding=embedding,
                )
            )

    return "ingested"


def ingest_directory(directory: Path) -> dict[str, int]:
    summary = {"ingested": 0, "unchanged": 0}
    for path in sorted(directory.glob("*.docx")):
        result = ingest_file(path)
        summary[result] += 1
        print(f"[{result}] {path.name}")
    return summary


if __name__ == "__main__":
    kb_dir = Path(__file__).resolve().parents[4] / "data" / "kb_sources"
    ingest_directory(kb_dir)
