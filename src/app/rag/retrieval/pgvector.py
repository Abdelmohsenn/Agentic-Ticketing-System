from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.contracts.retrieval import Retriever, SearchResult
from app.rag.models import Document, DocumentChunk


class PgVectorRetriever(Retriever):
    def __init__(self, session: Session):
        self._session = session

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        min_score: float = 0.0,
    ) -> list[SearchResult]:
        distance = DocumentChunk.embedding.cosine_distance(query_embedding)
        stmt = (
            select(DocumentChunk, Document, distance.label("distance"))
            .join(Document, DocumentChunk.document_id == Document.id)
            .order_by(distance)
            .limit(top_k)
        )
        if filters:
            stmt = stmt.where(DocumentChunk.chunk_metadata.contains(filters))
        if min_score > 0.0:
            stmt = stmt.where(distance <= 1 - min_score)

        results: list[SearchResult] = []
        for chunk, document, dist in self._session.execute(stmt):
            results.append(
                SearchResult(
                    chunk_id=str(chunk.id),
                    document_id=str(document.id),
                    content=chunk.content,
                    score=1 - dist,
                    metadata={"title": document.title, "source_path": document.source_path, **chunk.chunk_metadata},
                )
            )
        return results

    def list_metadata_values(self, key: str) -> list[str]:
        stmt = select(DocumentChunk.chunk_metadata[key].astext).distinct()
        return [value for (value,) in self._session.execute(stmt) if value]
