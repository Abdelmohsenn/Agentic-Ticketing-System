from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.contracts.retrieval import Retriever, SearchResult
from app.rag.models import Document, DocumentChunk


class PgVectorRetriever(Retriever):
    def __init__(self, session: AsyncSession):
        self._session = session

    async def search(
        self,
        query_embedding: list[float],
        # Matches the Retriever protocol and the TOP_K default. Each track is
        # split into 10 sections and the search returns one per track, so a
        # smaller number silently starves the agent of context.
        top_k: int = 10,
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
        # JSONB containment: the chunk's metadata must include every key/value
        # in `filters`. Chunks without those keys at all are excluded, which is
        # how track scoping drops docx and Q&A chunks from a track question.
        if filters:
            stmt = stmt.where(DocumentChunk.chunk_metadata.contains(filters))
        if min_score > 0.0:
            stmt = stmt.where(distance <= 1 - min_score)

        results: list[SearchResult] = []
        for chunk, document, dist in await self._session.execute(stmt):
            results.append(
                SearchResult(
                    chunk_id=str(chunk.id),
                    document_id=str(document.id),
                    content=chunk.content,
                    score=1 - dist,
                    metadata={
                        "title": document.title,
                        "source_path": document.source_path,
                        **chunk.chunk_metadata,
                    },
                )
            )
        return results

    async def list_metadata_values(self, key: str) -> list[str]:
        """Every distinct value stored under `key` in chunk_metadata.

        Used to discover which tracks exist so a question can be matched
        against them without hardcoding the list.
        """
        stmt = select(DocumentChunk.chunk_metadata[key].astext).distinct()
        rows = await self._session.execute(stmt)
        return [value for (value,) in rows if value]
