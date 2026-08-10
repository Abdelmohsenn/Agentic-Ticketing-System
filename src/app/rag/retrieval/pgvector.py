from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.contracts.retrieval import Retriever, SearchResult
from app.rag.models import Document, DocumentChunk


class PgVectorRetriever(Retriever):
    def __init__(self, session: AsyncSession):
        self._session = session

    async def search(
        self, query_embedding: list[float], top_k: int = 5
    ) -> list[SearchResult]:
        distance = DocumentChunk.embedding.cosine_distance(query_embedding)
        stmt = (
            select(DocumentChunk, Document, distance.label("distance"))
            .join(Document, DocumentChunk.document_id == Document.id)
            .order_by(distance)
            .limit(top_k)
        )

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
