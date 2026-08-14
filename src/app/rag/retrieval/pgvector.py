from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.contracts.retrieval import Retriever, SearchResult
from app.rag.models import Document, DocumentChunk

# Reciprocal Rank Fusion constant. Standard default from the original RRF
# paper; dampens the influence of top-ranked items so one side's #1 hit
# doesn't dominate a chunk the other side also ranks highly.
RRF_K = 60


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

    async def _keyword_search(
        self,
        query_text: str,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        tsquery = func.websearch_to_tsquery("english", query_text)
        rank = func.ts_rank(DocumentChunk.content_tsv, tsquery)
        stmt = (
            select(DocumentChunk, Document, rank.label("rank"))
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(DocumentChunk.content_tsv.op("@@")(tsquery))
            .order_by(rank.desc())
            .limit(top_k)
        )
        if filters:
            stmt = stmt.where(DocumentChunk.chunk_metadata.contains(filters))

        results: list[SearchResult] = []
        for chunk, document, rank_value in await self._session.execute(stmt):
            results.append(
                SearchResult(
                    chunk_id=str(chunk.id),
                    document_id=str(document.id),
                    content=chunk.content,
                    score=float(rank_value),
                    metadata={"title": document.title, "source_path": document.source_path, **chunk.chunk_metadata},
                )
            )
        return results

    async def search_hybrid(
        self,
        query_embedding: list[float],
        query_text: str,
        top_k: int = 5,
        filters: dict[str, Any] | None = None,
        candidate_k: int | None = None,
    ) -> list[SearchResult]:
        """Fuse dense (cosine) and keyword (full-text) search via Reciprocal Rank Fusion.

        The two signals use incomparable scales (cosine similarity vs.
        ts_rank), so results are combined by rank position rather than raw
        score: each side contributes 1/(RRF_K + rank), and a chunk found by
        both sides accumulates both contributions. candidate_k controls how
        deep each side searches before fusion; it defaults wider than top_k
        so a chunk ranked lower on one side still has a chance to surface.
        """
        candidate_k = candidate_k or max(top_k * 4, 20)

        vector_hits = await self.search(query_embedding, top_k=candidate_k, filters=filters)
        keyword_hits = await self._keyword_search(query_text, candidate_k, filters=filters)

        fused_scores: dict[str, float] = {}
        chunk_lookup: dict[str, SearchResult] = {}
        for rank, result in enumerate(vector_hits, start=1):
            fused_scores[result.chunk_id] = fused_scores.get(result.chunk_id, 0.0) + 1 / (RRF_K + rank)
            chunk_lookup[result.chunk_id] = result
        for rank, result in enumerate(keyword_hits, start=1):
            fused_scores[result.chunk_id] = fused_scores.get(result.chunk_id, 0.0) + 1 / (RRF_K + rank)
            chunk_lookup.setdefault(result.chunk_id, result)

        ranked_ids = sorted(fused_scores, key=lambda cid: fused_scores[cid], reverse=True)[:top_k]
        return [
            SearchResult(
                chunk_id=chunk_lookup[cid].chunk_id,
                document_id=chunk_lookup[cid].document_id,
                content=chunk_lookup[cid].content,
                score=fused_scores[cid],
                metadata=chunk_lookup[cid].metadata,
            )
            for cid in ranked_ids
        ]

    async def list_metadata_values(self, key: str) -> list[str]:
        """Every distinct value stored under `key` in chunk_metadata.

        Used to discover which tracks exist so a question can be matched
        against them without hardcoding the list.
        """
        stmt = select(DocumentChunk.chunk_metadata[key].astext).distinct()
        rows = await self._session.execute(stmt)
        return [value for (value,) in rows if value]
