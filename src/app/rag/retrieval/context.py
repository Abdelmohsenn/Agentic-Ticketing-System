"""The one retrieval path, shared by every channel that searches.

This exists because there were two, and they disagreed.

`ITI_Assistant.retrieve_context` fused dense and keyword search and scoped by
track and section. The voice tool called `search()` on its own: vector only, no
filters. Its docstring said it was the same path "minus the RAG gate and minus
rewrite_query", which was true and also missed the two differences that
mattered, so nobody looked again.

The result was a caller asking whether the AI track runs in Smart Village and
being told we did not have that information, while the same question answered
correctly in chat. "Smart Village" is a literal phrase buried in a long chunk:
exactly what ts_rank finds and what an averaged embedding loses. The keyword
half is not an optimisation, it is the half that answers questions like that.

So the logic lives here once. A channel decides whether to search; it does not
get to decide how.
"""

from __future__ import annotations

import logging
from typing import Any

from app.contracts.retrieval import SearchResult
from app.rag.retrieval.pgvector import PgVectorRetriever
from app.rag.retrieval.question_routing import detect_section_filter, detect_track_filter

logger = logging.getLogger(__name__)


async def retrieve_chunks(
    retriever: PgVectorRetriever,
    query_vector: list[float],
    question: str,
    top_k: int,
) -> tuple[list[SearchResult], dict[str, Any] | None]:
    """The chunks for one question, and the filters that were applied.

    Hybrid rather than pure cosine: a literal phrase like "Fundamental Courses"
    or "Smart Village" still ranks under ts_rank inside a long chunk where the
    embedding has averaged it away. The raw question goes to the keyword half,
    the vector to the dense half, and the two are fused by rank.

    Scoped by track and section where the question names one. Every chunk
    carries the same four-line header, so sections from unrelated tracks score
    within a few hundredths of the right ones and crowd them out. Filtering
    first drops the candidate pool from 320 chunks to that track's 10, which
    ranking alone cannot do.

    The filters come back so a caller can report what was applied. Nothing here
    branches on who is asking.
    """
    filters = await detect_track_filter(retriever, question) or {}
    section = detect_section_filter(question)
    if section:
        filters["section"] = section

    results = await retriever.search_hybrid(
        query_vector, question, top_k=top_k, filters=filters or None
    )

    # The filters are a ranking aid, not a quota. A track and section together
    # only ever match a handful of chunks -- "Cyber Security" plus
    # "Certifications" is two in the whole store -- so scoping alone returns far
    # fewer than top_k. Widen in steps until there are enough: drop the section
    # first, keeping the track, then drop the filters entirely. Earlier, more
    # precisely scoped results keep their position at the front; later passes
    # only top up the tail.
    if len(results) < top_k:
        widened = [
            f
            for f in (
                {"track": filters["track"]} if "track" in filters else None,
                None,
            )
            if f != filters
        ]
        for fallback in widened:
            if len(results) >= top_k:
                break
            logger.info(
                "Only %d chunk(s) under %s; widening to %s",
                len(results),
                filters or "no filter",
                fallback or "no filter",
            )
            seen = {r.chunk_id for r in results}
            extra = await retriever.search_hybrid(
                query_vector, question, top_k=top_k, filters=fallback
            )
            results += [r for r in extra if r.chunk_id not in seen][: top_k - len(results)]

    return results, (filters or None)


def as_context(results: list[SearchResult]) -> str:
    """The chunks as one block of text for a prompt. "" when there are none.

    Titled, because a chunk without its document title reads as an assertion
    from nowhere and the model relays it as one.
    """
    return "\n\n".join(f"[{r.metadata.get('title')}] {r.content}" for r in results)
