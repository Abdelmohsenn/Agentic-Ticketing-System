"""The one tool the voice agent gets.

Same retrieval path as `ITI_Assistant.retrieve_context`, minus the RAG gate and
minus `rewrite_query`. Both of those are LLM calls, and function calling on the
Live API is synchronous: the model stops speaking and waits for us. Every
millisecond spent in here is silence the caller hears.

We do not need them anyway. Gemini writes the `query` argument itself and it has
the whole conversation in context, so "وكام سعرها؟" arrives here already
resolved into a standalone search query. That is the rewrite, for free.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from app.core.container import get_container
from app.rag.embeddings.provider import get_embedding_provider
from app.rag.retrieval.pgvector import PgVectorRetriever

logger = logging.getLogger(__name__)

TOOL_NAME = "search_iti_knowledge_base"

# Sent to the model as-is. Kept explicit about writing a standalone query,
# because the whole rewrite step depends on the model doing that unprompted.
FUNCTION_DECLARATION = {
    "name": TOOL_NAME,
    "description": (
        "Search the ITI knowledge base for facts about ITI programs, tracks, "
        "curricula, eligibility, admission, exams, certificates and deadlines. "
        "Call this before answering any question about ITI. Never answer from "
        "memory."
    ),
    # Types are upper case on purpose. The SDK validates these against the
    # proto Type enum, whose values are "OBJECT" and "STRING". Lower-case
    # json-schema spelling is rejected at connect time.
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "query": {
                "type": "STRING",
                "description": (
                    "A standalone search query. Resolve pronouns and follow-ups "
                    "from the conversation first, so 'and how long is it?' "
                    "becomes 'duration of the AI track'. Write it in the same "
                    "language the user spoke."
                ),
            }
        },
        "required": ["query"],
    },
}


@dataclass(slots=True)
class RagTiming:
    """Where the dead air actually went. This is the point of the spike."""

    embed_ms: float
    search_ms: float
    total_ms: float
    hits: int


async def search_knowledge_base(query: str, top_k: int) -> tuple[str, RagTiming]:
    """Embed the query, search pgvector, return text the model can read aloud."""
    started = time.perf_counter()

    # Encoding is CPU work on a 1024-dim e5 model. The provider already pushes
    # it onto a worker thread; calling it directly would stall the websocket
    # pumps and stutter the audio going out.
    embed_started = time.perf_counter()
    query_vector = await get_embedding_provider().embed_query(query)
    embed_ms = (time.perf_counter() - embed_started) * 1000

    search_started = time.perf_counter()
    async with get_container().session() as session:
        results = await PgVectorRetriever(session).search(query_vector, top_k=top_k)
    search_ms = (time.perf_counter() - search_started) * 1000

    timing = RagTiming(
        embed_ms=embed_ms,
        search_ms=search_ms,
        total_ms=(time.perf_counter() - started) * 1000,
        hits=len(results),
    )

    if not results:
        # Phrased as an instruction, not as data. Handed back as an empty string
        # the model tends to fill the silence with something invented.
        return (
            "NO RESULTS. The knowledge base has nothing on this. Tell the user "
            "you do not have that information and offer to connect them to a "
            "human. Do not guess.",
            timing,
        )

    return "\n\n".join(f"[{r.metadata.get('title')}] {r.content}" for r in results), timing
