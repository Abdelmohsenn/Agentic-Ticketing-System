from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class SearchResult:
    chunk_id: str
    document_id: str
    content: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


class Retriever(Protocol):
    """`top_k` has no default here, on purpose.

    It comes from TOP_K in .env, or VOICE_TOP_K on the voice channel, and .env
    is the only place either number is written down. A default in this
    signature is a second source: callers that forget the argument silently get
    a different number than the one you configured, and nothing reports it.
    """

    async def search(
        self,
        query_embedding: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchResult]: ...

    async def search_hybrid(
        self,
        query_embedding: list[float],
        query_text: str,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchResult]: ...
