from typing import Protocol


class EmbeddingProvider(Protocol):
    """Async because callers run inside the same event loop as the database.

    The underlying model is CPU-bound and synchronous; implementations are
    expected to push that work onto a thread rather than block the loop.
    """

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...
