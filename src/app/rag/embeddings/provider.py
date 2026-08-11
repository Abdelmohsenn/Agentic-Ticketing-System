import asyncio
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.core.config import get_settings


class E5EmbeddingProvider:
    """Self-hosted multilingual embeddings via intfloat/multilingual-e5-*.

    E5 models require "query: " / "passage: " prefixes on the input text to
    produce correctly calibrated embeddings for asymmetric search.

    Encoding is CPU-bound and synchronous, so it runs on a worker thread —
    calling it directly would stall the event loop for the whole batch.
    """

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._model: SentenceTransformer | None = None

    def _ensure_model(self) -> SentenceTransformer:
        # Loaded on first use, not at import: the weights are hundreds of MB
        # and nothing that merely imports this module should pay for them.
        if self._model is None:
            self._model = SentenceTransformer(self._model_name, device="cpu")
        return self._model

    def _encode(self, texts: list[str]) -> list[list[float]]:
        return self._ensure_model().encode(texts, normalize_embeddings=True).tolist()

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed = [f"passage: {t}" for t in texts]
        return await asyncio.to_thread(self._encode, prefixed)

    async def embed_query(self, text: str) -> list[float]:
        vectors = await asyncio.to_thread(self._encode, [f"query: {text}"])
        return vectors[0]


@lru_cache
def get_embedding_provider() -> E5EmbeddingProvider:
    return E5EmbeddingProvider(get_settings().embedding_model)
