from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.core.config import load_settings


class E5EmbeddingProvider:
    """Self-hosted multilingual embeddings via intfloat/multilingual-e5-*.

    E5 models require "query: " / "passage: " prefixes on the input text to
    produce correctly calibrated embeddings for asymmetric search.
    """

    def __init__(self, model_name: str):
        self._model = SentenceTransformer(model_name, device="cpu")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefixed = [f"passage: {t}" for t in texts]
        return self._model.encode(prefixed, normalize_embeddings=True).tolist()

    def embed_query(self, text: str) -> list[float]:
        embedding = self._model.encode(f"query: {text}", normalize_embeddings=True)
        return embedding.tolist()


@lru_cache
def get_embedding_provider() -> E5EmbeddingProvider:
    return E5EmbeddingProvider(load_settings().embedding_model)
