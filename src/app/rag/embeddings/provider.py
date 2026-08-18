"""Creates and returns the configured embedding provider.

get_embedding_provider() is a small registry, the same shape as get_llm() in
app/agent/llm.py: EMBEDDING_PROVIDER selects a builder function, the builder
constructs the matching client. Adding a provider means adding one builder
function and one line in _EMBEDDING_PROVIDERS.

OpenAI, Groq, OpenRouter, and Local all speak the OpenAI embeddings request
shape, so they share _build_openai_compatible_embeddings, parametrized by
which base_url/key to use — mirrors the same trick in llm.py. Gemini, Cohere,
and Ollama each need their own LangChain package. HuggingFace (the original,
self-hosted E5 model) needs neither a key nor a LangChain Embeddings class,
so it keeps its own implementation below.

Every provider returned from this registry is wrapped with a dimension guard
before being handed back, so a model/provider swap whose output width doesn't
match EMBEDDING_DIM fails loudly on first use instead of silently reaching
pgvector. Anthropic has no embeddings API and is not offered as a value for
EMBEDDING_PROVIDER at all — enforced by the Literal in config.py, not here.
"""

import asyncio
from collections.abc import Callable
from functools import lru_cache

from langchain_cohere import CohereEmbeddings
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_ollama import OllamaEmbeddings
from langchain_openai import OpenAIEmbeddings
from sentence_transformers import SentenceTransformer

from app.contracts.embeddings import EmbeddingProvider
from app.core.config import Settings, get_settings


class EmbeddingDimensionMismatchError(RuntimeError):
    """Raised when a provider's returned vector width doesn't match EMBEDDING_DIM."""


class E5EmbeddingProvider:
    """Self-hosted multilingual embeddings via intfloat/multilingual-e5-*.

    E5 models require "query: " / "passage: " prefixes on the input text to
    produce correctly calibrated embeddings for asymmetric search.

    Encoding is CPU-bound and synchronous, so it runs on a worker thread —
    calling it directly would stall the event loop for the whole batch.
    Unchanged from the original implementation.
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


class _LangChainEmbeddingAdapter:
    """Adapts any LangChain Embeddings object to this app's EmbeddingProvider protocol.

    LangChain's Embeddings base class provides aembed_documents/aembed_query
    for every implementation (falling back to a thread-pool wrapper around the
    sync method when a provider has no native async support), so this one
    adapter covers OpenAI, Groq, OpenRouter, Local, Gemini, Cohere, and Ollama
    without any provider-specific glue code.
    """

    def __init__(self, embeddings: Embeddings) -> None:
        self._embeddings = embeddings

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._embeddings.aembed_documents(texts)

    async def embed_query(self, text: str) -> list[float]:
        return await self._embeddings.aembed_query(text)


class _DimensionCheckedEmbeddingProvider:
    """Wraps any EmbeddingProvider and enforces settings.embedding_dim.

    Applied uniformly by get_embedding_provider() regardless of which provider
    is selected, so a provider/model swap that returns a different-width
    vector than EMBEDDING_DIM fails immediately and by name, instead of
    reaching pgvector as a silent shape mismatch.
    """

    def __init__(self, inner: EmbeddingProvider, expected_dim: int) -> None:
        self._inner = inner
        self._expected_dim = expected_dim

    def _check(self, vector: list[float]) -> list[float]:
        actual_dim = len(vector)
        if actual_dim != self._expected_dim:
            raise EmbeddingDimensionMismatchError(
                f"EMBEDDING_DIM is set to {self._expected_dim}, but the configured "
                f"embedding provider/model returned a vector of length {actual_dim}. "
                "Update EMBEDDING_DIM to match, or point EMBEDDING_MODEL at a model "
                "with the expected output width. Changing this requires a migration "
                "and a full re-ingest."
            )
        return vector

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = await self._inner.embed_documents(texts)
        return [self._check(v) for v in vectors]

    async def embed_query(self, text: str) -> list[float]:
        return self._check(await self._inner.embed_query(text))


# A builder takes the resolved settings and returns a ready-to-use provider,
# not yet wrapped with the dimension guard — get_embedding_provider() does
# that once, centrally, for whichever provider was built.
EmbeddingBuilder = Callable[[Settings], EmbeddingProvider]


def _require(value: str | None, var_name: str) -> str:
    """Returns value if set, otherwise raises naming the missing .env variable."""
    if not value:
        raise ValueError(
            f"{var_name} is required when EMBEDDING_PROVIDER selects this provider"
        )
    return value


def _build_openai_compatible_embeddings(
    *, api_key: str | None, base_url: str | None, key_var_name: str
) -> EmbeddingBuilder:
    """Returns a builder for any OpenAI-request-shaped embeddings provider.

    OpenAI, Groq, OpenRouter, and Local all accept the same OpenAIEmbeddings
    client, differing only in base_url and api_key — same pattern as
    _build_openai_compatible in llm.py.
    """

    def _builder(settings: Settings) -> EmbeddingProvider:
        return _LangChainEmbeddingAdapter(
            OpenAIEmbeddings(
                model=settings.embedding_model,
                api_key=_require(api_key, key_var_name),
                base_url=base_url,
            )
        )

    return _builder


def _openai_embeddings_builder(settings: Settings) -> EmbeddingProvider:
    return _build_openai_compatible_embeddings(
        api_key=settings.openai_api_key, base_url=None, key_var_name="OPENAI_API_KEY"
    )(settings)


def _groq_embeddings_builder(settings: Settings) -> EmbeddingProvider:
    # Groq's endpoint is fixed, not user-configurable — unlike OpenRouter and
    # Local, there is no equivalent GROQ_BASE_URL in config.py.
    return _build_openai_compatible_embeddings(
        api_key=settings.groq_api_key,
        base_url="https://api.groq.com/openai/v1",
        key_var_name="GROQ_API_KEY",
    )(settings)


def _openrouter_embeddings_builder(settings: Settings) -> EmbeddingProvider:
    return _build_openai_compatible_embeddings(
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        key_var_name="OPENROUTER_API_KEY",
    )(settings)


def _local_embeddings_builder(settings: Settings) -> EmbeddingProvider:
    return _build_openai_compatible_embeddings(
        api_key=settings.local_api_key,
        base_url=_require(settings.local_base_url, "LOCAL_BASE_URL"),
        key_var_name="LOCAL_API_KEY",
    )(settings)


def _gemini_embeddings_builder(settings: Settings) -> EmbeddingProvider:
    return _LangChainEmbeddingAdapter(
        GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            google_api_key=_require(settings.gemini_llm_api_key, "GEMINI_LLM_API_KEY"),
        )
    )


def _cohere_embeddings_builder(settings: Settings) -> EmbeddingProvider:
    return _LangChainEmbeddingAdapter(
        CohereEmbeddings(
            model=settings.embedding_model,
            cohere_api_key=_require(settings.cohere_api_key, "COHERE_API_KEY"),
        )
    )


def _ollama_embeddings_builder(settings: Settings) -> EmbeddingProvider:
    return _LangChainEmbeddingAdapter(
        OllamaEmbeddings(model=settings.embedding_model, base_url=settings.ollama_base_url)
    )


def _huggingface_embeddings_builder(settings: Settings) -> EmbeddingProvider:
    return E5EmbeddingProvider(settings.embedding_model)


# Registry: EMBEDDING_PROVIDER value -> builder. This is the single place a
# new embedding provider gets added.
_EMBEDDING_PROVIDERS: dict[str, EmbeddingBuilder] = {
    "huggingface": _huggingface_embeddings_builder,
    "openai": _openai_embeddings_builder,
    "groq": _groq_embeddings_builder,
    "openrouter": _openrouter_embeddings_builder,
    "local": _local_embeddings_builder,
    "gemini": _gemini_embeddings_builder,
    "cohere": _cohere_embeddings_builder,
    "ollama": _ollama_embeddings_builder,
}


@lru_cache
def get_embedding_provider() -> EmbeddingProvider:
    """Returns the configured embedding provider, wrapped with a dimension guard.

    Cached: the underlying model/client is constructed once per process and
    reused for every call — matches the previous behavior for the original
    E5EmbeddingProvider-only implementation.
    """
    settings = get_settings()
    builder = _EMBEDDING_PROVIDERS.get(settings.embedding_provider)
    if builder is None:
        raise ValueError(f"Unsupported embedding provider: {settings.embedding_provider}")

    provider = builder(settings)
    return _DimensionCheckedEmbeddingProvider(provider, settings.embedding_dim)