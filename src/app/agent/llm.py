"""Creates and returns the configured chat model.

get_llm() is a small registry: LLM_PROVIDER selects a builder function, the
builder constructs the matching LangChain chat model. Adding a provider means
adding one builder function and one line in _PROVIDERS — nothing else in this
file, or in anything that calls get_llm() (agent.py, the per-job model calls
in prompts/), needs to change.

OpenAI, Groq, OpenRouter, and Local all speak the same request/response shape
under the hood, so they share one builder (_build_openai_compatible),
parametrized by which base_url/key to use. Anthropic, Gemini, Cohere, and
Ollama each need their own LangChain package and get a dedicated builder.

Provider requirements are validated here rather than in Settings, so loading
configuration never fails for a subsystem you are not using — the database
tests run with no LLM configured at all.
"""

from collections.abc import Callable

from langchain_anthropic import ChatAnthropic
from langchain_cohere import ChatCohere
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from app.core.config import Settings, get_settings

# A builder takes the resolved settings, the model name to use, and the
# temperature to use, and returns a ready-to-invoke chat model.
ProviderBuilder = Callable[[Settings, str, float], BaseChatModel]


def _require(value: str | None, var_name: str) -> str:
    """Returns value if set, otherwise raises naming the missing .env variable.

    Centralizes the "which key is missing" error so every builder reports it
    the same way, instead of each provider inventing its own message.
    """
    if not value:
        raise ValueError(f"{var_name} is required when LLM_PROVIDER selects this provider")
    return value


def _build_openai_compatible(
    *, api_key: str | None, base_url: str | None, key_var_name: str
) -> ProviderBuilder:
    """Returns a builder for any OpenAI-request-shaped provider.

    OpenAI, Groq, OpenRouter, and Local all accept the same ChatOpenAI client,
    differing only in which base_url and api_key they need. This factory
    closes over those two values so the four registry entries below are one
    line each instead of four near-identical functions.
    """

    def _builder(settings: Settings, model: str, temperature: float) -> ChatOpenAI:
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            api_key=_require(api_key, key_var_name),
            base_url=base_url,
        )

    return _builder


def _build_ollama(settings: Settings, model: str, temperature: float) -> ChatOllama:
    """Ollama's own client and protocol, not the OpenAI-compatible one.

    Unchanged from the original get_llm() — ported as-is.
    """
    return ChatOllama(
        model=model,
        temperature=temperature,
        base_url=settings.ollama_base_url,
    )


def _build_anthropic(settings: Settings, model: str, temperature: float) -> ChatAnthropic:
    """Anthropic's native client, via langchain_anthropic."""
    return ChatAnthropic(
        model=model,
        temperature=temperature,
        api_key=_require(settings.anthropic_api_key, "ANTHROPIC_API_KEY"),
    )


def _build_gemini(settings: Settings, model: str, temperature: float) -> ChatGoogleGenerativeAI:
    """Gemini's native client, via langchain_google_genai.

    Uses gemini_llm_api_key, deliberately separate from the Voice channel's
    gemini_api_key — see config.py for why.
    """
    return ChatGoogleGenerativeAI(
        model=model,
        temperature=temperature,
        google_api_key=_require(settings.gemini_llm_api_key, "GEMINI_LLM_API_KEY"),
    )


def _build_cohere(settings: Settings, model: str, temperature: float) -> ChatCohere:
    """Cohere's native client, via langchain_cohere."""
    return ChatCohere(
        model=model,
        temperature=temperature,
        cohere_api_key=_require(settings.cohere_api_key, "COHERE_API_KEY"),
    )


def _openai_builder(settings: Settings, model: str, temperature: float) -> ChatOpenAI:
    return _build_openai_compatible(
        api_key=settings.openai_api_key, base_url=None, key_var_name="OPENAI_API_KEY"
    )(settings, model, temperature)


def _groq_builder(settings: Settings, model: str, temperature: float) -> ChatOpenAI:
    return _build_openai_compatible(
        api_key=settings.groq_api_key, base_url=settings.groq_base_url, key_var_name="GROQ_API_KEY"
    )(settings, model, temperature)


def _openrouter_builder(settings: Settings, model: str, temperature: float) -> ChatOpenAI:
    return _build_openai_compatible(
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        key_var_name="OPENROUTER_API_KEY",
    )(settings, model, temperature)


def _local_builder(settings: Settings, model: str, temperature: float) -> ChatOpenAI:
    return _build_openai_compatible(
        api_key=settings.local_api_key,
        base_url=_require(settings.local_base_url, "LOCAL_BASE_URL"),
        key_var_name="LOCAL_API_KEY",
    )(settings, model, temperature)


# Registry: LLM_PROVIDER value -> builder. This is the single place a new
# provider gets added.
_PROVIDERS: dict[str, ProviderBuilder] = {
    "openai": _openai_builder,
    "groq": _groq_builder,
    "openrouter": _openrouter_builder,
    "local": _local_builder,
    "anthropic": _build_anthropic,
    "gemini": _build_gemini,
    "cohere": _build_cohere,
    "ollama": _build_ollama,
}


def get_llm(model_name: str | None = None, temperature: float | None = None) -> BaseChatModel:
    """Returns a chat model for the configured LLM_PROVIDER.

    Defaults to LLM_MODEL and LLM_TEMPERATURE; pass model_name to use a
    different model on the same provider (e.g. for the intent classifier),
    or temperature to override it for a specific call.
    """
    settings = get_settings()
    builder = _PROVIDERS.get(settings.llm_provider)
    if builder is None:
        raise ValueError(f"Unsupported provider: {settings.llm_provider}")

    return builder(
        settings,
        model_name or settings.llm_model,
        settings.llm_temperature if temperature is None else temperature,
    )