"""Creates and returns the configured chat model.

Provider requirements are validated here rather than in `Settings`, so loading
configuration never fails for a subsystem you are not using — the database
tests run with no LLM configured at all.
"""

from app.core.config import get_settings
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq
from app.agent.ITI_SBG import ITI_Client


def get_llm(model_name: str | None = None):
    """
    Returns a chat model on the configured LLM_PROVIDER.
    Defaults to LLM_MODEL; pass model_name to use a different model on the
    same provider (e.g. for the intent classifier).
    """
    settings = get_settings()
    model_name = model_name or settings.llm_model

    if settings.llm_provider == "openai":
        return ChatOpenAI(
            model=model_name,
            temperature=settings.llm_temperature,
            api_key=settings.openai_api_key,
        )

    if settings.llm_provider == "ollama":
        return ChatOllama(
            model=model_name,
            temperature=settings.llm_temperature,
            base_url=settings.ollama_base_url,
        )

    if settings.llm_provider == "groq":
        return ChatGroq(
            model=model_name,
            temperature=settings.llm_temperature,
            api_key=settings.groq_api_key,
        )

    if settings.llm_provider == "openrouter":
        if not settings.openrouter_api_key:
            raise ValueError("OPENROUTER_API_KEY is required when LLM_PROVIDER=openrouter")
        return ChatOpenAI(
            model=model_name,
            temperature=settings.llm_temperature,
            api_key=settings.openrouter_api_key,
            base_url=settings.openrouter_base_url,
        )

    raise ValueError(f"Unsupported provider: {settings.llm_provider}")
