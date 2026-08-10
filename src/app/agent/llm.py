"""Creates and returns the configured chat model.

Provider requirements are validated here rather than in `Settings`, so loading
configuration never fails for a subsystem you are not using — the database
tests run with no LLM configured at all.
"""

from app.core.config import get_settings


def get_llm():
    """Return the chat model selected by LLM_PROVIDER."""
    settings = get_settings()

    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is required when LLM_PROVIDER=openai."
            )

        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            api_key=settings.openai_api_key,
        )

    if settings.llm_provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            base_url=settings.ollama_base_url,
        )

    raise ValueError(f"Unsupported provider: {settings.llm_provider}")
