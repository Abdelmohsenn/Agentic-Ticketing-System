"""
llm.py

Creates and returns the configured chat model.
"""

from app.core.config import settings

from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq


def get_llm(model_name: str | None = None):
    """
    Returns a chat model on the configured MODEL_PROVIDER.
    Defaults to MODEL_NAME; pass model_name to use a different model on the
    same provider (e.g. for the intent classifier).
    """

    model_name = model_name or settings.model_name

    if settings.model_provider == "openai":
        return ChatOpenAI(
            model=model_name,
            temperature=settings.model_temperature,
            api_key=settings.openai_api_key,
        )

    elif settings.model_provider == "ollama":
        return ChatOllama(
            model=model_name,
            temperature=settings.model_temperature,
            base_url=settings.ollama_base_url,
        )

    elif settings.model_provider == "groq":
        return ChatGroq(
            model=model_name,
            temperature=settings.model_temperature,
            api_key=settings.groq_api_key,
        )

    raise ValueError(f"Unsupported provider: {settings.model_provider}")