<<<<<<< HEAD
"""
llm.py

Creates and returns the configured chat model.
"""

from config import settings

from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama


def get_llm():
    """
    Returns the configured chat model based on MODEL_PROVIDER.
    """

    if settings.model_provider == "openai":
        return ChatOpenAI(
            model=settings.model_name,
            temperature=settings.model_temperature,
            api_key=settings.openai_api_key,
        )

    elif settings.model_provider == "ollama":
        return ChatOllama(
            model=settings.model_name,
            temperature=settings.model_temperature,
            base_url=settings.ollama_base_url,
        )

    raise ValueError(f"Unsupported provider: {settings.model_provider}")
