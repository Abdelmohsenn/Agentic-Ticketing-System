"""
llm.py

Creates and returns the configured chat model.
"""

from app.core.config import settings

from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_groq import ChatGroq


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

    elif settings.model_provider == "groq":
        return ChatGroq(
            model=settings.model_name,
            temperature=settings.model_temperature,
            api_key=settings.groq_api_key,
        )

    raise ValueError(f"Unsupported provider: {settings.model_provider}")