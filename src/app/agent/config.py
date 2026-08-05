"""
config.py

Loads and validates application configuration from .env.
This should be the ONLY place that reads environment variables.
"""

from dataclasses import dataclass
import os

from dotenv import find_dotenv, load_dotenv

# Load variables from .env in the repo root or a parent directory.
load_dotenv(find_dotenv(usecwd=True))


@dataclass(frozen=True)
class Settings:
    model_provider: str
    model_name: str
    model_temperature: float

    openai_api_key: str | None = None
    ollama_base_url: str | None = None


def load_settings() -> Settings:
    provider = os.getenv("MODEL_PROVIDER", "").strip().lower()

    if provider not in {"openai", "ollama"}:
        raise ValueError(
            "MODEL_PROVIDER must be either 'openai' or 'ollama'."
        )

    model_name = os.getenv("MODEL_NAME")
    if not model_name:
        raise ValueError("MODEL_NAME is required.")

    try:
        temperature = float(os.getenv("MODEL_TEMPERATURE", "0.2"))
    except ValueError:
        raise ValueError("MODEL_TEMPERATURE must be a float.")

    openai_key = os.getenv("OPENAI_API_KEY")
    ollama_url = os.getenv("OLLAMA_BASE_URL")

    if provider == "openai" and not openai_key:
        raise ValueError(
            "OPENAI_API_KEY is required when MODEL_PROVIDER=openai."
        )

    if provider == "ollama" and not ollama_url:
        raise ValueError(
            "OLLAMA_BASE_URL is required when MODEL_PROVIDER=ollama."
        )

    return Settings(
        model_provider=provider,
        model_name=model_name,
        model_temperature=temperature,
        openai_api_key=openai_key,
        ollama_base_url=ollama_url,
    )


# Singleton used throughout the project
settings = load_settings()