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
    # --- LLM config (unchanged — llm.py depends on these exact names) ---
    model_provider: str
    model_name: str
    model_temperature: float
    rag_gate_model_name: str

    openai_api_key: str | None = None
    ollama_base_url: str | None = None
    groq_api_key: str | None = None

    # --- Database / embeddings config ---
    database_url: str = ""
    embedding_model: str = "intfloat/multilingual-e5-large"
    embedding_dim: int = 1024

    # --- Messenger / Facebook config ---
    fb_page_access_token: str | None = None
    fb_verify_token: str | None = None
    fb_app_secret: str | None = None


def load_settings() -> Settings:
    provider = os.getenv("MODEL_PROVIDER", "").strip().lower()

    if provider not in {"openai", "ollama", "groq"}:
        raise ValueError(
            "MODEL_PROVIDER must be one of 'openai', 'ollama', or 'groq'."
        )

    model_name = os.getenv("MODEL_NAME")
    if not model_name:
        raise ValueError("MODEL_NAME is required.")

    rag_gate_model_name = os.getenv("RAG_GATE_MODEL_NAME") or model_name

    try:
        temperature = float(os.getenv("MODEL_TEMPERATURE", "0.2"))
    except ValueError:
        raise ValueError("MODEL_TEMPERATURE must be a float.")

    openai_key = os.getenv("OPENAI_API_KEY")
    ollama_url = os.getenv("OLLAMA_BASE_URL")
    groq_key = os.getenv("GROQ_API_KEY")

    if provider == "openai" and not openai_key:
        raise ValueError(
            "OPENAI_API_KEY is required when MODEL_PROVIDER=openai."
        )

    if provider == "groq" and not groq_key:
        raise ValueError(
            "GROQ_API_KEY is required when MODEL_PROVIDER=groq."
        )

    # --- Database / embeddings ---
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError("DATABASE_URL is required.")

    embedding_model = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-large")

    try:
        embedding_dim = int(os.getenv("EMBEDDING_DIM", "1024"))
    except ValueError:
        raise ValueError("EMBEDDING_DIM must be an integer.")

    fb_page_access_token = os.getenv("FB_PAGE_ACCESS_TOKEN") or os.getenv("fb_page_access_token")
    fb_verify_token = os.getenv("FB_VERIFY_TOKEN") or os.getenv("fb_verify_token")
    fb_app_secret = os.getenv("FB_APP_SECRET") or os.getenv("fb_app_secret")

    return Settings(
        model_provider=provider,
        model_name=model_name,
        model_temperature=temperature,
        rag_gate_model_name=rag_gate_model_name,
        openai_api_key=openai_key,
        ollama_base_url=ollama_url,
        groq_api_key=groq_key,
        database_url=database_url,
        embedding_model=embedding_model,
        embedding_dim=embedding_dim,
        fb_page_access_token=fb_page_access_token,
        fb_verify_token=fb_verify_token,
        fb_app_secret=fb_app_secret,
    )


# Singleton used throughout the project
settings = load_settings()