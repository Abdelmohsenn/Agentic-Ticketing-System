"""Application configuration.

The single place that reads environment variables. Everything else takes a
`Settings` instance or calls `get_settings()`.

Loading is deliberately total: every field outside DATABASE_URL has a default,
so importing this module never raises. Requirements that only matter to one
subsystem — an OpenAI key, for instance — are checked where that subsystem is
built, not here. That keeps the database tests runnable without any LLM
configuration at all.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Database ---
    database_url: str = Field(alias="DATABASE_URL")

    db_echo: bool = Field(default=False, alias="DB_ECHO")
    db_pool_size: int = Field(default=5, alias="DB_POOL_SIZE")
    db_max_overflow: int = Field(default=10, alias="DB_MAX_OVERFLOW")

    # --- Embeddings ---
    # Multilingual model — the knowledge base is largely Arabic.
    # embedding_dim must match the model's output width AND the vector column
    # in migrations; changing it means a migration plus a full re-ingest.
    embedding_model: str = Field(default="intfloat/multilingual-e5-large", alias="EMBEDDING_MODEL")
    embedding_dim: int = Field(default=1024, alias="EMBEDDING_DIM")

    # --- Retrieval ---
    top_k: int = Field(default=3, alias="TOP_K")

    # --- LLM ---
    llm_provider: Literal["openai", "ollama", "groq"] = Field(default="ollama", alias="LLM_PROVIDER")
    llm_model: str = Field(default="llama3.2:1b", alias="LLM_MODEL")
    llm_temperature: float = Field(default=0.2, alias="LLM_TEMPERATURE")

    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    ollama_base_url: str = Field(default="http://localhost:11434", alias="OLLAMA_BASE_URL")
    groq_api_key: str | None = Field(default=None, alias="GROQ_API_KEY")

    # Model used for the RAG-gate classifier. Falls back to llm_model when unset
    # (see Assistant), since a cheaper/faster model is usually fine for a YES/NO gate.
    rag_gate_model_name: str | None = Field(default=None, alias="RAG_GATE_MODEL_NAME")

    # Model used to normalize free-text ticket details into schema-exact enum
    # values. Falls back to the RAG-gate model, then llm_model — extraction is
    # a similarly small job, so the same cheap model usually suffices.
    extractor_model_name: str | None = Field(default=None, alias="EXTRACTOR_MODEL_NAME")

    # --- Messenger ---
    fb_page_access_token: str | None = Field(default=None, alias="FB_PAGE_ACCESS_TOKEN")
    fb_verify_token: str | None = Field(default=None, alias="FB_VERIFY_TOKEN")
    fb_app_secret: str | None = Field(default=None, alias="FB_APP_SECRET")

    # --- Zoho Desk ---
    zoho_client_id: str | None = Field(default=None, alias="ZOHO_CLIENT_ID")
    zoho_client_secret: str | None = Field(default=None, alias="ZOHO_CLIENT_SECRET")
    zoho_refresh_token: str | None = Field(default=None, alias="ZOHO_REFRESH_TOKEN")
    zoho_org_id: str | None = Field(default=None, alias="ZOHO_ORG_ID")
    zoho_department_id: str | None = Field(default=None, alias="ZOHO_DEPARTMENT_ID")
    zoho_dc: str = Field(default="com", alias="ZOHO_DC")


@lru_cache
def get_settings() -> Settings:
    return Settings()
