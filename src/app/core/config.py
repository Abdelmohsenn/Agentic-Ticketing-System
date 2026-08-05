from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str
    embedding_model: str = "intfloat/multilingual-e5-large"
    embedding_dim: int = 1024

    llm_provider: str = "ollama"
    llm_model: str = "llama3.2:1b"
    llm_base_url: str = "http://localhost:11434"


@lru_cache
def get_settings() -> Settings:
    return Settings()
