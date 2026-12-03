from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration for web search, concurrent fetching, and Gemini synthesis."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    request_timeout_seconds: int = 30
    search_max_results: int = 5
    fetch_concurrency: int = 4
    cache_ttl_seconds: int = 300


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()