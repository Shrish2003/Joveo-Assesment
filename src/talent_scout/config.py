"""Configuration and constants for the Talent Market Scout Agent."""

from __future__ import annotations

from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Supported Adzuna country codes mapped to local ISO 4217 currency codes.
SUPPORTED_COUNTRIES: dict[str, str] = {
    "gb": "GBP",
    "us": "USD",
    "in": "INR",
    "ca": "CAD",
    "au": "AUD",
    "nz": "NZD",
    "sg": "SGD",
    "za": "ZAR",
    "br": "BRL",
    "mx": "MXN",
    "pl": "PLN",
    "ch": "CHF",
    "at": "EUR",
    "be": "EUR",
    "de": "EUR",
    "es": "EUR",
    "fr": "EUR",
    "it": "EUR",
    "nl": "EUR",
}

# Operational limits (Technical Specification §7-8)
MAX_TOOL_ROUNDS = 3
MAX_BROADEN_RETRIES = 2
MAX_CLARIFICATION_ROUNDS = 2
MAX_POSTINGS = 500
MAX_CONCURRENCY = 3
RECURSION_LIMIT = 60

MAX_ROLE_CHARS = 120
MAX_LOCATION_CHARS = 120
MAX_DETAILS_CHARS = 1000

ADZUNA_TIMEOUT_SECONDS = 15.0
ADZUNA_MAX_ATTEMPTS = 3
ADZUNA_RESULTS_PER_PAGE = 50


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    adzuna_app_id: str = Field(default="", alias="ADZUNA_APP_ID")
    adzuna_app_key: str = Field(default="", alias="ADZUNA_APP_KEY")
    google_api_key: str = Field(default="", alias="GOOGLE_API_KEY")

    llm_model: str = Field(default="gemini-3.5-flash-lite", alias="LLM_MODEL")
    llm_fallback_model: str = Field(default="gemini-3.8-flash", alias="LLM_FALLBACK_MODEL")

    adzuna_salary_period: str = Field(default="unconfirmed", alias="ADZUNA_SALARY_PERIOD")

    min_relevant_postings: int = Field(default=30, alias="MIN_RELEVANT_POSTINGS")
    target_postings: int = Field(default=150, alias="TARGET_POSTINGS")
    batch_size: int = Field(default=50, alias="BATCH_SIZE")

    adzuna_max_per_minute: int = Field(default=25, alias="ADZUNA_MAX_PER_MINUTE")
    adzuna_max_per_day: int = Field(default=250, alias="ADZUNA_MAX_PER_DAY")

    log_level: str = Field(default="INFO", alias="LOG_LEVEL")


_PLACEHOLDER_PREFIXES = ("your_", "changeme", "placeholder")


def validate_required_keys(settings: Settings) -> None:
    """Raise ValueError if any required API credential is missing or a placeholder."""
    required = {
        "ADZUNA_APP_ID": settings.adzuna_app_id,
        "ADZUNA_APP_KEY": settings.adzuna_app_key,
        "GOOGLE_API_KEY": settings.google_api_key,
    }
    missing = [
        name
        for name, value in required.items()
        if not value or value.strip().lower().startswith(_PLACEHOLDER_PREFIXES)
    ]
    if missing:
        raise ValueError(
            f"Missing required environment variable(s): {', '.join(missing)}. "
            "Set them in .env or the process environment."
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()


def build_run_config(thread_id: str) -> dict[str, object]:
    """Build LangGraph RunnableConfig with thread_id, recursion_limit, and max_concurrency."""
    return {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": RECURSION_LIMIT,
        "max_concurrency": MAX_CONCURRENCY,
    }
