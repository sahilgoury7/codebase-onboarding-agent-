"""Centralized configuration with fail-fast validation via pydantic-settings."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve paths against the repository root so commands work from any subfolder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from `.env` and environment variables."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Required Free-Tier API Keys ---
    groq_api_key: SecretStr
    gemini_api_key: SecretStr

    # --- Model Configuration ---
    groq_model: str = "openai/gpt-oss-120b"
    gemini_fallback_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "gemini-embedding-001"
    embedding_batch_size: int = Field(default=20, ge=1, le=100)

    # --- Storage & Ingestion Guardrails (8 GB RAM Friendly) ---
    data_dir: Path = Field(default=PROJECT_ROOT / "data")
    max_files_per_repo: int = Field(default=500, ge=1)
    max_file_size_kb: int = Field(default=200, ge=1)
    clone_timeout_sec: int = Field(default=60, ge=5)

    # --- LangGraph Execution Limits ---
    max_agent_steps: int = Field(default=5, ge=1, le=15)
    max_verify_retries: int = Field(default=1, ge=0, le=3)

    @field_validator("groq_api_key", "gemini_api_key")
    @classmethod
    def validate_non_placeholder_key(cls, value: SecretStr) -> SecretStr:
        """Fail fast if a required API key is empty or still uses the template value."""
        raw = value.get_secret_value().strip()
        if not raw or raw.lower().startswith("your_"):
            raise ValueError(
                "API key must be set to a real value in `.env`, not blank or a placeholder."
            )
        return SecretStr(raw)

    @field_validator("data_dir", mode="after")
    @classmethod
    def resolve_data_dir(cls, value: Path) -> Path:
        """Anchor relative data directories (e.g. `./data`) to PROJECT_ROOT."""
        if not value.is_absolute():
            return (PROJECT_ROOT / value).resolve()
        return value

    @property
    def repos_dir(self) -> Path:
        """Directory where cloned GitHub repositories are stored."""
        return self.data_dir / "repos"

    @property
    def chroma_dir(self) -> Path:
        """Directory where ChromaDB persists vector collections."""
        return self.data_dir / "chroma_db"

    @property
    def manifest_path(self) -> Path:
        """JSON manifest tracking last indexed commit SHA and embedding model per repo."""
        return self.data_dir / "index_meta.json"

    @property
    def checkpoint_db_path(self) -> Path:
        """SQLite database path for persistent LangGraph conversation checkpoints."""
        return self.data_dir / "checkpoints.db"

    def ensure_directories(self) -> None:
        """Create required local storage directories if they do not exist."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.repos_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance (call `.cache_clear()` in tests if needed)."""
    return Settings()
