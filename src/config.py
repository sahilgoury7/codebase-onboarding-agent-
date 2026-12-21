"""Centralized configuration with fail-fast validation via pydantic-settings."""

from collections.abc import Callable, Sequence
from functools import lru_cache
import logging
import os
from pathlib import Path
import re
from typing import Any

from langsmith import Client, configure as configure_langsmith_sdk, get_current_run_tree
from langsmith import utils as langsmith_utils
from langsmith.anonymizer import SECRET_PLACEHOLDER, StringNodeRule, create_secret_anonymizer
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

# Resolve paths against the repository root so commands work from any subfolder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _is_real_secret(raw: str) -> bool:
    """Return True when a secret string is non-empty and not a template placeholder."""
    cleaned = raw.strip()
    return bool(cleaned) and not cleaned.lower().startswith("your_")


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

    # --- LangSmith Observability (Optional) ---
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_endpoint: str | None = None
    langsmith_agent_id: str | None = None
    langsmith_agent_environment: str | None = None
    langsmith_project: str | None = None

    @field_validator("groq_api_key", "gemini_api_key")
    @classmethod
    def validate_non_placeholder_key(cls, value: SecretStr) -> SecretStr:
        """Fail fast if a required API key is empty or still uses the template value."""
        raw = value.get_secret_value().strip()
        if not _is_real_secret(raw):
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


def configure_langsmith(settings: Settings | None = None) -> bool:
    """Export LangSmith `.env` settings into `os.environ` for LangChain/LangGraph auto-tracing.

    `pydantic-settings` populates `Settings` fields without mutating `os.environ`,
    whereas LangChain/LangSmith tracers inspect `os.environ`. Returns True if tracing
    is active and configured.
    """
    cfg = settings or get_settings()
    if not cfg.langsmith_tracing:
        return False

    api_key = cfg.langsmith_api_key.get_secret_value().strip() if cfg.langsmith_api_key else ""
    if not _is_real_secret(api_key):
        logger.warning(
            "LANGSMITH_TRACING is enabled, but LANGSMITH_API_KEY is missing or placeholder; "
            "skipping LangSmith tracing."
        )
        return False

    agent_id = (cfg.langsmith_agent_id or "").strip()
    agent_env = (cfg.langsmith_agent_environment or "").strip()
    project = (cfg.langsmith_project or "").strip()

    if bool(agent_id) != bool(agent_env):
        logger.warning(
            "Both LANGSMITH_AGENT_ID and LANGSMITH_AGENT_ENVIRONMENT are required for agent "
            "addressing; skipping LangSmith tracing."
        )
        return False

    if agent_id and agent_env:
        # Agent addressing and project addressing are mutually exclusive in LangSmith SDK.
        if project:
            logger.warning(
                "Both LANGSMITH_AGENT_* and LANGSMITH_PROJECT are configured; using agent "
                "addressing and ignoring LANGSMITH_PROJECT."
            )
        os.environ["LANGSMITH_AGENT_ID"] = agent_id
        os.environ["LANGSMITH_AGENT_ENVIRONMENT"] = agent_env
        os.environ.pop("LANGSMITH_PROJECT", None)
        os.environ.pop("LANGCHAIN_PROJECT", None)
    elif project:
        os.environ["LANGSMITH_PROJECT"] = project
        os.environ.pop("LANGSMITH_AGENT_ID", None)
        os.environ.pop("LANGSMITH_AGENT_ENVIRONMENT", None)

    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = api_key
    if cfg.langsmith_endpoint and cfg.langsmith_endpoint.strip():
        os.environ["LANGSMITH_ENDPOINT"] = cfg.langsmith_endpoint.strip()

    # Clear cached env lookups in case `langsmith` was imported prior to exporting `.env`.
    langsmith_utils.get_env_var.cache_clear()
    endpoint = os.environ.get("LANGSMITH_ENDPOINT")
    configure_langsmith_sdk(
        client=Client(
            api_url=endpoint,
            api_key=api_key,
            anonymizer=build_langsmith_anonymizer(),
        )
    )
    return True


def build_langsmith_anonymizer() -> Callable[[Any], Any]:
    """Build a client-side LangSmith anonymizer masking API secrets and email PII before upload."""
    extra_rules: list[StringNodeRule] = [
        # Groq API keys are not in LangSmith's default secret rules.
        {
            "pattern": re.compile(r"gsk_[A-Za-z0-9_-]{20,}"),
            "replace": SECRET_PLACEHOLDER,
        },
        # Redact email addresses in user queries or repo metadata while leaving `@decorator` intact.
        {
            "pattern": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
            "replace": "[EMAIL_REDACTED]",
        },
    ]
    return create_secret_anonymizer(extra_rules=extra_rules)


def make_trace_input_sanitizer(*drop_keys: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Return a LangSmith `process_inputs` hook that drops noisy keys and stringifies Paths."""
    excluded = frozenset(drop_keys)

    def _sanitize(inputs: dict[str, Any]) -> dict[str, Any]:
        cleaned: dict[str, Any] = {}
        for key, value in inputs.items():
            if key in excluded:
                continue
            cleaned[key] = str(value) if isinstance(value, Path) else value
        return cleaned

    return _sanitize


def attach_trace_metadata(
    metadata: dict[str, Any],
    tags: Sequence[str] | None = None,
) -> None:
    """Attach runtime metadata and optional tags when executing inside an active LangSmith run."""
    run_tree = get_current_run_tree()
    if run_tree is None:
        return
    if metadata:
        run_tree.add_metadata(metadata)
    if tags:
        run_tree.add_tags(list(tags))
