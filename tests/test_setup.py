"""Phase 0 verification tests: core package imports and fail-fast config."""

from importlib import import_module

from src.config import get_settings


def test_core_imports() -> None:
    """Verify all Phase 0 stack packages import cleanly without local ML bloat."""
    required_modules = [
        "langgraph",
        "langchain_core",
        "langchain_groq",
        "langchain_google_genai",
        "google.genai",
        "chromadb",
        "git",
        "pydantic_settings",
    ]
    for module_name in required_modules:
        imported = import_module(module_name)
        assert imported is not None, f"Failed to import {module_name}"


def test_settings_and_dirs() -> None:
    """Verify `.env` loads valid keys and required runtime directories are created."""
    get_settings.cache_clear()
    settings = get_settings()

    # Keys should be masked in repr() via SecretStr while still non-empty internally.
    assert "**********" in repr(settings.groq_api_key)
    assert settings.groq_api_key.get_secret_value()
    assert settings.gemini_api_key.get_secret_value()

    settings.ensure_directories()
    assert settings.data_dir.is_dir()
    assert settings.repos_dir.is_dir()
    assert settings.chroma_dir.is_dir()
