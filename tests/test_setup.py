"""Phase 0 verification tests: core package imports and fail-fast config."""

from collections.abc import Generator
from importlib import import_module
import os
from pathlib import Path
from typing import Any

from langsmith import address as langsmith_address
from langsmith import configure as configure_langsmith_sdk
from langsmith import utils as langsmith_utils
import pytest

from src.config import (
    Settings,
    build_langsmith_anonymizer,
    configure_langsmith,
    get_settings,
    make_trace_input_sanitizer,
)
from src.llm.prompts import build_agent_prompt_template, build_answer_prompt_template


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


@pytest.fixture
def isolated_langsmith_env(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    """Clear LangSmith env vars during a test and reset env + cache on teardown."""
    for var in (
        "LANGSMITH_TRACING",
        "LANGSMITH_API_KEY",
        "LANGSMITH_ENDPOINT",
        "LANGSMITH_AGENT_ID",
        "LANGSMITH_AGENT_ENVIRONMENT",
        "LANGSMITH_PROJECT",
        "LANGCHAIN_PROJECT",
    ):
        monkeypatch.setenv(var, "")
        monkeypatch.delenv(var)
    langsmith_utils.get_env_var.cache_clear()
    try:
        yield
    finally:
        configure_langsmith_sdk(client=None)
        monkeypatch.undo()
        langsmith_utils.get_env_var.cache_clear()


def test_configure_langsmith_exports_agent_addressing(
    monkeypatch: pytest.MonkeyPatch,
    isolated_langsmith_env: None,
) -> None:
    """Verify configure_langsmith exports endpoint + agent addressing without LANGSMITH_PROJECT."""
    monkeypatch.setenv("LANGSMITH_PROJECT", "stale-project")

    cfg = Settings(
        _env_file=None,
        groq_api_key="gsk_test_key",
        gemini_api_key="AIza_test_key",
        langsmith_tracing=True,
        langsmith_api_key="lsv2_pt_real_test_key",
        langsmith_endpoint="https://aws.api.smith.langchain.com",
        langsmith_agent_id="codebase-onborading",
        langsmith_agent_environment="local",
        langsmith_project="ignored-when-agent-set",
    )

    assert configure_langsmith(cfg) is True
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_API_KEY"] == "lsv2_pt_real_test_key"
    assert os.environ["LANGSMITH_ENDPOINT"] == "https://aws.api.smith.langchain.com"
    assert os.environ["LANGSMITH_AGENT_ID"] == "codebase-onborading"
    assert os.environ["LANGSMITH_AGENT_ENVIRONMENT"] == "local"
    assert "LANGSMITH_PROJECT" not in os.environ
    assert "LANGCHAIN_PROJECT" not in os.environ
    assert langsmith_utils.tracing_is_enabled() is True
    assert langsmith_address.resolve_destination() == (
        None,
        {"kind": "AGENT", "id": "codebase-onborading", "environment": "LOCAL"},
    )


def test_configure_langsmith_skips_placeholder_or_half_address(
    isolated_langsmith_env: None,
) -> None:
    """Verify placeholder keys or incomplete agent addressing do not enable tracing."""

    placeholder_cfg = Settings(
        _env_file=None,
        groq_api_key="gsk_test_key",
        gemini_api_key="AIza_test_key",
        langsmith_tracing=True,
        langsmith_api_key="your_langsmith_api_key_here",
        langsmith_agent_id="codebase-onborading",
        langsmith_agent_environment="local",
    )
    assert configure_langsmith(placeholder_cfg) is False
    assert "LANGSMITH_TRACING" not in os.environ

    half_address_cfg = Settings(
        _env_file=None,
        groq_api_key="gsk_test_key",
        gemini_api_key="AIza_test_key",
        langsmith_tracing=True,
        langsmith_api_key="lsv2_pt_real_test_key",
        langsmith_agent_id="codebase-onborading",
        langsmith_agent_environment=None,
    )
    assert configure_langsmith(half_address_cfg) is False
    assert "LANGSMITH_TRACING" not in os.environ


def test_make_trace_input_sanitizer_drops_noisy_keys_and_stringifies_paths(
    tmp_path: Path,
) -> None:
    """Verify trace input sanitizer strips heavy objects and converts Path values to strings."""
    sanitizer = make_trace_input_sanitizer("seen_evidence", "vector_store")
    raw = {
        "query": "How does signing work?",
        "repo_root": tmp_path / "repo",
        "seen_evidence": {"a.py": [(1, 10)]},
        "vector_store": object(),
    }
    cleaned = sanitizer(raw)
    assert cleaned == {
        "query": "How does signing work?",
        "repo_root": str(tmp_path / "repo"),
    }
    # Original inputs dict must remain untouched for the actual function call.
    assert "vector_store" in raw


def test_run_onboarding_query_attaches_trace_name_tags_and_metadata(tmp_path: Path) -> None:
    """Verify run_onboarding_query passes run_name, tags, and metadata in LangGraph config."""
    from src.graph.workflow import run_onboarding_query

    captured: dict[str, Any] = {}

    class _FakeGraph:
        def invoke(self, payload: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
            captured["payload"] = payload
            captured["config"] = config
            return {
                "final_answer": "Done [a.py:L1-L2].",
                "unverified_claims": [],
                "steps": 1,
                "verify_attempts": 0,
            }

    result = run_onboarding_query(
        graph=_FakeGraph(),  # type: ignore[arg-type]
        question="What is this?",
        repo_id="pallets/itsdangerous",
        repo_root=tmp_path,
        session_id="cli",
        tags=["source:cli"],
        metadata={"custom_flag": True},
    )

    assert result.citations == ["[a.py:L1-L2]"]
    cfg = captured["config"]
    assert cfg["run_name"] == "codebase_onboarding_agent"
    assert cfg["tags"] == ["repo:pallets/itsdangerous", "session:cli", "source:cli"]
    assert cfg["metadata"] == {
        "repo_id": "pallets/itsdangerous",
        "session_id": "cli",
        "thread_id": "pallets/itsdangerous:cli",
        "custom_flag": True,
    }
    assert result.run_id is not None and len(result.run_id) > 10


def test_build_langsmith_anonymizer_masks_secrets_and_emails() -> None:
    """Verify client-side anonymizer redacts Groq/Gemini/LangSmith keys and email PII."""
    anonymize = build_langsmith_anonymizer()
    payload = {
        "question": "Check dev@example.com with gsk_1234567890abcdefghijklmnop",
        "nested": [
            {
                "content": (
                    "GEMINI_API_KEY=AIzaSyDummyKeyValueForTesting1234567890 "
                    "and lsv2_pt_12345678901234567890123456789012_abcd"
                )
            },
            {"decorator": "@traceable should remain intact [src/app.py:L1-L5]"},
        ],
    }
    masked = anonymize(payload)
    assert "[EMAIL_REDACTED]" in masked["question"]
    assert "dev@example.com" not in masked["question"]
    assert "gsk_1234567890" not in masked["question"]
    assert "[SECRET_DETECTED]" in masked["question"]
    assert "AIzaSyDummy" not in masked["nested"][0]["content"]
    assert "lsv2_pt_" not in masked["nested"][0]["content"]
    assert "@traceable should remain intact [src/app.py:L1-L5]" == masked["nested"][1]["decorator"]


def test_prompt_templates_match_expected_variables() -> None:
    """Verify Prompt Hub templates expose expected input variables without brace errors."""
    agent_tpl = build_agent_prompt_template()
    answer_tpl = build_answer_prompt_template()
    assert set(agent_tpl.input_variables) == {"repo_id", "steps", "max_steps"}
    assert set(answer_tpl.input_variables) == {"repo_id"}
