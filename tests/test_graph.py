"""Phase 2 graph and LLM factory tests (starting with Step 1: build_llm)."""

from pathlib import Path
from types import SimpleNamespace

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableBinding, RunnableLambda, RunnableWithFallbacks
from langchain_core.tools import tool
import pytest

from src.cli import ensure_repo_indexed, format_query_result
from src.config import Settings, get_settings
from src.graph.state import build_turn_input, is_range_covered, merge_evidence
from src.graph.tools import (
    AGENT_TOOLS,
    execute_tool_call,
    run_grep_symbol,
    run_list_files,
    run_read_code,
    run_search_code,
)
from src.graph.workflow import AgentQueryResult, build_graph, run_onboarding_query
from src.ingestion.vectorstore import RetrievedChunk
from src.llm.factory import build_llm


@tool
def _dummy_search(query: str) -> str:
    """Search code snippets."""
    return query


def test_build_llm_wires_groq_primary_and_gemini_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify build_llm attaches Gemini Flash as fallback and binds tools before fallback."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza_test_key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
    get_settings.cache_clear()

    unbound = build_llm()
    assert isinstance(unbound, RunnableWithFallbacks)
    assert unbound.runnable.model_name == "openai/gpt-oss-120b"
    assert unbound.fallbacks[0].model == "gemini-3.5-flash-lite"

    bound = build_llm(tools=[_dummy_search])
    assert isinstance(bound, RunnableWithFallbacks)
    # Tools must be bound on BOTH primary and fallback inside RunnableWithFallbacks.
    assert isinstance(bound.runnable, RunnableBinding)
    assert isinstance(bound.fallbacks[0], RunnableBinding)


def test_build_llm_fallback_activates_when_primary_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simulate a Groq 429 error and verify Gemini fallback rescues the call."""

    class _FailingPrimary:
        def bind_tools(self, _tools: list) -> RunnableLambda:
            return self.with_fallbacks_target()

        def with_fallbacks_target(self) -> RunnableLambda:
            def _boom(_messages: object) -> AIMessage:
                raise RuntimeError("429 RateLimitExceeded on Groq")

            return RunnableLambda(_boom)

        def with_fallbacks(self, fallbacks: list) -> RunnableWithFallbacks:
            return self.with_fallbacks_target().with_fallbacks(fallbacks)

    class _HealthyFallback:
        def with_fallbacks_target(self) -> RunnableLambda:
            return RunnableLambda(lambda _messages: AIMessage(content="fallback-ok"))

        def bind_tools(self, _tools: list) -> RunnableLambda:
            return self.with_fallbacks_target()

    monkeypatch.setattr("src.llm.factory.build_primary_llm", lambda **_: _FailingPrimary())
    monkeypatch.setattr("src.llm.factory.build_fallback_llm", lambda **_: _HealthyFallback())

    chain = build_llm(tools=[_dummy_search])
    result = chain.invoke("hello")
    assert isinstance(result, AIMessage)
    assert result.content == "fallback-ok"


def test_merge_evidence_normalizes_and_merges_without_mutation() -> None:
    """Verify immutable interval merging, Windows slash normalization, and coverage."""
    original: dict[str, list[tuple[int, int]]] = {}
    after_first = merge_evidence(original, r"src\auth.py", 1, 60)
    # Original dict must remain untouched for safe LangGraph MemorySaver snapshots.
    assert original == {}
    assert after_first == {"src/auth.py": [(1, 60)]}

    # Overlapping/adjacent read_code range (61-100) should merge cleanly with (1, 60).
    after_second = merge_evidence(after_first, "src/auth.py", 61, 100)
    assert after_first == {"src/auth.py": [(1, 60)]}
    assert after_second == {"src/auth.py": [(1, 100)]}

    assert is_range_covered(after_second, "src/auth.py", 45, 75) is True
    assert is_range_covered(after_second, "src/auth.py", 90, 120) is False
    assert is_range_covered(after_second, "src/other.py", 1, 5) is False


def test_build_turn_input_resets_per_turn_guards() -> None:
    """Ensure every new user turn resets steps, verify_attempts, and seen_evidence."""
    turn_payload = build_turn_input(
        question="How does signing work?",
        repo_id="pallets/itsdangerous",
        repo_root="D:/repos/pallets__itsdangerous",
    )
    assert isinstance(turn_payload["messages"][0], HumanMessage)
    assert turn_payload["steps"] == 0
    assert turn_payload["verify_attempts"] == 0
    assert turn_payload["seen_evidence"] == {}
    assert turn_payload["final_answer"] == ""
    assert turn_payload["unverified_claims"] == []


def test_tool_schemas_hide_repo_id_and_repo_root() -> None:
    """Ensure LLM-facing schemas never expose internal repo_id or repo_root paths."""
    for agent_tool in AGENT_TOOLS:
        fields = set(agent_tool.args_schema.model_fields.keys())
        assert "repo_id" not in fields
        assert "repo_root" not in fields


def test_read_code_line_numbers_cap_and_security_guards(tmp_path: Path) -> None:
    """Verify line-prefixing, 150-line cap, missing-file hints, and traversal blocks."""
    repo_root = tmp_path / "repo"
    (repo_root / "src").mkdir(parents=True)
    (repo_root / ".git").mkdir()
    (repo_root / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (repo_root / ".env").write_text("SECRET=xyz\n", encoding="utf-8")
    (tmp_path / "outside.txt").write_text("top secret outside repo\n", encoding="utf-8")

    long_lines = "\n".join(f"line_{i} = {i}" for i in range(1, 201))
    (repo_root / "src" / "big.py").write_text(long_lines + "\n", encoding="utf-8")

    out, ev = run_read_code("src/big.py", repo_root, {}, start_line=1, end_line=200)
    assert "1: line_1 = 1" in out
    assert "150: line_150 = 150" in out
    assert "151:" not in out
    assert "capped at 150 lines" in out
    assert ev == {"src/big.py": [(1, 150)]}

    # Security blocks must return clean error text without changing seen_evidence.
    for bad_path in ("../outside.txt", ".env", ".git/config"):
        sec_out, sec_ev = run_read_code(bad_path, repo_root, ev)
        assert "Security Error" in sec_out
        assert sec_ev == ev

    missing_out, missing_ev = run_read_code("src/does_not_exist.py", repo_root, ev)
    assert "not found" in missing_out
    assert missing_ev == ev


def test_grep_symbol_regex_fallback_and_match_cap(tmp_path: Path) -> None:
    """Verify exact matches, 20-match cap, and re.escape fallback on broken regex."""
    (tmp_path / "app.py").write_text(
        "def broken_call(:\n" + "\n".join(f"TOKEN_{i} = {i}" for i in range(25)),
        encoding="utf-8",
    )

    # Broken regex `broken_call(` must fall back to literal match without crashing.
    lit_out, lit_ev = run_grep_symbol("broken_call(", tmp_path, {})
    assert "app.py:1: def broken_call(:" in lit_out
    assert lit_ev == {"app.py": [(1, 1)]}

    cap_out, cap_ev = run_grep_symbol("TOKEN_", tmp_path, {}, max_matches=5)
    assert "capped at 5 matches" in cap_out
    assert len(cap_ev["app.py"]) == 1  # Contiguous lines 2..6 merged into (2, 6).
    assert cap_ev["app.py"] == [(2, 6)]


def test_list_files_and_search_code_behavior(tmp_path: Path) -> None:
    """Verify list_files noise filtering/cap and search_code evidence + weak hint."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "src" / "b.py").write_text("y = 2\n", encoding="utf-8")
    (tmp_path / ".env").write_text("KEY=1\n", encoding="utf-8")

    listed, ev_after_list = run_list_files("", tmp_path, {}, max_entries=1)
    assert "src/a.py" in listed
    assert "1 more files" in listed
    assert ev_after_list == {}

    fake_store = SimpleNamespace(
        query=lambda **_kwargs: [
            RetrievedChunk(
                chunk_id="r:src/a.py:L1-L10",
                text="def sign(): pass",
                file_path="src/a.py",
                start_line=1,
                end_line=10,
                language="python",
                distance=0.82,
            )
        ]
    )
    search_out, search_ev = execute_tool_call(
        tool_name="search_code",
        tool_args={"query": "unrelated concept"},
        repo_id="owner/repo",
        repo_root=tmp_path,
        seen_evidence={},
        vector_store=fake_store,  # type: ignore[arg-type]
    )
    assert "[src/a.py:L1-L10]" in search_out
    assert "Semantic similarity is weak" in search_out
    assert search_ev == {"src/a.py": [(1, 10)]}


def test_workflow_happy_path_and_multi_turn_step_reset(tmp_path: Path) -> None:
    """Verify full agent->tools->answer->verify cycle and turn-2 step counter reset."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "signer.py").write_text(
        "class Signer:\n    def sign(self, val):\n        return val\n",
        encoding="utf-8",
    )

    agent_calls = {"count": 0}

    def fake_agent_fn(messages: list) -> AIMessage:
        agent_calls["count"] += 1
        # On turn 1 (call 1) and turn 2 (call 3), emit a read_code call; then stop.
        if agent_calls["count"] in (1, 3):
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_code",
                        "args": {"file_path": "src/signer.py", "start_line": 1, "end_line": 3},
                        "id": f"call_{agent_calls['count']}",
                    }
                ],
            )
        return AIMessage(content="Ready to answer.")

    def fake_answer_fn(_messages: list) -> AIMessage:
        return AIMessage(content="Signing happens in `Signer.sign` [src/signer.py:L1-L3].")

    graph = build_graph(
        agent_llm=RunnableLambda(fake_agent_fn),
        answer_llm=RunnableLambda(fake_answer_fn),
        max_steps=5,
        max_verify_retries=1,
    )

    res1 = run_onboarding_query(graph, "How does signing work?", "o/r", tmp_path, session_id="s1")
    assert res1.steps == 1
    assert res1.unverified_claims == []
    assert res1.citations == ["[src/signer.py:L1-L3]"]

    # Turn 2 on same session must reset steps and complete cleanly.
    res2 = run_onboarding_query(graph, "Follow up question?", "o/r", tmp_path, session_id="s1")
    assert res2.steps == 1
    assert res2.unverified_claims == []


def test_workflow_max_steps_guard_and_verify_retry_cap(tmp_path: Path) -> None:
    """Verify max_steps forces answer exit and verify retry caps cleanly at 1 retry."""
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")

    # Always emit a tool call so max_steps=2 must force exit after tools round 2.
    def looping_agent(_messages: list) -> AIMessage:
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "read_code",
                    "args": {"file_path": "app.py", "start_line": 1, "end_line": 1},
                    "id": "call_loop",
                }
            ],
        )

    # Emit a fake citation that fails verification twice to test retry cap.
    def hallucinating_answer(_messages: list) -> AIMessage:
        return AIMessage(content="See fake file [src/nope.py:L1-L5].")

    graph = build_graph(
        agent_llm=RunnableLambda(looping_agent),
        answer_llm=RunnableLambda(hallucinating_answer),
        max_steps=2,
        max_verify_retries=1,
    )

    result = run_onboarding_query(graph, "Test guards", "o/r", tmp_path, session_id="s2")
    assert result.steps >= 2
    assert result.verify_attempts == 2
    assert len(result.unverified_claims) == 1
    assert "src/nope.py" in result.unverified_claims[0]


def test_cli_reuses_existing_index_and_formats_output(tmp_path: Path) -> None:
    """Verify ensure_repo_indexed skips re-indexing when Chroma already has chunks."""
    repo_dir = tmp_path / "repos" / "owner__demo"
    (repo_dir / ".git").mkdir(parents=True)
    cfg = Settings(
        groq_api_key="gsk_test",
        gemini_api_key="AIza_test",
        data_dir=tmp_path,
    )
    fake_store = SimpleNamespace(
        collection=SimpleNamespace(get=lambda **_kwargs: {"ids": ["owner/demo:a.py:L1-L5"]})
    )

    repo_id, repo_root, newly_indexed = ensure_repo_indexed(
        "https://github.com/owner/demo",
        settings=cfg,
        vector_store=fake_store,  # type: ignore[arg-type]
    )
    assert repo_id == "owner/demo"
    assert repo_root == repo_dir
    assert newly_indexed is False

    rendered = format_query_result(
        AgentQueryResult(
            answer="Done [a.py:L1-L2].",
            citations=["[a.py:L1-L2]"],
            unverified_claims=[],
            steps=1,
            verify_attempts=0,
            latency_sec=0.42,
        )
    )
    assert "=== Answer ===" in rendered
    assert "[a.py:L1-L2]" in rendered
    assert "steps=1" in rendered
