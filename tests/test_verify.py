"""Phase 2 Step 4 tests: deterministic citation verifier, content normalizer, and trimmer."""

from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.graph.nodes import (
    extract_citations,
    extract_text_content,
    trim_messages_for_llm,
    verify_citations,
    verify_node,
)
from src.graph.state import build_turn_input


def test_extract_text_content_handles_groq_str_and_gemini_blocks() -> None:
    """Handle both plain strings (Groq) and structured text blocks (Gemini 3 Flash)."""
    assert extract_text_content("Hello") == "Hello"
    gemini_blocks = [
        {"type": "text", "text": "Line 1", "extras": {"signature": "abc"}},
        {"type": "text", "text": "Line 2"},
    ]
    assert extract_text_content(gemini_blocks) == "Line 1\nLine 2"


def test_trim_messages_for_llm_drops_old_tool_dumps_safely() -> None:
    """Drop past ToolMessage dumps in matched pairs while keeping current turn intact."""
    messages = [
        HumanMessage(content="Turn 1 Q"),
        AIMessage(
            content="",
            tool_calls=[{"name": "search_code", "args": {"query": "q1"}, "id": "call_1"}],
        ),
        ToolMessage(content="HUGE RAW CODE DUMP 1", tool_call_id="call_1", name="search_code"),
        AIMessage(content="Turn 1 Answer"),
        HumanMessage(content="Turn 2 Q"),
        AIMessage(
            content="",
            tool_calls=[{"name": "read_code", "args": {"file_path": "a.py"}, "id": "call_2"}],
        ),
        ToolMessage(content="CURRENT TURN CODE", tool_call_id="call_2", name="read_code"),
    ]

    trimmed = trim_messages_for_llm(messages, max_past_turns=3)
    contents = [m.content for m in trimmed]

    # Past turn's ToolMessage and tool_calls AIMessage must be gone; Q&A remains.
    assert "HUGE RAW CODE DUMP 1" not in contents
    assert contents[0] == "Turn 1 Q"
    assert contents[1] == "Turn 1 Answer"
    # Current turn must preserve HumanMessage + AIMessage(tool_calls) + ToolMessage intact.
    assert contents[2] == "Turn 2 Q"
    assert isinstance(trimmed[3], AIMessage) and trimmed[3].tool_calls
    assert isinstance(trimmed[4], ToolMessage) and trimmed[4].content == "CURRENT TURN CODE"


def test_verify_citations_catches_fake_file_out_of_bounds_and_unread(tmp_path: Path) -> None:
    """Catch missing files, out-of-range lines, and unread files at $0 LLM cost."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "auth.py").write_text("line1\nline2\nline3\n", encoding="utf-8")
    (tmp_path / "src" / "unread.py").write_text("secret_a\nsecret_b\n", encoding="utf-8")

    evidence = {"src/auth.py": [(1, 3)]}

    # Valid citation covered by seen_evidence -> 0 issues
    assert verify_citations("Works [src/auth.py:L1-L2].", tmp_path, evidence) == []

    # Fake file
    fake_issues = verify_citations("See [src/ghost.py:L1-L2].", tmp_path, evidence)
    assert len(fake_issues) == 1 and "does not exist" in fake_issues[0]

    # Out-of-bounds line range (file has only 3 lines)
    oob_issues = verify_citations("See [src/auth.py:L1-L10].", tmp_path, evidence)
    assert len(oob_issues) == 1 and "Invalid line range" in oob_issues[0]

    # File exists on disk, but agent never read it in this session!
    unread_issues = verify_citations("See [src/unread.py:L1-L2].", tmp_path, evidence)
    assert len(unread_issues) == 1 and "Unread citation" in unread_issues[0]


def test_verify_node_retry_and_no_proof_handling(tmp_path: Path) -> None:
    """Verify 1-retry feedback loop, honest no-proof pass, and missing-citation check."""
    (tmp_path / "app.py").write_text("a = 1\nb = 2\n", encoding="utf-8")

    # Honest "proof nahi mila" must pass even when seen_evidence is non-empty and 0 citations exist.
    no_proof_state = build_turn_input("Where is payment?", "o/r", str(tmp_path))
    no_proof_state["seen_evidence"] = {"app.py": [(1, 2)]}
    no_proof_state["final_answer"] = "Codebase mein iska proof nahi mila."
    assert verify_node(no_proof_state) == {"unverified_claims": []}

    # Missing citation when evidence was read -> triggers verify_attempts=1 + feedback message.
    missing_cite_state = build_turn_input("What is a?", "o/r", str(tmp_path))
    missing_cite_state["seen_evidence"] = {"app.py": [(1, 2)]}
    missing_cite_state["final_answer"] = "The variable a is set to 1."
    res_first = verify_node(missing_cite_state)
    assert res_first["verify_attempts"] == 1
    assert len(res_first["unverified_claims"]) == 1
    assert res_first["messages"][0].additional_kwargs.get("verify_feedback") is True

    # Retry exhausted (verify_attempts=1) -> surfaces unverified_claims without injecting retry prompt.
    missing_cite_state["verify_attempts"] = 1
    res_second = verify_node(missing_cite_state)
    assert res_second["verify_attempts"] == 2
    assert "messages" not in res_second
    assert extract_citations("[src/a.py:L5]") == [("src/a.py", 5, 5)]
    assert extract_citations("[src/a.py:L1-L5, src/b.py:L10-L12]") == [
        ("src/a.py", 1, 5),
        ("src/b.py", 10, 12),
    ]
    assert extract_citations("[src/itsdangerous/serializer.py:40-47]") == [
        ("src/itsdangerous/serializer.py", 40, 47)
    ]
