"""LangGraph nodes (`agent`, `tools`, `answer`, `verify`) and turn-boundary trimmer."""

from collections.abc import Callable, Sequence
from pathlib import Path
import re
from typing import Any

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable
from langsmith import traceable

from src.config import attach_trace_metadata, get_settings, make_trace_input_sanitizer
from src.graph.state import AgentState, EvidenceMap, is_range_covered
from src.graph.tools import AGENT_TOOLS, execute_tool_call
from src.ingestion.vectorstore import CodebaseVectorStore
from src.llm.factory import build_llm

# Matches bracketed citation blocks like `[a.py:L1-L5]`, `[a.py:1-5]`, or `[a.py:L1-L5, b.py:10-12]`.
BRACKET_BLOCK_PATTERN = re.compile(r"\[([^\[\]]+:[Ll]?\d+[^\[\]]*)\]")
CITATION_PATTERN = re.compile(r"([A-Za-z0-9_./\\-]+):[Ll]?(\d+)(?:-[Ll]?(\d+))?")

NO_PROOF_MARKERS: tuple[str, ...] = (
    "proof nahi mila",
    "no proof found",
    "not found in the codebase",
    "not found in the inspected",
    "cannot verify from the codebase",
)

AGENT_SYSTEM_PROMPT = """You are a senior Codebase Onboarding Agent investigating repository `{repo_id}`.
You have 4 tools:
- `search_code(query, file_filter)`: Semantic search for concepts/architecture.
- `grep_symbol(pattern, file_glob)`: Exact symbol, class, function, config key, or route search.
- `read_code(file_path, start_line, end_line)`: Read exact line-numbered code (max 150 lines).
- `list_files(folder)`: Inspect folder/file layout.

Rules:
1. Explore efficiently (current tool step: {steps}/{max_steps}). Usually 1-3 targeted calls are enough; use `read_code` only for lines you actually need.
2. Never guess file paths or line numbers. If evidence is missing after 1-2 checks, stop calling tools so the answer step can report it honestly.
3. Once you have enough line-numbered evidence to answer the question accurately, stop immediately (do NOT call more tools)."""

ANSWER_SYSTEM_PROMPT = """You are writing the final grounded onboarding answer for repository `{repo_id}`.
Strict Grounding Rules:
1. Give a clear, helpful developer explanation (2-6 concise sentences or bullets) answering the user's question directly—do NOT output only a raw list of file paths.
2. Cite every technical claim inline using exact format `[relative/path.py:Lstart-Lend]` or `[relative/path.py:Lline]` copied ONLY from the tool outputs in this conversation.
3. Never invent or guess file paths or line numbers that were not observed in tool results.
4. Match the user's language strictly: if the user wrote in English, reply ONLY in English; if the user wrote in Hinglish (Hindi in Latin script), reply in Hinglish (Latin script, never Devanagari).
5. If the inspected codebase evidence does not answer the question, state clearly: "Not found in the codebase." (or "Codebase mein iska proof nahi mila." when replying in Hinglish). Never guess."""


def extract_text_content(content: Any) -> str:
    """Normalize `AIMessage.content` across Groq (`str`) and Gemini 3 (`list[dict]`)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(part for part in parts if part).strip()
    return str(content)


def _is_user_turn_start(message: AnyMessage) -> bool:
    """Return True if `message` is an actual user question (not internal verify feedback)."""
    return isinstance(message, HumanMessage) and not bool(
        message.additional_kwargs.get("verify_feedback")
    )


def trim_messages_for_llm(
    messages: Sequence[AnyMessage],
    max_past_turns: int = 3,
) -> list[AnyMessage]:
    """Keep recent clean Q&A pairs and the full current turn, dropping old ToolMessage dumps.

    Completed past turns keep only `(HumanMessage, final AIMessage)` so Groq free-tier TPM
    limits are preserved and no orphaned `ToolMessage` / `AIMessage(tool_calls)` remain.
    """
    if not messages:
        return []

    turn_indices = [idx for idx, msg in enumerate(messages) if _is_user_turn_start(msg)]
    if not turn_indices:
        return list(messages)

    current_start = turn_indices[-1]
    past_starts = turn_indices[:-1][-max_past_turns:]

    trimmed: list[AnyMessage] = []
    for pos, start_idx in enumerate(past_starts):
        # End slice right before the next recorded turn start (even if earlier turns were truncated).
        orig_pos = turn_indices.index(start_idx)
        end_idx = turn_indices[orig_pos + 1]
        turn_slice = messages[start_idx:end_idx]

        user_msg = turn_slice[0]
        final_ai: AIMessage | None = None
        for msg in reversed(turn_slice[1:]):
            if isinstance(msg, AIMessage) and not msg.tool_calls:
                final_ai = AIMessage(content=extract_text_content(msg.content))
                break

        trimmed.append(user_msg)
        if final_ai is not None and final_ai.content:
            trimmed.append(final_ai)

    # Preserve every message of the active turn intact so tool_call_id pairs stay valid.
    trimmed.extend(messages[current_start:])
    return trimmed


def extract_citations(text: str) -> list[tuple[str, int, int]]:
    """Extract normalized `(file_path, start_line, end_line)` tuples from `[path:Lstart-Lend]`."""
    citations: list[tuple[str, int, int]] = []
    for block_match in BRACKET_BLOCK_PATTERN.finditer(text):
        for match in CITATION_PATTERN.finditer(block_match.group(1)):
            raw_path = match.group(1).replace("\\", "/").lstrip("./")
            start_line = int(match.group(2))
            end_line = int(match.group(3)) if match.group(3) else start_line
            citations.append((raw_path, start_line, end_line))
    return citations


def _declares_no_proof(answer_text: str) -> bool:
    """Return True if the answer explicitly states that evidence was not found."""
    lowered = answer_text.lower()
    return any(marker in lowered for marker in NO_PROOF_MARKERS)


def _format_verify_output(issues: list[str]) -> dict[str, Any]:
    """Serialize citation verification outcome concisely for LangSmith spans."""
    return {
        "passed": len(issues) == 0,
        "issues_count": len(issues),
        "issues": issues,
    }


@traceable(
    name="verify_citations",
    run_type="chain",
    process_inputs=make_trace_input_sanitizer("seen_evidence"),
    process_outputs=_format_verify_output,
)
def verify_citations(
    answer_text: str,
    repo_root: Path,
    seen_evidence: EvidenceMap,
) -> list[str]:
    """Deterministically validate citations against disk files, line bounds, and `seen_evidence`."""
    citations = extract_citations(answer_text)
    attach_trace_metadata(
        {
            "citations_count": len(citations),
            "evidence_files": len(seen_evidence),
        }
    )
    if not citations:
        if seen_evidence and not _declares_no_proof(answer_text):
            return [
                "Answer has no `[file_path:Lstart-Lend]` citations despite inspected code evidence."
            ]
        return []

    issues: list[str] = []
    root_resolved = repo_root.resolve()
    line_count_cache: dict[str, int] = {}

    for rel_path, start_line, end_line in citations:
        candidate = (root_resolved / rel_path).resolve()
        if not candidate.is_relative_to(root_resolved) or not candidate.is_file():
            issues.append(f"Cited file does not exist in repo: `{rel_path}`.")
            continue

        if rel_path not in line_count_cache:
            line_count_cache[rel_path] = len(
                candidate.read_text(encoding="utf-8", errors="replace").splitlines()
            )
        total_lines = line_count_cache[rel_path]

        if start_line < 1 or end_line < start_line or end_line > total_lines:
            issues.append(
                f"Invalid line range L{start_line}-L{end_line} for `{rel_path}` "
                f"(file has {total_lines} lines)."
            )
            continue

        if not is_range_covered(seen_evidence, rel_path, start_line, end_line):
            issues.append(
                f"Unread citation `[{rel_path}:L{start_line}-L{end_line}]`: "
                "read or search those lines with a tool before citing."
            )

    return issues


def verify_node(state: AgentState) -> dict[str, Any]:
    """Pure Python `$0` node validating `final_answer` citations against disk and `seen_evidence`."""
    answer_text = state.get("final_answer", "")
    repo_root = Path(state["repo_root"])
    seen_evidence = state.get("seen_evidence", {})
    attempts = state.get("verify_attempts", 0)

    issues = verify_citations(answer_text, repo_root=repo_root, seen_evidence=seen_evidence)
    if not issues:
        return {"unverified_claims": []}

    new_attempts = attempts + 1
    if attempts == 0:
        feedback = (
            "Citation verification failed:\n- "
            + "\n- ".join(issues)
            + "\nUse tools to inspect the exact file/lines and fix your citations."
        )
        return {
            "verify_attempts": new_attempts,
            "unverified_claims": issues,
            "messages": [
                HumanMessage(content=feedback, additional_kwargs={"verify_feedback": True})
            ],
        }

    return {
        "verify_attempts": new_attempts,
        "unverified_claims": issues,
    }


def build_nodes(
    agent_llm: Runnable | None = None,
    answer_llm: Runnable | None = None,
    vector_store: CodebaseVectorStore | None = None,
    max_steps: int | None = None,
) -> dict[str, Callable[[AgentState], dict[str, Any]]]:
    """Create the 4 LangGraph node callables (`agent`, `tools`, `answer`, `verify`)."""
    settings = get_settings()
    resolved_max_steps = max_steps if max_steps is not None else settings.max_agent_steps
    bound_llm = agent_llm if agent_llm is not None else build_llm(tools=AGENT_TOOLS)
    unbound_llm = answer_llm if answer_llm is not None else build_llm(tools=None)

    def agent_node(state: AgentState) -> dict[str, Any]:
        trimmed = trim_messages_for_llm(state["messages"])
        system_msg = SystemMessage(
            content=AGENT_SYSTEM_PROMPT.format(
                repo_id=state["repo_id"],
                steps=state.get("steps", 0),
                max_steps=resolved_max_steps,
            )
        )
        ai_msg = bound_llm.invoke([system_msg, *trimmed])
        return {"messages": [ai_msg]}

    def tools_node(state: AgentState) -> dict[str, Any]:
        last_msg = state["messages"][-1]
        tool_calls = getattr(last_msg, "tool_calls", None) or []
        evidence: EvidenceMap = dict(state.get("seen_evidence", {}))
        tool_messages: list[ToolMessage] = []

        for call in tool_calls:
            tool_name = str(call.get("name", ""))
            tool_args = call.get("args") or {}
            tool_call_id = str(call.get("id", ""))
            try:
                output_text, evidence = execute_tool_call(
                    tool_name=tool_name,
                    tool_args=tool_args,
                    repo_id=state["repo_id"],
                    repo_root=state["repo_root"],
                    seen_evidence=evidence,
                    vector_store=vector_store,
                )
            except Exception as exc:
                output_text = f"Error executing `{tool_name}`: {exc}"

            tool_messages.append(
                ToolMessage(content=output_text, tool_call_id=tool_call_id, name=tool_name)
            )

        return {
            "messages": tool_messages,
            "steps": state.get("steps", 0) + 1,
            "seen_evidence": evidence,
        }

    def answer_node(state: AgentState) -> dict[str, Any]:
        trimmed = trim_messages_for_llm(state["messages"])
        # Drop agent's trailing "Ready to answer" AIMessage so the model doesn't treat it as finished.
        while trimmed and isinstance(trimmed[-1], AIMessage) and not trimmed[-1].tool_calls:
            trimmed.pop()
        # End on a HumanMessage instruction so both Groq and Gemini synthesize cleanly.
        trimmed.append(
            HumanMessage(
                content=(
                    "Using ONLY the tool evidence above, explain the answer clearly and concisely "
                    "with inline `[file_path:Lstart-Lend]` citations. Reply ONLY in English if the user's "
                    "question is in English, or in Hinglish (Latin script, not Devanagari) if the user's "
                    "question is in Hinglish. If evidence is missing, state 'Not found in the codebase.' "
                    "(or 'Codebase mein iska proof nahi mila.' when replying in Hinglish)."
                )
            )
        )
        system_msg = SystemMessage(
            content=ANSWER_SYSTEM_PROMPT.format(repo_id=state["repo_id"])
        )
        ai_msg = unbound_llm.invoke([system_msg, *trimmed])
        clean_text = extract_text_content(ai_msg.content)
        return {
            "messages": [AIMessage(content=clean_text)],
            "final_answer": clean_text,
        }

    return {
        "agent": agent_node,
        "tools": tools_node,
        "answer": answer_node,
        "verify": verify_node,
    }
