"""LangGraph shared state schema and immutable evidence/turn-reset helpers."""

from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph.message import add_messages

EvidenceRange = tuple[int, int]
EvidenceMap = dict[str, list[EvidenceRange]]


class AgentState(TypedDict):
    """Shared state passed across the 4 LangGraph nodes (`agent -> tools -> answer -> verify`)."""

    # Appends new messages across turns instead of overwriting history.
    messages: Annotated[list[AnyMessage], add_messages]

    # Repository context injected into tools (never exposed as LLM parameters).
    repo_id: str
    repo_root: str

    # Per-question ephemeral fields that MUST reset on every new user turn.
    steps: int
    verify_attempts: int
    seen_evidence: EvidenceMap
    final_answer: str
    unverified_claims: list[str]


def _normalize_intervals(ranges: list[EvidenceRange]) -> list[EvidenceRange]:
    """Sort and merge overlapping/adjacent line ranges so coverage checks stay accurate."""
    if not ranges:
        return []
    sorted_ranges = sorted(ranges, key=lambda pair: (pair[0], pair[1]))
    merged: list[EvidenceRange] = [sorted_ranges[0]]
    for start, end in sorted_ranges[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + 1:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def merge_evidence(
    existing: EvidenceMap | None,
    file_path: str,
    start_line: int,
    end_line: int,
) -> EvidenceMap:
    """Return a new EvidenceMap with `(start_line, end_line)` merged for `file_path`."""
    if start_line < 1 or end_line < start_line:
        raise ValueError(f"Invalid line range ({start_line}, {end_line}) for {file_path}.")

    normalized_path = file_path.replace("\\", "/").lstrip("./")
    updated: EvidenceMap = {
        path: list(ranges) for path, ranges in (existing or {}).items()
    }
    current = updated.get(normalized_path, [])
    current.append((start_line, end_line))
    updated[normalized_path] = _normalize_intervals(current)
    return updated


def is_range_covered(
    evidence: EvidenceMap,
    file_path: str,
    start_line: int,
    end_line: int,
) -> bool:
    """Return True if `[start_line, end_line]` lies inside any observed evidence range."""
    normalized_path = file_path.replace("\\", "/").lstrip("./")
    for cov_start, cov_end in _normalize_intervals(evidence.get(normalized_path, [])):
        if cov_start <= start_line and end_line <= cov_end:
            return True
    return False


def build_turn_input(
    question: str,
    repo_id: str,
    repo_root: str,
) -> dict[str, Any]:
    """Create initial per-turn graph input with ephemeral guards cleanly reset."""
    return {
        "messages": [HumanMessage(content=question)],
        "repo_id": repo_id,
        "repo_root": repo_root,
        "steps": 0,
        "verify_attempts": 0,
        "seen_evidence": {},
        "final_answer": "",
        "unverified_claims": [],
    }
