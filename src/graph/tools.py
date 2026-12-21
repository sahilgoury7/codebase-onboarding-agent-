"""State-injected codebase tools (`search_code`, `read_code`, `grep_symbol`, `list_files`).

`repo_id` and `repo_root` are intentionally excluded from LLM tool schemas and
injected by the `tools` node wrapper to guarantee strict repository isolation.
"""

from fnmatch import fnmatch
from pathlib import Path
import re
from typing import Annotated, Any

from langchain_core.tools import tool
from langsmith import traceable
from pydantic import Field

from src.config import make_trace_input_sanitizer
from src.graph.state import EvidenceMap, merge_evidence
from src.ingestion.git_loader import is_secret_env_file, iter_filtered_files
from src.ingestion.vectorstore import CodebaseVectorStore

SEARCH_TOP_K = 5
MAX_SEARCH_SNIPPET_LINES = 30
WEAK_DISTANCE_THRESHOLD = 0.65
MAX_READ_LINES = 150
MAX_GREP_MATCHES = 20
MAX_LIST_FILES = 100

_sanitize_tool_inputs = make_trace_input_sanitizer("seen_evidence", "vector_store")


def _format_tool_output(result: tuple[str, EvidenceMap]) -> dict[str, Any]:
    """Serialize `(output_text, evidence)` concisely for LangSmith tool spans."""
    output_text, evidence = result
    return {
        "output": output_text,
        "tracked_files": len(evidence),
    }


def _resolve_safe_path(repo_root: Path, relative_path: str) -> Path:
    """Resolve `relative_path` inside `repo_root`, blocking traversal and secrets."""
    root_resolved = repo_root.resolve()
    cleaned = relative_path.strip().replace("\\", "/")
    candidate = root_resolved if not cleaned or cleaned == "." else (root_resolved / cleaned).resolve()

    if not candidate.is_relative_to(root_resolved):
        raise PermissionError("Security Error: Access denied outside repository root.")

    rel_parts = candidate.relative_to(root_resolved).parts
    if any(part.lower() == ".git" for part in rel_parts):
        raise PermissionError("Security Error: Access to `.git` internals is denied.")

    if candidate.name and is_secret_env_file(candidate.name):
        raise PermissionError("Security Error: Access to `.env` secret files is denied.")

    return candidate


@traceable(
    name="search_code",
    run_type="tool",
    process_inputs=_sanitize_tool_inputs,
    process_outputs=_format_tool_output,
)
def run_search_code(
    query: str,
    repo_id: str,
    seen_evidence: EvidenceMap,
    file_filter: str | None = None,
    vector_store: CodebaseVectorStore | None = None,
) -> tuple[str, EvidenceMap]:
    """Run semantic search via ChromaDB (`top_k=5`) and record hit line ranges."""
    cleaned_query = query.strip()
    if not cleaned_query:
        return "Error: search_code requires a non-empty query.", seen_evidence

    normalized_filter = file_filter.strip().replace("\\", "/") if file_filter else None
    store = vector_store or CodebaseVectorStore()

    try:
        hits = store.query(
            query_text=cleaned_query,
            repo_id=repo_id,
            top_k=SEARCH_TOP_K,
            file_filter=normalized_filter or None,
        )
    except Exception as exc:
        return f"Error querying vector store: {exc}. Try grep_symbol() or list_files().", seen_evidence

    if not hits:
        return (
            "No semantic matches found. Try broader keywords, grep_symbol(), or list_files().",
            seen_evidence,
        )

    updated_evidence = seen_evidence
    blocks: list[str] = []
    for hit in hits:
        snippet_lines = hit.text.splitlines()
        # Keep search snippets compact (~30 lines) to stay under Groq free-tier 8k TPM.
        if len(snippet_lines) > MAX_SEARCH_SNIPPET_LINES + 1:
            preview = "\n".join(snippet_lines[: MAX_SEARCH_SNIPPET_LINES + 1])
            shown_end = min(hit.end_line, hit.start_line + MAX_SEARCH_SNIPPET_LINES - 1)
            preview += f"\n... (truncated; call read_code('{hit.file_path}', {hit.start_line}, {hit.end_line}) for full range)"
        else:
            preview = hit.text
            shown_end = hit.end_line

        if hit.start_line >= 1 and shown_end >= hit.start_line:
            updated_evidence = merge_evidence(
                updated_evidence, hit.file_path, hit.start_line, shown_end
            )
        blocks.append(
            f"--- [{hit.file_path}:L{hit.start_line}-L{shown_end}] "
            f"(distance={hit.distance:.3f}) ---\n{preview}"
        )

    if min(hit.distance for hit in hits) > WEAK_DISTANCE_THRESHOLD:
        blocks.append(
            "Note: Semantic similarity is weak; try grep_symbol() for exact symbol names "
            "or list_files() to browse repository structure."
        )

    return "\n\n".join(blocks), updated_evidence


@traceable(
    name="read_code",
    run_type="tool",
    process_inputs=_sanitize_tool_inputs,
    process_outputs=_format_tool_output,
)
def run_read_code(
    file_path: str,
    repo_root: Path,
    seen_evidence: EvidenceMap,
    start_line: int = 1,
    end_line: int = 100,
) -> tuple[str, EvidenceMap]:
    """Read line-numbered lines from disk (max 150 lines/call) and record evidence."""
    if not file_path or not file_path.strip():
        return "Error: file_path cannot be empty. Call list_files() first.", seen_evidence

    try:
        target = _resolve_safe_path(repo_root, file_path)
    except PermissionError as exc:
        return str(exc), seen_evidence

    if not target.is_file():
        return (
            f"Error: File '{file_path}' not found. Call list_files() to check available paths.",
            seen_evidence,
        )

    rel_posix = target.relative_to(repo_root.resolve()).as_posix()
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    total_lines = len(lines)
    if total_lines == 0:
        return f"File: {rel_posix} is empty (0 lines).", seen_evidence

    clamped_start = max(1, start_line)
    if clamped_start > total_lines:
        return (
            f"Error: '{rel_posix}' has only {total_lines} lines (requested start_line={start_line}).",
            seen_evidence,
        )

    requested_end = max(clamped_start, end_line)
    clamped_end = min(total_lines, requested_end, clamped_start + MAX_READ_LINES - 1)
    was_capped = requested_end > clamped_end and clamped_end < total_lines

    numbered_lines = [
        f"{line_no}: {lines[line_no - 1]}"
        for line_no in range(clamped_start, clamped_end + 1)
    ]
    header = f"File: {rel_posix} (lines {clamped_start}-{clamped_end} of {total_lines})"
    parts = [header, *numbered_lines]
    if was_capped:
        parts.append(
            f"... (capped at {MAX_READ_LINES} lines; call read_code('{rel_posix}', "
            f"{clamped_end + 1}, {clamped_end + MAX_READ_LINES}) for more)"
        )

    updated_evidence = merge_evidence(seen_evidence, rel_posix, clamped_start, clamped_end)
    return "\n".join(parts), updated_evidence


@traceable(
    name="grep_symbol",
    run_type="tool",
    process_inputs=_sanitize_tool_inputs,
    process_outputs=_format_tool_output,
)
def run_grep_symbol(
    pattern: str,
    repo_root: Path,
    seen_evidence: EvidenceMap,
    file_glob: str | None = None,
    max_matches: int = MAX_GREP_MATCHES,
) -> tuple[str, EvidenceMap]:
    """Search exact identifiers/regex across repo files on disk (capped at 20 matches)."""
    cleaned_pattern = pattern.strip()
    if not cleaned_pattern:
        return "Error: grep_symbol requires a non-empty pattern.", seen_evidence

    try:
        compiled = re.compile(cleaned_pattern)
    except re.error:
        # Fall back to literal substring search if the LLM sends broken regex syntax.
        compiled = re.compile(re.escape(cleaned_pattern))

    glob_filter = file_glob.strip().replace("\\", "/") if file_glob else None
    matches: list[str] = []
    updated_evidence = seen_evidence
    truncated = False

    for rel_path in iter_filtered_files(repo_root):
        rel_posix = rel_path.as_posix()
        if glob_filter and not (
            fnmatch(rel_posix, glob_filter) or fnmatch(rel_path.name, glob_filter)
        ):
            continue

        content = (repo_root / rel_path).read_text(encoding="utf-8", errors="replace")
        for line_no, line_text in enumerate(content.splitlines(), start=1):
            if compiled.search(line_text):
                matches.append(f"{rel_posix}:{line_no}: {line_text.strip()}")
                updated_evidence = merge_evidence(updated_evidence, rel_posix, line_no, line_no)
                if len(matches) >= max_matches:
                    truncated = True
                    break
        if truncated:
            break

    if not matches:
        return (
            f"No matches found for '{cleaned_pattern}'. "
            "Try a shorter symbol name or call search_code() for conceptual search.",
            seen_evidence,
        )

    if truncated:
        matches.append(
            f"... (capped at {max_matches} matches; narrow with file_glob or a specific symbol)"
        )
    return "\n".join(matches), updated_evidence


@traceable(
    name="list_files",
    run_type="tool",
    process_inputs=_sanitize_tool_inputs,
    process_outputs=_format_tool_output,
)
def run_list_files(
    folder: str,
    repo_root: Path,
    seen_evidence: EvidenceMap,
    max_entries: int = MAX_LIST_FILES,
) -> tuple[str, EvidenceMap]:
    """List up to 100 filtered repository paths under `folder` (does not add code evidence)."""
    try:
        target_dir = _resolve_safe_path(repo_root, folder)
    except PermissionError as exc:
        return str(exc), seen_evidence

    if not target_dir.is_dir():
        return (
            f"Error: Folder '{folder}' not found. Call list_files(folder='') to see repo root.",
            seen_evidence,
        )

    root_resolved = repo_root.resolve()
    rel_paths: list[str] = []
    for sub_rel in iter_filtered_files(target_dir):
        full_rel = (target_dir / sub_rel).relative_to(root_resolved).as_posix()
        rel_paths.append(full_rel)

    rel_paths.sort()
    if not rel_paths:
        return f"No indexable files found inside '{folder or '.'}'.", seen_evidence

    shown = rel_paths[:max_entries]
    if len(rel_paths) > max_entries:
        shown.append(
            f"... ({len(rel_paths) - max_entries} more files; pass a subfolder to narrow)"
        )
    return "\n".join(shown), seen_evidence


# --- LLM-Facing Tool Schemas (no repo_id / repo_root exposed to the model) ---


@tool
def search_code(
    query: Annotated[str, Field(description="Conceptual search query about code behavior.")],
    file_filter: Annotated[
        str | None,
        Field(description="Optional relative file path filter, e.g. 'src/auth.py'."),
    ] = None,
) -> str:
    """Semantic search across the indexed repository. Use for conceptual questions."""
    return f"search_code({query!r}, file_filter={file_filter!r}) requires graph state."


@tool
def read_code(
    file_path: Annotated[str, Field(description="Relative file path inside repo, e.g. 'src/app.py'.")],
    start_line: Annotated[int, Field(description="1-indexed start line number (default 1).")] = 1,
    end_line: Annotated[int, Field(description="1-indexed end line number (max 150 lines).")] = 100,
) -> str:
    """Read line-numbered source code from a file (max 150 lines per call)."""
    return f"read_code({file_path!r}, {start_line}, {end_line}) requires graph state."


@tool
def grep_symbol(
    pattern: Annotated[str, Field(description="Exact function, class, variable, or regex pattern.")],
    file_glob: Annotated[
        str | None,
        Field(description="Optional glob pattern such as '*.py' or 'src/*.py'."),
    ] = None,
) -> str:
    """Find exact function, class, constant, or route references across files (max 20 matches)."""
    return f"grep_symbol({pattern!r}, file_glob={file_glob!r}) requires graph state."


@tool
def list_files(
    folder: Annotated[
        str,
        Field(description="Optional subfolder path (leave empty '' for repo root)."),
    ] = "",
) -> str:
    """List repository file paths (up to 100 entries) to inspect project layout."""
    return f"list_files({folder!r}) requires graph state."


AGENT_TOOLS = [search_code, read_code, grep_symbol, list_files]


def execute_tool_call(
    tool_name: str,
    tool_args: dict[str, Any],
    repo_id: str,
    repo_root: str | Path,
    seen_evidence: EvidenceMap,
    vector_store: CodebaseVectorStore | None = None,
) -> tuple[str, EvidenceMap]:
    """Dispatch a single LLM tool call with state-injected `repo_id` and `repo_root`."""
    root_path = Path(repo_root)

    if tool_name == "search_code":
        return run_search_code(
            query=str(tool_args.get("query", "")),
            repo_id=repo_id,
            seen_evidence=seen_evidence,
            file_filter=tool_args.get("file_filter"),
            vector_store=vector_store,
        )

    if tool_name == "read_code":
        # Accept common LLM alias keys (`line_start`/`line_end`) defensively.
        raw_start = tool_args.get("start_line", tool_args.get("line_start", 1))
        raw_end = tool_args.get("end_line", tool_args.get("line_end", 100))
        return run_read_code(
            file_path=str(tool_args.get("file_path", tool_args.get("path", ""))),
            repo_root=root_path,
            seen_evidence=seen_evidence,
            start_line=int(raw_start),
            end_line=int(raw_end),
        )

    if tool_name == "grep_symbol":
        return run_grep_symbol(
            pattern=str(tool_args.get("pattern", "")),
            repo_root=root_path,
            seen_evidence=seen_evidence,
            file_glob=tool_args.get("file_glob") or tool_args.get("path"),
        )

    if tool_name == "list_files":
        return run_list_files(
            folder=str(tool_args.get("folder", "")),
            repo_root=root_path,
            seen_evidence=seen_evidence,
        )

    return (
        f"Error: Unknown tool '{tool_name}'. Available tools: search_code, read_code, grep_symbol, list_files.",
        seen_evidence,
    )
