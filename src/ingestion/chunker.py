"""Line-aware, context-enriched code chunker preserving exact 1-indexed line numbers."""

from dataclasses import dataclass
from pathlib import Path

EXTENSION_LANGUAGE_MAP: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".sql": "sql",
    ".sh": "bash",
    ".ps1": "powershell",
    ".md": "markdown",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".toml": "toml",
    ".html": "html",
    ".css": "css",
    ".txt": "text",
}

FILENAME_LANGUAGE_MAP: dict[str, str] = {
    "dockerfile": "dockerfile",
    "makefile": "makefile",
    ".env.example": "dotenv",
}

# Patterns that signal a clean place to start a new chunk instead of splitting mid-block.
BOUNDARY_PREFIXES: tuple[str, ...] = (
    "def ",
    "async def ",
    "class ",
    "function ",
    "export function ",
    "export default ",
    "export class ",
    "func ",
    "struct ",
    "impl ",
    "interface ",
    "type ",
    "## ",
)


@dataclass(frozen=True)
class CodeChunk:
    """Single embedded text chunk paired with Chroma-compatible metadata."""

    chunk_id: str
    text: str
    metadata: dict[str, str | int]


def detect_language(file_path: Path) -> str:
    """Infer a normalized language label from filename or extension."""
    filename_lower = file_path.name.lower()
    if filename_lower in FILENAME_LANGUAGE_MAP:
        return FILENAME_LANGUAGE_MAP[filename_lower]
    return EXTENSION_LANGUAGE_MAP.get(file_path.suffix.lower(), "text")


def _is_boundary_line(line: str) -> bool:
    """Return True if a line is blank or begins a top-level code/markdown section."""
    stripped = line.lstrip()
    if not stripped:
        return True
    return stripped.startswith(BOUNDARY_PREFIXES)


def _choose_split_end(
    lines: list[str],
    start_idx: int,
    min_lines: int,
    max_lines: int,
) -> int:
    """Pick a clean 0-indexed exclusive end boundary within `[min_lines, max_lines]`."""
    total_lines = len(lines)
    hard_end = start_idx + max_lines
    if hard_end >= total_lines:
        return total_lines

    search_floor = start_idx + min_lines
    # Scan backwards from hard_end so chunks stay close to max_lines while respecting boundaries.
    for idx in range(hard_end, search_floor - 1, -1):
        if _is_boundary_line(lines[idx]):
            # Split right before the boundary line (or right after a blank line).
            return idx if lines[idx].strip() else idx + 1

    return hard_end


def chunk_text(
    repo_id: str,
    file_path: Path,
    content: str,
    min_lines: int = 55,
    max_lines: int = 80,
    overlap_lines: int = 12,
) -> list[CodeChunk]:
    """Split file content into line-aware chunks with prepended file/line headers."""
    if not content.strip():
        return []

    if min_lines < 1 or max_lines < min_lines:
        raise ValueError("Require 1 <= min_lines <= max_lines.")
    if overlap_lines < 0 or overlap_lines >= min_lines:
        raise ValueError("Require 0 <= overlap_lines < min_lines.")

    lines = content.splitlines()
    total_lines = len(lines)
    posix_path = file_path.as_posix()
    language = detect_language(file_path)

    chunks: list[CodeChunk] = []
    start_idx = 0

    while start_idx < total_lines:
        end_idx = _choose_split_end(lines, start_idx, min_lines=min_lines, max_lines=max_lines)
        # Guard against edge cases where boundary logic would yield an empty slice.
        if end_idx <= start_idx:
            end_idx = min(start_idx + max_lines, total_lines)

        start_line = start_idx + 1  # Convert 0-indexed slice start to 1-indexed line number.
        end_line = end_idx

        header = f"# File: {posix_path} | Lines: {start_line}-{end_line} | Language: {language}"
        body = "\n".join(lines[start_idx:end_idx])
        enriched_text = f"{header}\n{body}"

        chunks.append(
            CodeChunk(
                chunk_id=f"{repo_id}:{posix_path}:L{start_line}-L{end_line}",
                text=enriched_text,
                metadata={
                    "repo_id": repo_id,
                    "file_path": posix_path,
                    "start_line": start_line,
                    "end_line": end_line,
                    "language": language,
                },
            )
        )

        if end_idx >= total_lines:
            break

        # Ensure start_idx always moves strictly forward to prevent infinite loops.
        start_idx = max(start_idx + 1, end_idx - overlap_lines)

    return chunks


def chunk_repository_files(
    repo_id: str,
    repo_root: Path,
    files: list[Path],
    min_lines: int = 55,
    max_lines: int = 80,
    overlap_lines: int = 12,
) -> list[CodeChunk]:
    """Read and chunk all filtered repository files into CodeChunk records."""
    all_chunks: list[CodeChunk] = []
    for rel_path in files:
        full_path = repo_root / rel_path
        # Replace malformed byte sequences instead of crashing on unusual comment encodings.
        content = full_path.read_text(encoding="utf-8", errors="replace")
        all_chunks.extend(
            chunk_text(
                repo_id=repo_id,
                file_path=rel_path,
                content=content,
                min_lines=min_lines,
                max_lines=max_lines,
                overlap_lines=overlap_lines,
            )
        )
    return all_chunks
