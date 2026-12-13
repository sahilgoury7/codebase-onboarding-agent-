"""GitHub repository cloning, safety guardrails, and source-file noise filtering."""

from collections.abc import Iterator
from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil
import subprocess
from urllib.parse import urlparse

from src.config import Settings, get_settings

# Directories skipped during top-down traversal so we never descend into huge vendor trees.
IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        "node_modules",
        "dist",
        "build",
        "target",
        "out",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".next",
        ".nuxt",
        ".idea",
        ".vscode",
        "vendor",
        "coverage",
        "htmlcov",
    }
)

# Lock files and auto-generated dependency manifests add noise without onboarding value.
IGNORED_FILENAMES: frozenset[str] = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "poetry.lock",
        "pipfile.lock",
        "cargo.lock",
        "composer.lock",
        "gemfile.lock",
        ".ds_store",
        "thumbs.db",
    }
)

# Binary, media, archive, compiled, and raw notebook-JSON files skipped before reading.
IGNORED_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".svg",
        ".ico",
        ".webp",
        ".bmp",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".7z",
        ".rar",
        ".exe",
        ".dll",
        ".so",
        ".dylib",
        ".bin",
        ".pt",
        ".pth",
        ".onnx",
        ".safetensors",
        ".sqlite",
        ".sqlite3",
        ".db",
        ".woff",
        ".woff2",
        ".ttf",
        ".eot",
        ".otf",
        ".mp3",
        ".mp4",
        ".wav",
        ".mov",
        ".avi",
        ".pyc",
        ".pyo",
        ".class",
        ".jar",
        ".war",
        ".ipynb",
        ".min.js",
        ".min.css",
    }
)


class RepoTooLargeError(ValueError):
    """Raised when an indexable repository exceeds MAX_FILES_PER_REPO."""


@dataclass(frozen=True)
class RepoLoadResult:
    """Structured output returned after cloning and filtering a repository."""

    repo_id: str
    repo_root: Path
    commit_sha: str
    files: list[Path]
    skipped_count: int
    skipped_reasons: dict[str, int] = field(default_factory=dict)
    file_tree: str = ""


def parse_github_url(repo_url: str) -> tuple[str, str]:
    """Validate a public HTTPS GitHub URL and return `(repo_id, canonical_clone_url)`."""
    cleaned = repo_url.strip().rstrip("/")
    parsed = urlparse(cleaned)

    if parsed.scheme.lower() != "https" or parsed.netloc.lower() != "github.com":
        raise ValueError(
            "Only public HTTPS GitHub URLs are supported (e.g., https://github.com/owner/repo)."
        )

    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) != 2:
        raise ValueError(
            "Invalid GitHub repository URL. Expected format: https://github.com/<owner>/<repo>."
        )

    owner, repo = parts[0], parts[1].removesuffix(".git")
    if not owner or not repo or ".." in owner or ".." in repo:
        raise ValueError("Invalid owner or repository name in GitHub URL.")

    repo_id = f"{owner}/{repo}"
    canonical_url = f"https://github.com/{owner}/{repo}.git"
    return repo_id, canonical_url


def get_head_commit_sha(repo_root: Path) -> str:
    """Read the current HEAD commit SHA from a local git repository."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Failed to read git HEAD commit SHA: {result.stderr.strip()}")
    return result.stdout.strip()


def clone_or_get_repo(
    repo_url: str,
    repos_dir: Path,
    timeout_sec: int = 60,
) -> tuple[str, Path, str]:
    """Shallow-clone a public GitHub repo (`--depth 1`) or reuse an existing local clone."""
    repo_id, clone_url = parse_github_url(repo_url)
    # Flatten `owner/repo` to `owner__repo` to keep the local cache directory clean.
    target_dir = repos_dir / repo_id.replace("/", "__")

    if (target_dir / ".git").is_dir():
        return repo_id, target_dir, get_head_commit_sha(target_dir)

    repos_dir.mkdir(parents=True, exist_ok=True)
    # Disable interactive git credential prompts so private/missing repos fail immediately.
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}

    try:
        completed = subprocess.run(
            ["git", "clone", "--depth", "1", clone_url, str(target_dir)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise RuntimeError(
            f"Git clone timed out after {timeout_sec}s for {repo_id}. "
            "Repository may be too large for MVP limits."
        ) from exc

    if completed.returncode != 0:
        shutil.rmtree(target_dir, ignore_errors=True)
        stderr = completed.stderr.strip() or "Unknown git error"
        raise RuntimeError(
            f"Failed to clone {repo_id}. Ensure it is a valid public HTTPS repository. Details: {stderr}"
        )

    return repo_id, target_dir, get_head_commit_sha(target_dir)


def _is_binary_file(file_path: Path) -> bool:
    """Detect binary content by checking the first 2 KB for null bytes."""
    try:
        with file_path.open("rb") as handle:
            chunk = handle.read(2048)
    except OSError:
        return True
    return b"\x00" in chunk


def is_secret_env_file(filename: str) -> bool:
    """Block `.env` and `.env.*` secret files while allowing `.env.example` templates."""
    lower = filename.lower()
    if lower == ".env.example":
        return False
    return lower == ".env" or lower.startswith(".env.")


def iter_filtered_files(
    root_dir: Path,
    max_file_size_kb: int = 200,
    skipped_reasons: dict[str, int] | None = None,
) -> Iterator[Path]:
    """Yield sorted relative source paths under `root_dir`, skipping noise and secrets."""
    max_bytes = max_file_size_kb * 1024

    # topdown=True lets us prune IGNORED_DIRS in-place so os.walk never enters node_modules/.git.
    for current_root, dirnames, filenames in os.walk(root_dir, topdown=True):
        kept_dirs: list[str] = []
        for dirname in sorted(dirnames):
            if dirname.lower() in IGNORED_DIRS:
                if skipped_reasons is not None:
                    skipped_reasons["ignored_dir"] += 1
            else:
                kept_dirs.append(dirname)
        dirnames[:] = kept_dirs

        for filename in sorted(filenames):
            lower_name = filename.lower()
            full_path = Path(current_root) / filename

            if lower_name in IGNORED_FILENAMES or is_secret_env_file(lower_name):
                if skipped_reasons is not None:
                    skipped_reasons["lock_or_secret"] += 1
                continue

            if full_path.suffix.lower() in IGNORED_EXTENSIONS or lower_name.endswith(
                (".min.js", ".min.css")
            ):
                if skipped_reasons is not None:
                    skipped_reasons["binary_or_media"] += 1
                continue

            if full_path.stat().st_size > max_bytes:
                if skipped_reasons is not None:
                    skipped_reasons["too_large"] += 1
                continue

            if _is_binary_file(full_path):
                if skipped_reasons is not None:
                    skipped_reasons["binary_or_media"] += 1
                continue

            yield full_path.relative_to(root_dir)


def scan_repository_files(
    repo_root: Path,
    max_files: int = 500,
    max_file_size_kb: int = 200,
) -> tuple[list[Path], dict[str, int]]:
    """Walk `repo_root`, filter out noise/binaries/oversized files, and enforce `max_files`."""
    if not repo_root.is_dir():
        raise FileNotFoundError(f"Repository path does not exist: {repo_root}")

    kept_files: list[Path] = []
    skipped_reasons: dict[str, int] = {
        "ignored_dir": 0,
        "lock_or_secret": 0,
        "binary_or_media": 0,
        "too_large": 0,
    }

    for rel_path in iter_filtered_files(
        repo_root,
        max_file_size_kb=max_file_size_kb,
        skipped_reasons=skipped_reasons,
    ):
        kept_files.append(rel_path)
        if len(kept_files) > max_files:
            raise RepoTooLargeError(
                f"Repository exceeds MAX_FILES_PER_REPO={max_files} indexable files. "
                "Use a smaller repository (< 500 source files) for this MVP."
            )

    if not kept_files:
        raise ValueError("No indexable source files found in repository.")

    kept_files.sort(key=lambda p: p.as_posix())
    return kept_files, skipped_reasons


def build_file_tree(files: list[Path], max_entries: int = 100) -> str:
    """Format sorted relative file paths into a bounded preview string."""
    lines = [path.as_posix() for path in files[:max_entries]]
    if len(files) > max_entries:
        lines.append(f"... ({len(files) - max_entries} more files)")
    return "\n".join(lines)


def load_and_scan_repo(
    repo_url: str,
    settings: Settings | None = None,
) -> RepoLoadResult:
    """Clone (or reuse) a public GitHub repo and return filtered source paths + metadata."""
    cfg = settings or get_settings()
    cfg.ensure_directories()

    repo_id, repo_root, commit_sha = clone_or_get_repo(
        repo_url=repo_url,
        repos_dir=cfg.repos_dir,
        timeout_sec=cfg.clone_timeout_sec,
    )
    files, skipped_reasons = scan_repository_files(
        repo_root=repo_root,
        max_files=cfg.max_files_per_repo,
        max_file_size_kb=cfg.max_file_size_kb,
    )
    skipped_count = sum(skipped_reasons.values())
    file_tree = build_file_tree(files)

    return RepoLoadResult(
        repo_id=repo_id,
        repo_root=repo_root,
        commit_sha=commit_sha,
        files=files,
        skipped_count=skipped_count,
        skipped_reasons=skipped_reasons,
        file_tree=file_tree,
    )
