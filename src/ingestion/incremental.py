"""Incremental `git diff` indexing with delete-then-add Chroma sync and fallback."""

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import time

from langsmith import traceable

from src.config import (
    Settings,
    attach_trace_metadata,
    get_settings,
    make_trace_input_sanitizer,
)
from src.ingestion.chunker import chunk_repository_files
from src.ingestion.git_loader import (
    IGNORED_DIRS,
    IGNORED_EXTENSIONS,
    IGNORED_FILENAMES,
    _is_binary_file,
    get_head_commit_sha,
    is_secret_env_file,
    parse_github_url,
    scan_repository_files,
)
from src.ingestion.manifest import IndexManifestStore, RepoManifestEntry
from src.ingestion.vectorstore import CodebaseVectorStore, index_repository


@dataclass(frozen=True)
class SyncResult:
    """Summary of an incremental or full repository sync run."""

    repo_id: str
    mode: str  # "full" | "incremental" | "noop" | "full_fallback"
    old_commit_sha: str | None
    new_commit_sha: str
    files_added: int
    files_modified: int
    files_deleted: int
    chunks_added: int
    total_repo_files: int
    sync_time_sec: float


def _is_indexable_rel_path(
    repo_root: Path,
    rel_path: Path,
    max_file_size_kb: int = 200,
) -> bool:
    """Apply the same noise/secret/size/binary guards as `git_loader` to a single diff path."""
    full_path = repo_root / rel_path
    if not full_path.is_file():
        return False

    # Check every parent directory component against IGNORED_DIRS.
    if any(part.lower() in IGNORED_DIRS for part in rel_path.parts[:-1]):
        return False

    lower_name = rel_path.name.lower()
    if lower_name in IGNORED_FILENAMES or is_secret_env_file(lower_name):
        return False

    if rel_path.suffix.lower() in IGNORED_EXTENSIONS or lower_name.endswith(
        (".min.js", ".min.css")
    ):
        return False

    if full_path.stat().st_size > max_file_size_kb * 1024:
        return False

    return not _is_binary_file(full_path)


def _pull_ff_only(repo_root: Path, timeout_sec: int = 60) -> bool:
    """Fast-forward pull latest remote commits; return False if history diverged."""
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    try:
        completed = subprocess.run(
            ["git", "pull", "--ff-only"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=env,
            check=False,
        )
        return completed.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def _commit_exists(repo_root: Path, commit_sha: str) -> bool:
    """Return True if `commit_sha` exists in local git history."""
    res = subprocess.run(
        ["git", "cat-file", "-e", f"{commit_sha}^{{commit}}"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    return res.returncode == 0


def _extract_git_diff(
    repo_root: Path,
    old_sha: str,
    new_sha: str,
) -> dict[str, list[Path]] | None:
    """Run `git diff --name-status --no-renames` and bucket paths into A/M/D.

    Returns `None` if `old_sha` is missing (e.g. shallow history or force-push),
    signaling the caller to perform a clean full re-index.
    """
    if not _commit_exists(repo_root, old_sha):
        return None

    res = subprocess.run(
        ["git", "diff", "--name-status", "--no-renames", old_sha, new_sha],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        return None

    changes: dict[str, list[Path]] = {"A": [], "M": [], "D": []}
    for raw_line in res.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split("\t", maxsplit=1)
        if len(parts) != 2:
            continue
        status_code = parts[0][0].upper()
        rel_path = Path(parts[1].strip())
        if status_code in changes:
            changes[status_code].append(rel_path)

    return changes


def _run_full_index_and_record(
    repo_url: str,
    mode: str,
    old_sha: str | None,
    settings: Settings,
    vector_store: CodebaseVectorStore,
    manifest_store: IndexManifestStore,
    started_at: float,
) -> SyncResult:
    """Perform a full re-index and record manifest entry last (crash-safe)."""
    summary = index_repository(
        repo_url=repo_url,
        settings=settings,
        vector_store=vector_store,
    )
    entry = RepoManifestEntry.create(
        repo_id=summary.repo_id,
        commit_sha=summary.commit_sha,
        embedding_model=vector_store.expected_model,
        embedding_dim=int(vector_store.expected_dim or -1),
        files_indexed=summary.files_indexed,
        total_chunks=summary.total_chunks,
    )
    manifest_store.upsert_repo(entry)

    return SyncResult(
        repo_id=summary.repo_id,
        mode=mode,
        old_commit_sha=old_sha,
        new_commit_sha=summary.commit_sha,
        files_added=summary.files_indexed,
        files_modified=0,
        files_deleted=0,
        chunks_added=summary.total_chunks,
        total_repo_files=summary.files_indexed,
        sync_time_sec=round(time.perf_counter() - started_at, 3),
    )


@traceable(
    name="sync_repository",
    run_type="chain",
    tags=["ingestion"],
    process_inputs=make_trace_input_sanitizer("settings", "vector_store", "manifest_store"),
)
def sync_repository(
    repo_url: str,
    settings: Settings | None = None,
    vector_store: CodebaseVectorStore | None = None,
    manifest_store: IndexManifestStore | None = None,
    pull_remote: bool = True,
) -> SyncResult:
    """Synchronize a repository into ChromaDB incrementally via `git diff` when possible."""
    result = _sync_repository_impl(
        repo_url=repo_url,
        settings=settings,
        vector_store=vector_store,
        manifest_store=manifest_store,
        pull_remote=pull_remote,
    )
    attach_trace_metadata(
        {
            "repo_id": result.repo_id,
            "mode": result.mode,
            "files_added": result.files_added,
            "files_modified": result.files_modified,
            "files_deleted": result.files_deleted,
            "chunks_added": result.chunks_added,
        },
        tags=[f"repo:{result.repo_id}", f"sync:{result.mode}"],
    )
    return result


def _sync_repository_impl(
    repo_url: str,
    settings: Settings | None = None,
    vector_store: CodebaseVectorStore | None = None,
    manifest_store: IndexManifestStore | None = None,
    pull_remote: bool = True,
) -> SyncResult:
    """Execute incremental git-diff sync with full fallback when needed."""
    cfg = settings or get_settings()
    cfg.ensure_directories()
    store = vector_store or CodebaseVectorStore(persist_dir=cfg.chroma_dir)
    manifests = manifest_store or IndexManifestStore(manifest_path=cfg.manifest_path)

    started_at = time.perf_counter()
    repo_id, _ = parse_github_url(repo_url)
    repo_root = cfg.repos_dir / repo_id.replace("/", "__")

    existing_entry = manifests.get_repo(repo_id)
    if not (repo_root / ".git").is_dir() or existing_entry is None:
        return _run_full_index_and_record(
            repo_url=repo_url,
            mode="full",
            old_sha=None,
            settings=cfg,
            vector_store=store,
            manifest_store=manifests,
            started_at=started_at,
        )

    expected_dim = int(store.expected_dim or -1)
    if (
        existing_entry.embedding_model != store.expected_model
        or existing_entry.embedding_dim != expected_dim
    ):
        return _run_full_index_and_record(
            repo_url=repo_url,
            mode="full_fallback",
            old_sha=existing_entry.commit_sha,
            settings=cfg,
            vector_store=store,
            manifest_store=manifests,
            started_at=started_at,
        )

    if pull_remote and not _pull_ff_only(repo_root, timeout_sec=cfg.clone_timeout_sec):
        return _run_full_index_and_record(
            repo_url=repo_url,
            mode="full_fallback",
            old_sha=existing_entry.commit_sha,
            settings=cfg,
            vector_store=store,
            manifest_store=manifests,
            started_at=started_at,
        )

    new_sha = get_head_commit_sha(repo_root)
    if new_sha == existing_entry.commit_sha:
        return SyncResult(
            repo_id=repo_id,
            mode="noop",
            old_commit_sha=existing_entry.commit_sha,
            new_commit_sha=new_sha,
            files_added=0,
            files_modified=0,
            files_deleted=0,
            chunks_added=0,
            total_repo_files=existing_entry.files_indexed,
            sync_time_sec=round(time.perf_counter() - started_at, 3),
        )

    changes = _extract_git_diff(repo_root, existing_entry.commit_sha, new_sha)
    if changes is None:
        return _run_full_index_and_record(
            repo_url=repo_url,
            mode="full_fallback",
            old_sha=existing_entry.commit_sha,
            settings=cfg,
            vector_store=store,
            manifest_store=manifests,
            started_at=started_at,
        )

    # Delete-then-add prevents stale ghost chunks when modified files shrink.
    for deleted_path in changes["D"]:
        store.delete_file_chunks(repo_id, deleted_path.as_posix())

    for modified_path in changes["M"]:
        store.delete_file_chunks(repo_id, modified_path.as_posix())

    files_to_embed = [
        path
        for path in (*changes["A"], *changes["M"])
        if _is_indexable_rel_path(repo_root, path, max_file_size_kb=cfg.max_file_size_kb)
    ]
    for added_path in changes["A"]:
        if added_path in files_to_embed:
            store.delete_file_chunks(repo_id, added_path.as_posix())

    new_chunks = chunk_repository_files(
        repo_id=repo_id,
        repo_root=repo_root,
        files=files_to_embed,
    )
    chunks_added = store.add_chunks(new_chunks)

    current_files, _ = scan_repository_files(
        repo_root=repo_root,
        max_files=cfg.max_files_per_repo,
        max_file_size_kb=cfg.max_file_size_kb,
    )
    repo_chunk_count = len(
        store.collection.get(where={"repo_id": repo_id}, include=[]).get("ids", [])
    )

    # Commit manifest ONLY after Chroma deletes and new embeddings succeed.
    manifests.upsert_repo(
        RepoManifestEntry.create(
            repo_id=repo_id,
            commit_sha=new_sha,
            embedding_model=store.expected_model,
            embedding_dim=expected_dim,
            files_indexed=len(current_files),
            total_chunks=repo_chunk_count,
        )
    )

    return SyncResult(
        repo_id=repo_id,
        mode="incremental",
        old_commit_sha=existing_entry.commit_sha,
        new_commit_sha=new_sha,
        files_added=len(changes["A"]),
        files_modified=len(changes["M"]),
        files_deleted=len(changes["D"]),
        chunks_added=chunks_added,
        total_repo_files=len(current_files),
        sync_time_sec=round(time.perf_counter() - started_at, 3),
    )
