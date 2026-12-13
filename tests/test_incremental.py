"""Phase 3 tests: crash-safe manifest store and incremental git diff indexing."""

from pathlib import Path
import subprocess
from typing import Any

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings, Space
import pytest

from src.config import Settings
from src.ingestion.incremental import sync_repository
from src.ingestion.manifest import IndexManifestStore, RepoManifestEntry
from src.ingestion.vectorstore import CodebaseVectorStore


class _CountingFakeEmbedder(EmbeddingFunction[Documents]):
    """Offline embedder counting embedded chunks and supporting simulated 429 failures."""

    def __init__(self, model: str = "fake-embed", dim: int = 4, fail_next: bool = False) -> None:
        self.model = model
        self.dim = dim
        self.fail_next = fail_next
        self.embedded_docs_count = 0

    @staticmethod
    def name() -> str:
        return "counting-fake-embedder"

    def default_space(self) -> Space:
        return "cosine"

    def get_config(self) -> dict[str, Any]:
        return {"model": self.model, "output_dimensionality": self.dim}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "_CountingFakeEmbedder":
        return _CountingFakeEmbedder(
            model=str(config.get("model", "fake-embed")),
            dim=int(config.get("output_dimensionality", 4)),
        )

    def __call__(self, input: Documents) -> Embeddings:
        if self.fail_next:
            raise RuntimeError("Simulated 429 mid-sync failure")
        self.embedded_docs_count += len(input)
        vectors: list[list[float]] = []
        for text in input:
            lower = text.lower()
            vectors.append(
                [
                    1.0 if "ghost_marker" in lower else 0.1,
                    1.0 if "new_feature" in lower else 0.1,
                    1.0 if "obsolete_auth" in lower else 0.1,
                    0.5,
                ]
            )
        return vectors  # type: ignore[return-value]


def _git(cwd: Path, *args: str) -> str:
    """Run a local git command in a test repository."""
    completed = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=True,
    )
    return completed.stdout.strip()


def _init_git_repo(repo_dir: Path) -> None:
    """Initialize a deterministic local git repo for incremental sync tests."""
    repo_dir.mkdir(parents=True, exist_ok=True)
    _git(repo_dir, "init")
    _git(repo_dir, "config", "user.email", "test@example.com")
    _git(repo_dir, "config", "user.name", "Test User")


def test_manifest_store_roundtrip_and_atomic_write(tmp_path: Path) -> None:
    """Verify atomic save/load, update, remove, and zero leftover `.tmp` files."""
    manifest_file = tmp_path / "index_meta.json"
    store = IndexManifestStore(manifest_path=manifest_file)

    assert store.get_repo("pallets/itsdangerous") is None

    entry1 = RepoManifestEntry.create(
        repo_id="pallets/itsdangerous",
        commit_sha="abc1234",
        embedding_model="gemini-embedding-001",
        embedding_dim=768,
        files_indexed=47,
        total_chunks=90,
    )
    store.upsert_repo(entry1)

    loaded = store.get_repo("pallets/itsdangerous")
    assert loaded is not None
    assert loaded.commit_sha == "abc1234"
    assert loaded.embedding_model == "gemini-embedding-001"
    assert loaded.total_chunks == 90
    assert not manifest_file.with_suffix(".json.tmp").exists()

    entry2 = RepoManifestEntry.create(
        repo_id="pallets/itsdangerous",
        commit_sha="def5678",
        embedding_model="gemini-embedding-001",
        embedding_dim=768,
        files_indexed=48,
        total_chunks=92,
    )
    store.upsert_repo(entry2)
    assert store.get_repo("pallets/itsdangerous").commit_sha == "def5678"

    store.remove_repo("pallets/itsdangerous")
    assert store.get_repo("pallets/itsdangerous") is None


def test_incremental_sync_add_shrink_delete_noop_and_crash_safety(tmp_path: Path) -> None:
    """Simulate Add, Modify (shrink -> zero ghost chunks), Delete, No-op, and crash safety."""
    cfg = Settings(
        groq_api_key="gsk_test",
        gemini_api_key="AIza_test",
        data_dir=tmp_path / "data",
    )
    cfg.ensure_directories()
    repo_dir = cfg.repos_dir / "owner__demo"
    _init_git_repo(repo_dir)

    # Initial commit: 1 big multi-chunk file (with ghost_marker in later lines), 1 file to delete, 1 unchanged file
    big_lines = [f"base_line_{i} = {i}" for i in range(1, 90)]
    big_lines.extend(["def ghost_marker():", "    return 'old'"])
    (repo_dir / "shrink_me.py").write_text("\n".join(big_lines) + "\n", encoding="utf-8")
    (repo_dir / "delete_me.py").write_text("def obsolete_auth():\n    return False\n", encoding="utf-8")
    (repo_dir / "keep_me.py").write_text("KEEP = True\n", encoding="utf-8")
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "initial commit")

    embedder = _CountingFakeEmbedder()
    vector_store = CodebaseVectorStore(persist_dir=cfg.chroma_dir, embedding_function=embedder)
    manifest_store = IndexManifestStore(manifest_path=cfg.manifest_path)

    # 1. First sync -> full index (4 chunks total: 2 from shrink_me + 1 delete_me + 1 keep_me)
    res_full = sync_repository(
        "https://github.com/owner/demo",
        settings=cfg,
        vector_store=vector_store,
        manifest_store=manifest_store,
        pull_remote=False,
    )
    assert res_full.mode == "full"
    assert res_full.files_indexed if hasattr(res_full, "files_indexed") else res_full.total_repo_files == 3
    initial_embedded = embedder.embedded_docs_count
    assert initial_embedded == 4

    # 2. Repeat sync with no commits -> noop (0 embeddings!)
    res_noop = sync_repository(
        "https://github.com/owner/demo",
        settings=cfg,
        vector_store=vector_store,
        manifest_store=manifest_store,
        pull_remote=False,
    )
    assert res_noop.mode == "noop"
    assert embedder.embedded_docs_count == initial_embedded

    # 3. Commit: Add 1 file, Shrink `shrink_me.py` (removing ghost_marker!), Delete `delete_me.py`
    (repo_dir / "added.py").write_text("def new_feature():\n    return 'hi'\n", encoding="utf-8")
    (repo_dir / "shrink_me.py").write_text("def clean_short():\n    return 'new'\n", encoding="utf-8")
    (repo_dir / "delete_me.py").unlink()
    _git(repo_dir, "add", "-A")
    _git(repo_dir, "commit", "-m", "add shrink delete")
    new_sha = _git(repo_dir, "rev-parse", "HEAD")

    embedder.embedded_docs_count = 0
    res_inc = sync_repository(
        "https://github.com/owner/demo",
        settings=cfg,
        vector_store=vector_store,
        manifest_store=manifest_store,
        pull_remote=False,
    )
    assert res_inc.mode == "incremental"
    assert res_inc.files_added == 1
    assert res_inc.files_modified == 1
    assert res_inc.files_deleted == 1
    # Only the 2 changed files (`added.py` + shrunk `shrink_me.py`) were re-embedded; `keep_me.py` untouched!
    assert embedder.embedded_docs_count == 2
    assert manifest_store.get_repo("owner/demo").commit_sha == new_sha

    # Verify ZERO ghost chunks remain from `shrink_me.py` or `delete_me.py`!
    all_records = vector_store.collection.get(where={"repo_id": "owner/demo"}, include=["documents", "metadatas"])
    docs_joined = "\n".join(all_records["documents"])
    files_present = {meta["file_path"] for meta in all_records["metadatas"]}
    assert "ghost_marker" not in docs_joined
    assert "obsolete_auth" not in docs_joined
    assert files_present == {"added.py", "keep_me.py", "shrink_me.py"}

    # 4. Crash-safety check: simulate 429 failure on next commit -> commit_sha must NOT advance!
    (repo_dir / "added.py").write_text("def new_feature_v2():\n    return 2\n", encoding="utf-8")
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "crash mid sync")
    embedder.fail_next = True
    with pytest.raises(RuntimeError, match="Simulated 429"):
        sync_repository(
            "https://github.com/owner/demo",
            settings=cfg,
            vector_store=vector_store,
            manifest_store=manifest_store,
            pull_remote=False,
        )
    assert manifest_store.get_repo("owner/demo").commit_sha == new_sha


def test_incremental_sync_falls_back_when_old_sha_missing(tmp_path: Path) -> None:
    """Fall back cleanly to full re-index if manifest commit_sha is missing in git history."""
    cfg = Settings(
        groq_api_key="gsk_test",
        gemini_api_key="AIza_test",
        data_dir=tmp_path / "data",
    )
    cfg.ensure_directories()
    repo_dir = cfg.repos_dir / "owner__shallow"
    _init_git_repo(repo_dir)
    (repo_dir / "main.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo_dir, "add", ".")
    _git(repo_dir, "commit", "-m", "only commit")

    embedder = _CountingFakeEmbedder()
    vector_store = CodebaseVectorStore(persist_dir=cfg.chroma_dir, embedding_function=embedder)
    manifest_store = IndexManifestStore(manifest_path=cfg.manifest_path)

    # Plant a non-existent old SHA (as happens after force-push or shallow history).
    manifest_store.upsert_repo(
        RepoManifestEntry.create(
            repo_id="owner/shallow",
            commit_sha="0000000000000000000000000000000000000000",
            embedding_model=embedder.model,
            embedding_dim=embedder.dim,
            files_indexed=1,
            total_chunks=1,
        )
    )

    res = sync_repository(
        "https://github.com/owner/shallow",
        settings=cfg,
        vector_store=vector_store,
        manifest_store=manifest_store,
        pull_remote=False,
    )
    assert res.mode == "full_fallback"
    assert res.chunks_added == 1
