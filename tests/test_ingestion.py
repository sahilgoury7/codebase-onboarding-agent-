"""Phase 1 ingestion tests (starting with Step 1: git_loader)."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings, Space
import pytest

from src.ingestion.chunker import chunk_repository_files, chunk_text, detect_language
from src.ingestion.embeddings import GeminiEmbeddingFunction
from src.ingestion.git_loader import (
    RepoTooLargeError,
    build_file_tree,
    parse_github_url,
    scan_repository_files,
)
from src.ingestion.vectorstore import CodebaseVectorStore, EmbeddingModelMismatchError


def test_parse_github_url_valid_and_invalid() -> None:
    """Validate public HTTPS GitHub URLs and reject malformed or non-HTTPS ones."""
    repo_id, clone_url = parse_github_url("https://github.com/tiangolo/fastapi/")
    assert repo_id == "tiangolo/fastapi"
    assert clone_url == "https://github.com/tiangolo/fastapi.git"

    repo_id_git, _ = parse_github_url("https://github.com/owner/my-repo.git")
    assert repo_id_git == "owner/my-repo"

    with pytest.raises(ValueError):
        parse_github_url("http://github.com/owner/repo")

    with pytest.raises(ValueError):
        parse_github_url("https://gitlab.com/owner/repo")

    with pytest.raises(ValueError):
        parse_github_url("https://github.com/owner/repo/tree/main")


def test_scan_repository_files_filters_noise_and_secrets(tmp_path: Path) -> None:
    """Ensure vendor dirs, lock files, secrets, binaries, and oversized files are skipped."""
    # Valid source files
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('hello')\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Demo\n", encoding="utf-8")
    (tmp_path / ".env.example").write_text("GROQ_API_KEY=\n", encoding="utf-8")

    # Noise & secret files that must be skipped
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "pkg.js").write_text("module.exports={};\n", encoding="utf-8")
    (tmp_path / "package-lock.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / ".env").write_text("SECRET=123\n", encoding="utf-8")
    (tmp_path / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    (tmp_path / "raw_data.dat").write_bytes(b"abc\x00def")
    (tmp_path / "huge.py").write_text("x" * (201 * 1024), encoding="utf-8")

    files, reasons = scan_repository_files(tmp_path, max_files=500, max_file_size_kb=200)
    relative_posix = [p.as_posix() for p in files]

    assert relative_posix == [".env.example", "README.md", "src/main.py"]
    assert reasons["ignored_dir"] == 2
    assert reasons["lock_or_secret"] == 2
    assert reasons["binary_or_media"] == 2
    assert reasons["too_large"] == 1


def test_scan_repository_files_enforces_max_files(tmp_path: Path) -> None:
    """Fail fast with RepoTooLargeError when indexable files exceed max_files."""
    for idx in range(6):
        (tmp_path / f"file_{idx}.py").write_text(f"x = {idx}\n", encoding="utf-8")

    with pytest.raises(RepoTooLargeError):
        scan_repository_files(tmp_path, max_files=5, max_file_size_kb=200)


def test_build_file_tree_caps_entries() -> None:
    """Verify file tree preview respects max_entries cap."""
    sample_paths = [Path(f"src/mod_{i}.py") for i in range(5)]
    tree = build_file_tree(sample_paths, max_entries=3)
    assert "src/mod_0.py" in tree
    assert "... (2 more files)" in tree


def test_detect_language_and_empty_file_skip() -> None:
    """Detect common languages and skip empty/whitespace-only files."""
    assert detect_language(Path("src/app.py")) == "python"
    assert detect_language(Path("Dockerfile")) == "dockerfile"
    assert detect_language(Path("unknown.xyz")) == "text"
    assert chunk_text("owner/repo", Path("empty.py"), "   \n\n  ") == []


def test_chunk_text_preserves_lines_headers_and_boundaries() -> None:
    """Verify 1-indexed line metadata, context header, overlap, and def boundary splitting."""
    lines = [f"x_{i} = {i}" for i in range(1, 61)]
    # Place a top-level function definition inside the split window [55..80].
    lines.extend(["def target_handler():", "    return 'ok'"])
    lines.extend([f"y_{i} = {i}" for i in range(1, 30)])
    content = "\n".join(lines) + "\n"

    chunks = chunk_text(
        repo_id="owner/repo",
        file_path=Path("src/handler.py"),
        content=content,
        min_lines=55,
        max_lines=80,
        overlap_lines=10,
    )

    assert len(chunks) == 2
    first, second = chunks[0], chunks[1]

    # First chunk should split right before `def target_handler():` (line 61 -> end_line=60).
    assert first.metadata == {
        "repo_id": "owner/repo",
        "file_path": "src/handler.py",
        "start_line": 1,
        "end_line": 60,
        "language": "python",
    }
    assert first.text.startswith("# File: src/handler.py | Lines: 1-60 | Language: python\n")

    # Second chunk starts with 10-line overlap (60 - 10 + 1 = line 51) and includes `def target_handler`.
    assert second.metadata["start_line"] == 51
    assert second.metadata["end_line"] == len(lines)
    assert "def target_handler():" in second.text


def test_chunk_repository_files_reads_from_disk(tmp_path: Path) -> None:
    """Read filtered files from disk and produce deterministic CodeChunk objects."""
    (tmp_path / "app").mkdir()
    rel = Path("app/main.py")
    (tmp_path / rel).write_text("def main():\n    return 42\n", encoding="utf-8")

    chunks = chunk_repository_files("owner/demo", tmp_path, [rel])
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "owner/demo:app/main.py:L1-L2"
    assert chunks[0].metadata["language"] == "python"


class _FakeModelsAPI:
    """Fake Gemini models API recording batch sizes and simulating transient 429s."""

    def __init__(self, fail_first_n: int = 0, error_message: str = "429 RESOURCE_EXHAUSTED") -> None:
        self.fail_first_n = fail_first_n
        self.error_message = error_message
        self.calls: list[tuple[list[str], str]] = []

    def embed_content(self, model: str, contents: list[str], config: object) -> SimpleNamespace:
        self.calls.append((list(contents), getattr(config, "task_type", "")))
        if len(self.calls) <= self.fail_first_n:
            raise RuntimeError(self.error_message)
        vectors = [SimpleNamespace(values=[float(i), 1.0, 0.5]) for i, _ in enumerate(contents)]
        return SimpleNamespace(embeddings=vectors)


def test_gemini_embedding_batches_and_task_types(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify bounded batching and RETRIEVAL_DOCUMENT vs RETRIEVAL_QUERY task types."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza_test_key")

    fake_models = _FakeModelsAPI()
    fake_client = SimpleNamespace(models=fake_models)
    embedder = GeminiEmbeddingFunction(
        model="gemini-embedding-001",
        batch_size=2,
        client=fake_client,
    )

    doc_vectors = embedder(["chunk1", "chunk2", "chunk3"])
    query_vectors = embedder.embed_query(["how does auth work?"])

    assert len(doc_vectors) == 3
    assert len(query_vectors) == 1
    assert [len(batch) for batch, _ in fake_models.calls] == [2, 1, 1]
    assert [task for _, task in fake_models.calls] == [
        "RETRIEVAL_DOCUMENT",
        "RETRIEVAL_DOCUMENT",
        "RETRIEVAL_QUERY",
    ]
    assert "gemini_api_key" not in embedder.get_config()


def test_gemini_embedding_splits_batches_by_token_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """Split large chunks early so a single batch never blows the 30k TPM ceiling."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza_test_key")

    fake_models = _FakeModelsAPI()
    embedder = GeminiEmbeddingFunction(
        batch_size=20,
        max_tokens_per_batch=100,
        client=SimpleNamespace(models=fake_models),
    )
    # Each string is ~80 estimated tokens (240 chars // 3), so 3 strings must split into 3 batches.
    docs = ["x" * 240, "y" * 240, "z" * 240]
    vecs = embedder(docs)
    assert len(vecs) == 3
    assert [len(batch) for batch, _ in fake_models.calls] == [1, 1, 1]


def test_gemini_embedding_retries_on_429_and_fails_fast_on_auth_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry transient 429 errors with backoff, but raise immediately on 401/auth errors."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza_test_key")

    sleeps: list[float] = []
    flaky_models = _FakeModelsAPI(fail_first_n=2, error_message="429 RESOURCE_EXHAUSTED")
    embedder = GeminiEmbeddingFunction(
        batch_size=5,
        max_retries=4,
        base_delay_sec=1.0,
        client=SimpleNamespace(models=flaky_models),
        sleep_fn=sleeps.append,
    )

    vectors = embedder(["chunk1"])
    assert len(vectors) == 1
    assert len(sleeps) == 2
    assert sleeps[0] >= 1.0 and sleeps[1] >= 2.0

    # Server-suggested retry delay (e.g. Gemini free-tier 30k TPM reset) must be honored.
    hint_sleeps: list[float] = []
    hint_models = _FakeModelsAPI(
        fail_first_n=1,
        error_message="429 RESOURCE_EXHAUSTED. Please retry in 12.5s.",
    )
    hint_embedder = GeminiEmbeddingFunction(
        client=SimpleNamespace(models=hint_models),
        sleep_fn=hint_sleeps.append,
    )
    assert len(hint_embedder(["chunk1"])) == 1
    assert len(hint_sleeps) == 1
    assert 13.0 <= hint_sleeps[0] <= 14.0

    # Non-retryable error (e.g. invalid API key) must not sleep/retry.
    auth_sleeps: list[float] = []
    bad_models = _FakeModelsAPI(fail_first_n=3, error_message="401 Unauthorized API key")
    bad_embedder = GeminiEmbeddingFunction(
        client=SimpleNamespace(models=bad_models),
        sleep_fn=auth_sleeps.append,
    )
    with pytest.raises(RuntimeError, match="401"):
        bad_embedder(["chunk1"])
    assert auth_sleeps == []


class _FakeBagOfKeywordsEmbedder(EmbeddingFunction[Documents]):
    """Lightweight offline deterministic embedder for testing ChromaDB persistence & search."""

    def __init__(self, model: str = "fake-model", dim: int = 4) -> None:
        self.model = model
        self.dim = dim

    @staticmethod
    def name() -> str:
        return "fake-keyword-embedder"

    def default_space(self) -> Space:
        return "cosine"

    def get_config(self) -> dict[str, Any]:
        return {"model": self.model, "output_dimensionality": self.dim}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "_FakeBagOfKeywordsEmbedder":
        return _FakeBagOfKeywordsEmbedder(
            model=str(config.get("model", "fake-model")),
            dim=int(config.get("output_dimensionality", 4)),
        )

    def __call__(self, input: Documents) -> Embeddings:
        vectors: list[list[float]] = []
        for text in input:
            lower = text.lower()
            vectors.append(
                [
                    1.0 if "auth" in lower or "token" in lower else 0.01,
                    1.0 if "database" in lower or "sql" in lower else 0.01,
                    1.0 if "config" in lower or "env" in lower else 0.01,
                    0.1,
                ]
            )
        return vectors  # type: ignore[return-value]


def test_vectorstore_persist_query_delete_and_model_mismatch(tmp_path: Path) -> None:
    """Verify cosine persistence, repo-scoped query, file deletion, and model mismatch guard."""
    chroma_dir = tmp_path / "chroma"
    store = CodebaseVectorStore(
        persist_dir=chroma_dir,
        embedding_function=_FakeBagOfKeywordsEmbedder(model="model-v1", dim=4),
    )

    chunks = chunk_text(
        repo_id="owner/app",
        file_path=Path("src/auth.py"),
        content="def verify_auth_token(token: str) -> bool:\n    return bool(token)\n",
    ) + chunk_text(
        repo_id="owner/app",
        file_path=Path("src/db.py"),
        content="def connect_database(url: str) -> None:\n    pass\n",
    )
    assert store.add_chunks(chunks) == 2

    hits = store.query("how does auth token work?", repo_id="owner/app", top_k=1)
    assert len(hits) == 1
    assert hits[0].file_path == "src/auth.py"
    assert hits[0].start_line == 1
    assert hits[0].end_line == 2

    # Deleting one file's chunks must leave the other file intact.
    store.delete_file_chunks("owner/app", "src/auth.py")
    remaining = store.query("database", repo_id="owner/app", top_k=5)
    assert [hit.file_path for hit in remaining] == ["src/db.py"]

    # Re-opening with a different embedding model must fail fast.
    with pytest.raises(EmbeddingModelMismatchError):
        CodebaseVectorStore(
            persist_dir=chroma_dir,
            embedding_function=_FakeBagOfKeywordsEmbedder(model="model-v2", dim=4),
        )
