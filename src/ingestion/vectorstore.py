"""ChromaDB PersistentClient wrapper and end-to-end repository indexing pipeline."""

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction
from langsmith import traceable

from src.config import (
    Settings,
    attach_trace_metadata,
    get_settings,
    make_trace_input_sanitizer,
)
from src.ingestion.chunker import CodeChunk, chunk_repository_files
from src.ingestion.embeddings import GeminiEmbeddingFunction
from src.ingestion.git_loader import load_and_scan_repo

DEFAULT_COLLECTION_NAME = "codebase_chunks"


def _format_retriever_outputs(chunks: list["RetrievedChunk"]) -> dict[str, Any]:
    """Format retrieved Chroma chunks in LangSmith's native retriever document schema."""
    return {
        "documents": [
            {
                "page_content": chunk.text,
                "metadata": {
                    "file_path": chunk.file_path,
                    "start_line": chunk.start_line,
                    "end_line": chunk.end_line,
                    "language": chunk.language,
                    "distance": round(chunk.distance, 4),
                },
            }
            for chunk in chunks
        ]
    }


class EmbeddingModelMismatchError(RuntimeError):
    """Raised when the configured embedding model/dim conflicts with persisted vectors."""


@dataclass(frozen=True)
class RetrievedChunk:
    """Single semantic search hit returned from ChromaDB."""

    chunk_id: str
    text: str
    file_path: str
    start_line: int
    end_line: int
    language: str
    distance: float


@dataclass(frozen=True)
class IndexSummary:
    """Measured ingestion metrics returned after indexing a repository."""

    repo_id: str
    repo_root: Path
    commit_sha: str
    files_indexed: int
    files_skipped: int
    total_chunks: int
    indexing_time_sec: float
    files_per_sec: float
    file_tree: str


class CodebaseVectorStore:
    """Local disk ChromaDB store with cosine distance and embedding-model guardrails."""

    def __init__(
        self,
        persist_dir: Path | None = None,
        embedding_function: EmbeddingFunction[Documents] | None = None,
        collection_name: str = DEFAULT_COLLECTION_NAME,
    ) -> None:
        settings = get_settings()
        target_dir = persist_dir or settings.chroma_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        self._embed_fn: EmbeddingFunction[Documents] = (
            embedding_function if embedding_function is not None else GeminiEmbeddingFunction()
        )
        config = self._embed_fn.get_config()
        self.expected_model = str(config.get("model", settings.embedding_model))
        self.expected_dim = config.get("output_dimensionality")

        self._client = chromadb.PersistentClient(path=str(target_dir))
        self.collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=self._embed_fn,
            metadata={
                # Cosine distance compares vector direction rather than raw magnitude.
                "hnsw:space": "cosine",
                "embedding_model": self.expected_model,
                "embedding_dim": self.expected_dim if self.expected_dim is not None else -1,
            },
        )
        self._validate_embedding_compatibility()

    def _validate_embedding_compatibility(self) -> None:
        """Fail fast if existing persisted vectors were built with another model/dim."""
        if self.collection.count() == 0:
            return

        stored_meta = self.collection.metadata or {}
        stored_model = stored_meta.get("embedding_model")
        stored_dim = stored_meta.get("embedding_dim")
        expected_dim_val = self.expected_dim if self.expected_dim is not None else -1

        if stored_model and stored_model != self.expected_model:
            raise EmbeddingModelMismatchError(
                f"Chroma collection was indexed with embedding model '{stored_model}', "
                f"but current config uses '{self.expected_model}'. Re-index required."
            )
        if stored_dim is not None and stored_dim != expected_dim_val:
            raise EmbeddingModelMismatchError(
                f"Chroma collection expects embedding dim {stored_dim}, "
                f"but current config uses {expected_dim_val}. Re-index required."
            )

    def delete_repo_chunks(self, repo_id: str) -> None:
        """Remove all stored chunks belonging to `repo_id`."""
        self.collection.delete(where={"repo_id": repo_id})

    def delete_file_chunks(self, repo_id: str, file_path: str) -> None:
        """Remove all stored chunks for one file (prevents ghost chunks on edits)."""
        self.collection.delete(
            where={"$and": [{"repo_id": repo_id}, {"file_path": file_path}]}
        )

    def add_chunks(self, chunks: list[CodeChunk], batch_size: int = 100) -> int:
        """Persist CodeChunk items into ChromaDB in bounded batches."""
        if not chunks:
            return 0

        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            self.collection.add(
                ids=[chunk.chunk_id for chunk in batch],
                documents=[chunk.text for chunk in batch],
                metadatas=[dict(chunk.metadata) for chunk in batch],
            )
        return len(chunks)

    @traceable(
        name="chroma_retriever",
        run_type="retriever",
        process_outputs=_format_retriever_outputs,
    )
    def query(
        self,
        query_text: str,
        repo_id: str,
        top_k: int = 5,
        file_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Run semantic similarity search scoped to `repo_id` (and optional `file_filter`)."""
        attach_trace_metadata({"repo_id": repo_id, "top_k": top_k, "file_filter": file_filter})
        if file_filter:
            where_clause: dict[str, Any] = {
                "$and": [{"repo_id": repo_id}, {"file_path": file_filter}]
            }
        else:
            where_clause = {"repo_id": repo_id}

        raw = self.collection.query(
            query_texts=[query_text],
            n_results=top_k,
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )

        ids_list = (raw.get("ids") or [[]])[0]
        docs_list = (raw.get("documents") or [[]])[0]
        metas_list = (raw.get("metadatas") or [[]])[0]
        dists_list = (raw.get("distances") or [[]])[0]

        results: list[RetrievedChunk] = []
        for cid, doc, meta, dist in zip(ids_list, docs_list, metas_list, dists_list):
            results.append(
                RetrievedChunk(
                    chunk_id=cid,
                    text=doc,
                    file_path=str(meta.get("file_path", "")),
                    start_line=int(meta.get("start_line", 0)),
                    end_line=int(meta.get("end_line", 0)),
                    language=str(meta.get("language", "text")),
                    distance=float(dist),
                )
            )
        return results


@traceable(
    name="index_repository",
    run_type="chain",
    tags=["ingestion"],
    process_inputs=make_trace_input_sanitizer("settings", "vector_store"),
)
def index_repository(
    repo_url: str,
    settings: Settings | None = None,
    vector_store: CodebaseVectorStore | None = None,
) -> IndexSummary:
    """Run the full Phase 1 pipeline: clone/filter -> line-aware chunk -> embed -> Chroma."""
    cfg = settings or get_settings()
    store = vector_store or CodebaseVectorStore(persist_dir=cfg.chroma_dir)

    started_at = time.perf_counter()
    load_result = load_and_scan_repo(repo_url=repo_url, settings=cfg)
    chunks = chunk_repository_files(
        repo_id=load_result.repo_id,
        repo_root=load_result.repo_root,
        files=load_result.files,
    )

    # Clear previous chunks for this repo before adding to avoid stale duplicates.
    store.delete_repo_chunks(load_result.repo_id)
    total_chunks = store.add_chunks(chunks)
    elapsed = round(time.perf_counter() - started_at, 2)
    files_per_sec = round(len(load_result.files) / max(elapsed, 0.01), 2)
    attach_trace_metadata(
        {
            "repo_id": load_result.repo_id,
            "commit_sha": load_result.commit_sha,
            "files_indexed": len(load_result.files),
            "total_chunks": total_chunks,
        },
        tags=[f"repo:{load_result.repo_id}"],
    )

    return IndexSummary(
        repo_id=load_result.repo_id,
        repo_root=load_result.repo_root,
        commit_sha=load_result.commit_sha,
        files_indexed=len(load_result.files),
        files_skipped=load_result.skipped_count,
        total_chunks=total_chunks,
        indexing_time_sec=elapsed,
        files_per_sec=files_per_sec,
        file_tree=load_result.file_tree,
    )
