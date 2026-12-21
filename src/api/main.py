"""FastAPI REST backend for repository indexing and grounded onboarding Q&A."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging
from pathlib import Path
import sqlite3
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from langgraph.graph.state import CompiledStateGraph
from langsmith import utils as langsmith_utils
from langsmith.run_trees import get_cached_client

from src.api.schemas import (
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    IndexRequest,
    IndexResponse,
    QueryRequest,
    QueryResponse,
    RepoInfo,
    ReposListResponse,
)
from src.config import Settings, configure_langsmith, get_settings
from src.graph.tools import run_read_code
from src.graph.workflow import build_graph, create_sqlite_checkpointer, run_onboarding_query
from src.ingestion.git_loader import (
    RepoTooLargeError,
    build_file_tree,
    get_head_commit_sha,
    parse_github_url,
    scan_repository_files,
)
from src.ingestion.incremental import sync_repository
from src.ingestion.manifest import IndexManifestStore, RepoManifestEntry
from src.ingestion.vectorstore import (
    CodebaseVectorStore,
    EmbeddingModelMismatchError,
    index_repository,
)

logger = logging.getLogger(__name__)


def _safe_file_tree(repo_root: Path, cfg: Settings) -> str:
    """Return a bounded repository file tree string without failing the request."""
    try:
        files, _ = scan_repository_files(
            repo_root=repo_root,
            max_files=cfg.max_files_per_repo,
            max_file_size_kb=cfg.max_file_size_kb,
        )
        return build_file_tree(files)
    except Exception:
        return ""


def _repo_is_ready(repo_id: str, repo_root: Path, store: CodebaseVectorStore) -> bool:
    """Return True if the repository exists on disk and has vectors in ChromaDB."""
    if not (repo_root / ".git").is_dir():
        return False
    existing = store.collection.get(where={"repo_id": repo_id}, limit=1, include=[])
    return bool(existing.get("ids"))


def create_app(
    settings_override: Settings | None = None,
    vector_store_override: CodebaseVectorStore | None = None,
    manifest_store_override: IndexManifestStore | None = None,
    graph_override: CompiledStateGraph | None = None,
    feedback_client_override: Any | None = None,
) -> FastAPI:
    """Build a FastAPI app with optional dependency overrides for clean testing."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        cfg = settings_override or get_settings()
        tracing_active = False
        if settings_override is None:
            tracing_active = configure_langsmith(cfg)
        cfg.ensure_directories()

        store = vector_store_override or CodebaseVectorStore(persist_dir=cfg.chroma_dir)
        manifests = manifest_store_override or IndexManifestStore(
            manifest_path=cfg.manifest_path
        )

        conn: sqlite3.Connection | None = None
        if graph_override is not None:
            compiled_graph = graph_override
        else:
            saver, conn = create_sqlite_checkpointer(cfg.checkpoint_db_path)
            compiled_graph = build_graph(vector_store=store, checkpointer=saver)

        fastapi_app.state.settings = cfg
        fastapi_app.state.vector_store = store
        fastapi_app.state.manifest_store = manifests
        fastapi_app.state.graph = compiled_graph
        fastapi_app.state.feedback_client = feedback_client_override
        fastapi_app.state.langsmith_enabled = tracing_active or bool(
            langsmith_utils.tracing_is_enabled()
        )

        try:
            yield
        finally:
            if conn is not None:
                conn.close()

    fastapi_app = FastAPI(
        title="Codebase Onboarding Agent API",
        version="0.1.0",
        description="Index GitHub repositories and answer questions with verified code citations.",
        lifespan=lifespan,
    )

    @fastapi_app.get("/health", response_model=HealthResponse)
    def health_check(request: Request) -> HealthResponse:
        """Report service readiness and active model configuration."""
        cfg: Settings = request.app.state.settings
        return HealthResponse(
            status="ok",
            groq_model=cfg.groq_model,
            gemini_fallback_model=cfg.gemini_fallback_model,
            embedding_model=cfg.embedding_model,
        )

    @fastapi_app.get("/repos", response_model=ReposListResponse)
    def list_indexed_repos(request: Request) -> ReposListResponse:
        """Return all indexed repositories recorded in `index_meta.json`."""
        manifests: IndexManifestStore = request.app.state.manifest_store
        entries = manifests.load_all()
        repos = [
            RepoInfo(
                repo_id=entry.repo_id,
                commit_sha=entry.commit_sha,
                embedding_model=entry.embedding_model,
                files_indexed=entry.files_indexed,
                total_chunks=entry.total_chunks,
                updated_at=entry.updated_at,
            )
            for entry in sorted(
                entries.values(), key=lambda item: item.updated_at, reverse=True
            )
        ]
        return ReposListResponse(repos=repos)

    @fastapi_app.get("/repos/tree")
    def get_repo_tree(
        request: Request,
        repo_url: str = Query(..., description="Public HTTPS GitHub repository URL."),
    ) -> dict[str, Any]:
        """Return the filtered file tree for an already-cloned repository."""
        cfg: Settings = request.app.state.settings
        try:
            repo_id, _ = parse_github_url(repo_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        repo_root = cfg.repos_dir / repo_id.replace("/", "__")
        if not (repo_root / ".git").is_dir():
            raise HTTPException(
                status_code=404,
                detail=f"Repository '{repo_id}' is not indexed yet. Call POST /repos/index first.",
            )
        return {"repo_id": repo_id, "file_tree": _safe_file_tree(repo_root, cfg)}

    @fastapi_app.get("/repos/snippet")
    def get_code_snippet(
        request: Request,
        repo_url: str = Query(..., description="Public HTTPS GitHub repository URL."),
        file_path: str = Query(..., description="Relative file path inside repository."),
        start_line: int = Query(1, ge=1),
        end_line: int = Query(50, ge=1),
    ) -> dict[str, Any]:
        """Return line-numbered snippet from disk using the same sandboxed reader as the agent."""
        cfg: Settings = request.app.state.settings
        try:
            repo_id, _ = parse_github_url(repo_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        repo_root = cfg.repos_dir / repo_id.replace("/", "__")
        if not (repo_root / ".git").is_dir():
            raise HTTPException(
                status_code=404,
                detail=f"Repository '{repo_id}' is not indexed yet.",
            )

        snippet_text, _ = run_read_code(
            file_path=file_path,
            repo_root=repo_root,
            seen_evidence={},
            start_line=start_line,
            end_line=end_line,
        )
        if snippet_text.startswith("Security Error:"):
            raise HTTPException(status_code=403, detail=snippet_text)
        if snippet_text.startswith("Error:"):
            raise HTTPException(status_code=404, detail=snippet_text)
        return {"repo_id": repo_id, "file_path": file_path, "snippet": snippet_text}

    @fastapi_app.post("/repos/index", response_model=IndexResponse)
    def index_repo(request: Request, payload: IndexRequest) -> IndexResponse:
        """Clone/sync a public GitHub repository into ChromaDB (sync threadpool route)."""
        cfg: Settings = request.app.state.settings
        store: CodebaseVectorStore = request.app.state.vector_store
        manifests: IndexManifestStore = request.app.state.manifest_store

        try:
            repo_id, _ = parse_github_url(payload.repo_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        repo_root = cfg.repos_dir / repo_id.replace("/", "__")

        try:
            if payload.force_reindex:
                started = time.perf_counter()
                summary = index_repository(
                    repo_url=payload.repo_url,
                    settings=cfg,
                    vector_store=store,
                )
                manifests.upsert_repo(
                    RepoManifestEntry.create(
                        repo_id=summary.repo_id,
                        commit_sha=summary.commit_sha,
                        embedding_model=store.expected_model,
                        embedding_dim=int(store.expected_dim or -1),
                        files_indexed=summary.files_indexed,
                        total_chunks=summary.total_chunks,
                    )
                )
                return IndexResponse(
                    repo_id=summary.repo_id,
                    mode="full",
                    commit_sha=summary.commit_sha,
                    files_indexed=summary.files_indexed,
                    files_added=summary.files_indexed,
                    files_modified=0,
                    files_deleted=0,
                    total_chunks=summary.total_chunks,
                    sync_time_sec=round(time.perf_counter() - started, 3),
                    file_tree=summary.file_tree,
                )

            existing = manifests.get_repo(repo_id)
            if existing is None and _repo_is_ready(repo_id, repo_root, store):
                # Adopt repositories indexed before Phase 3 manifest tracking without re-embedding.
                files, _ = scan_repository_files(
                    repo_root=repo_root,
                    max_files=cfg.max_files_per_repo,
                    max_file_size_kb=cfg.max_file_size_kb,
                )
                chunk_ids = store.collection.get(where={"repo_id": repo_id}, include=[]).get("ids", [])
                existing = RepoManifestEntry.create(
                    repo_id=repo_id,
                    commit_sha=get_head_commit_sha(repo_root),
                    embedding_model=store.expected_model,
                    embedding_dim=int(store.expected_dim or -1),
                    files_indexed=len(files),
                    total_chunks=len(chunk_ids),
                )
                manifests.upsert_repo(existing)

            if not payload.sync and existing is not None and _repo_is_ready(repo_id, repo_root, store):
                return IndexResponse(
                    repo_id=repo_id,
                    mode="noop",
                    commit_sha=existing.commit_sha,
                    files_indexed=existing.files_indexed,
                    files_added=0,
                    files_modified=0,
                    files_deleted=0,
                    total_chunks=existing.total_chunks,
                    sync_time_sec=0.0,
                    file_tree=_safe_file_tree(repo_root, cfg),
                )

            sync_res = sync_repository(
                repo_url=payload.repo_url,
                settings=cfg,
                vector_store=store,
                manifest_store=manifests,
            )
            latest_entry = manifests.get_repo(repo_id)
            total_chunks = (
                latest_entry.total_chunks if latest_entry is not None else sync_res.chunks_added
            )
            return IndexResponse(
                repo_id=sync_res.repo_id,
                mode=sync_res.mode,
                commit_sha=sync_res.new_commit_sha,
                files_indexed=sync_res.total_repo_files,
                files_added=sync_res.files_added,
                files_modified=sync_res.files_modified,
                files_deleted=sync_res.files_deleted,
                total_chunks=total_chunks,
                sync_time_sec=sync_res.sync_time_sec,
                file_tree=_safe_file_tree(repo_root, cfg),
            )
        except (RepoTooLargeError, ValueError, EmbeddingModelMismatchError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            logger.warning("Repository indexing failed for %s: %s", repo_id, exc)
            raise HTTPException(
                status_code=503,
                detail="Repository indexing failed due to upstream git or embedding service error.",
            ) from exc
        except Exception as exc:
            logger.exception("Unexpected indexing error for %s", repo_id)
            raise HTTPException(
                status_code=503,
                detail="Service temporarily unavailable during repository indexing.",
            ) from exc

    @fastapi_app.post("/query", response_model=QueryResponse)
    def query_repo(request: Request, payload: QueryRequest) -> QueryResponse:
        """Answer a developer question against an indexed repository with verified citations."""
        cfg: Settings = request.app.state.settings
        store: CodebaseVectorStore = request.app.state.vector_store
        compiled_graph: CompiledStateGraph = request.app.state.graph

        try:
            repo_id, _ = parse_github_url(payload.repo_url)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        repo_root = cfg.repos_dir / repo_id.replace("/", "__")
        if not _repo_is_ready(repo_id, repo_root, store):
            raise HTTPException(
                status_code=404,
                detail=f"Repository '{repo_id}' is not indexed yet. Call POST /repos/index first.",
            )

        try:
            result = run_onboarding_query(
                graph=compiled_graph,
                question=payload.question,
                repo_id=repo_id,
                repo_root=repo_root,
                session_id=payload.session_id,
                tags=["source:api"],
            )
        except RuntimeError as exc:
            logger.warning("Agent execution failed for %s: %s", repo_id, exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Unexpected query error for %s", repo_id)
            raise HTTPException(
                status_code=503,
                detail="Agent service temporarily unavailable. Please retry shortly.",
            ) from exc

        return QueryResponse(
            repo_id=repo_id,
            answer=result.answer,
            citations=result.citations,
            unverified_claims=result.unverified_claims,
            verified=len(result.unverified_claims) == 0,
            steps=result.steps,
            verify_attempts=result.verify_attempts,
            latency_sec=result.latency_sec,
            run_id=result.run_id,
        )

    @fastapi_app.post("/feedback", response_model=FeedbackResponse)
    def submit_feedback(request: Request, payload: FeedbackRequest) -> FeedbackResponse:
        """Attach a user thumbs-up/down rating to an existing LangSmith run."""
        ls_client = request.app.state.feedback_client
        if ls_client is None:
            if not request.app.state.langsmith_enabled:
                raise HTTPException(
                    status_code=503,
                    detail="LangSmith tracing is not configured on this server.",
                )
            ls_client = get_cached_client()

        try:
            ls_client.create_feedback(
                run_id=payload.run_id,
                key=payload.key,
                score=payload.score,
                comment=payload.comment,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.warning("Failed to submit LangSmith feedback for run %s: %s", payload.run_id, exc)
            raise HTTPException(
                status_code=503,
                detail="Failed to submit feedback to LangSmith.",
            ) from exc

        return FeedbackResponse(
            status="recorded",
            run_id=payload.run_id,
            key=payload.key,
            score=payload.score,
        )

    return fastapi_app


app = create_app()
