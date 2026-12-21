"""Phase 4 tests: FastAPI schemas, SqliteSaver persistence, and REST endpoints."""

from pathlib import Path
import subprocess
from typing import Any

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings, Space
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError
import pytest

from src.api.main import create_app
from src.api.schemas import IndexRequest, QueryRequest
from src.config import Settings
from src.graph.workflow import build_graph, create_sqlite_checkpointer, run_onboarding_query
from src.ingestion.manifest import IndexManifestStore
from src.ingestion.vectorstore import CodebaseVectorStore
from src.ui.client import parse_citation_label


class _ApiFakeEmbedder(EmbeddingFunction[Documents]):
    """Minimal offline embedder for FastAPI endpoint tests."""

    def __init__(self) -> None:
        pass

    @staticmethod
    def name() -> str:
        return "api-fake-embedder"

    def default_space(self) -> Space:
        return "cosine"

    def get_config(self) -> dict[str, Any]:
        return {"model": "api-fake-model", "output_dimensionality": 4}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "_ApiFakeEmbedder":
        return _ApiFakeEmbedder()

    def __call__(self, input: Documents) -> Embeddings:
        return [[0.5, 0.2, 0.1, 0.4] for _ in input]  # type: ignore[return-value]


def _init_sample_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@e.com"], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo_dir), check=True)
    (repo_dir / "auth.py").write_text("def check_token():\n    return True\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(repo_dir), check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo_dir), check=True, capture_output=True)


def test_api_schemas_reject_blank_inputs() -> None:
    """Ensure Pydantic request schemas fail fast on blank URLs or questions."""
    with pytest.raises(ValidationError):
        IndexRequest(repo_url="   ")

    with pytest.raises(ValidationError):
        QueryRequest(repo_url="https://github.com/o/r", question="   ")


def test_sqlite_checkpointer_survives_graph_rebuild(tmp_path: Path) -> None:
    """Verify SqliteSaver persists conversation turns across separate graph instances."""
    (tmp_path / "app.py").write_text("TOKEN_TTL = 300\n", encoding="utf-8")
    db_path = tmp_path / "checkpoints.db"

    seen_turn2_history: list[str] = []

    def fake_agent(messages: list) -> AIMessage:
        seen_turn2_history.append(f"len={len(messages)}")
        return AIMessage(content="Ready.")

    def fake_answer(_messages: list) -> AIMessage:
        return AIMessage(content="Codebase mein iska proof nahi mila.")

    saver1, conn1 = create_sqlite_checkpointer(db_path)
    try:
        graph1 = build_graph(
            agent_llm=RunnableLambda(fake_agent),
            answer_llm=RunnableLambda(fake_answer),
            checkpointer=saver1,
        )
        run_onboarding_query(graph1, "First question?", "o/r", tmp_path, session_id="persist1")
    finally:
        conn1.close()

    # Simulate server restart with a fresh SQLite connection & compiled graph.
    saver2, conn2 = create_sqlite_checkpointer(db_path)
    try:
        graph2 = build_graph(
            agent_llm=RunnableLambda(fake_agent),
            answer_llm=RunnableLambda(fake_answer),
            checkpointer=saver2,
        )
        run_onboarding_query(graph2, "Follow-up question?", "o/r", tmp_path, session_id="persist1")
    finally:
        conn2.close()

    # Turn 2 receives SystemMessage + Turn 1 Q&A + Turn 2 HumanMessage (`len=4` vs `len=2`).
    assert seen_turn2_history == ["len=2", "len=4"]


def test_fastapi_endpoints_index_query_list_and_errors(tmp_path: Path) -> None:
    """Verify /health, /repos, /repos/index, /repos/tree, /query, and 400/404/503 handling."""
    cfg = Settings(
        groq_api_key="gsk_super_secret_do_not_leak",
        gemini_api_key="AIza_super_secret_do_not_leak",
        data_dir=tmp_path / "data",
    )
    cfg.ensure_directories()
    _init_sample_repo(cfg.repos_dir / "owner__demo")

    store = CodebaseVectorStore(persist_dir=cfg.chroma_dir, embedding_function=_ApiFakeEmbedder())
    manifests = IndexManifestStore(manifest_path=cfg.manifest_path)

    call_count = {"n": 0}

    def fake_agent(_messages: list) -> AIMessage:
        call_count["n"] += 1
        if call_count["n"] == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_code",
                        "args": {"file_path": "auth.py", "start_line": 1, "end_line": 2},
                        "id": "c1",
                    }
                ],
            )
        return AIMessage(content="Done.")

    def fake_answer(_messages: list) -> AIMessage:
        return AIMessage(content="Token check lives in `check_token` [auth.py:L1-L2].")

    saver, conn = create_sqlite_checkpointer(cfg.checkpoint_db_path)
    try:
        graph = build_graph(
            agent_llm=RunnableLambda(fake_agent),
            answer_llm=RunnableLambda(fake_answer),
            vector_store=store,
            checkpointer=saver,
        )
        recorded_feedback: list[dict[str, Any]] = []

        class _FakeFeedbackClient:
            def create_feedback(self, **kwargs: Any) -> None:
                recorded_feedback.append(kwargs)

        app = create_app(
            settings_override=cfg,
            vector_store_override=store,
            manifest_store_override=manifests,
            graph_override=graph,
            feedback_client_override=_FakeFeedbackClient(),
        )

        with TestClient(app) as client:
            # 1. Health check
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json()["status"] == "ok"

            # 2. Query before indexing -> HTTP 404
            not_ready = client.post(
                "/query",
                json={"repo_url": "https://github.com/owner/demo", "question": "How?"},
            )
            assert not_ready.status_code == 404

            # 3. Invalid URL -> HTTP 400
            bad_url = client.post("/repos/index", json={"repo_url": "http://github.com/o/r"})
            assert bad_url.status_code == 400

            # 4. Index existing cloned repo -> HTTP 200 & manifest updated
            idx = client.post(
                "/repos/index",
                json={"repo_url": "https://github.com/owner/demo", "force_reindex": True},
            )
            assert idx.status_code == 200
            idx_data = idx.json()
            assert idx_data["repo_id"] == "owner/demo"
            assert idx_data["mode"] == "full"
            assert "auth.py" in idx_data["file_tree"]

            # 5. GET /repos & GET /repos/tree
            repos = client.get("/repos")
            assert repos.status_code == 200
            assert len(repos.json()["repos"]) == 1
            tree = client.get("/repos/tree", params={"repo_url": "https://github.com/owner/demo"})
            assert tree.status_code == 200
            assert "auth.py" in tree.json()["file_tree"]

            # 6. Query indexed repo -> HTTP 200 with verified citations
            ans = client.post(
                "/query",
                json={
                    "repo_url": "https://github.com/owner/demo",
                    "question": "Where is token check?",
                    "session_id": "t1",
                },
            )
            assert ans.status_code == 200
            ans_data = ans.json()
            assert ans_data["verified"] is True
            assert ans_data["citations"] == ["[auth.py:L1-L2]"]
            assert ans_data["run_id"]

            # 6b. Submit user feedback -> HTTP 200 & forwarded to feedback client
            fb_res = client.post(
                "/feedback",
                json={
                    "run_id": ans_data["run_id"],
                    "score": 1.0,
                    "comment": "Clear citation!",
                },
            )
            assert fb_res.status_code == 200
            assert fb_res.json()["status"] == "recorded"
            assert recorded_feedback == [
                {
                    "run_id": ans_data["run_id"],
                    "key": "user_feedback",
                    "score": 1.0,
                    "comment": "Clear citation!",
                }
            ]

            # 7. Snippet endpoint & traversal block
            snip = client.get(
                "/repos/snippet",
                params={
                    "repo_url": "https://github.com/owner/demo",
                    "file_path": "auth.py",
                    "start_line": 1,
                    "end_line": 2,
                },
            )
            assert snip.status_code == 200
            assert "1: def check_token():" in snip.json()["snippet"]

            bad_snip = client.get(
                "/repos/snippet",
                params={
                    "repo_url": "https://github.com/owner/demo",
                    "file_path": "../../.env",
                },
            )
            assert bad_snip.status_code == 403
    finally:
        conn.close()


def test_parse_citation_label_handles_range_and_single_line() -> None:
    """Verify UI citation parser handles both range and single-line citations."""
    assert parse_citation_label("[src/auth.py:L10-L25]") == ("src/auth.py", 10, 25)
    assert parse_citation_label("[src\\auth.py:L7]") == ("src/auth.py", 7, 7)
    assert parse_citation_label("not a citation") is None


def test_fastapi_query_returns_503_without_leaking_secrets(tmp_path: Path) -> None:
    """Simulate an internal LLM outage and verify HTTP 503 hides stack traces & keys."""
    cfg = Settings(
        groq_api_key="gsk_super_secret_do_not_leak",
        gemini_api_key="AIza_super_secret_do_not_leak",
        data_dir=tmp_path / "data",
    )
    cfg.ensure_directories()
    _init_sample_repo(cfg.repos_dir / "owner__demo")
    store = CodebaseVectorStore(persist_dir=cfg.chroma_dir, embedding_function=_ApiFakeEmbedder())
    manifests = IndexManifestStore(manifest_path=cfg.manifest_path)

    def crashing_agent(_messages: list) -> AIMessage:
        raise ValueError("Traceback secret gsk_super_secret_do_not_leak")

    graph = build_graph(
        agent_llm=RunnableLambda(crashing_agent),
        answer_llm=RunnableLambda(crashing_agent),
        vector_store=store,
    )
    app = create_app(
        settings_override=cfg,
        vector_store_override=store,
        manifest_store_override=manifests,
        graph_override=graph,
    )

    with TestClient(app) as client:
        client.post(
            "/repos/index",
            json={"repo_url": "https://github.com/owner/demo", "force_reindex": True},
        )
        res = client.post(
            "/query",
            json={"repo_url": "https://github.com/owner/demo", "question": "Crash test"},
        )
        assert res.status_code == 503
        body_text = res.text
        assert "gsk_super_secret" not in body_text
        assert "Traceback" not in body_text
