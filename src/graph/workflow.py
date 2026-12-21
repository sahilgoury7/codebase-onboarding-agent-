"""LangGraph StateGraph wiring, 3 conditional routers, MemorySaver, and safe runner."""

from collections.abc import Callable
from dataclasses import dataclass
import logging
from pathlib import Path
import sqlite3
import time
from typing import Any, Literal

from langchain_core.runnables import Runnable
from langsmith import uuid7
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from src.config import get_settings
from src.graph.nodes import build_nodes, extract_citations
from src.graph.state import AgentState, build_turn_input
from src.ingestion.vectorstore import CodebaseVectorStore

logger = logging.getLogger(__name__)

DEFAULT_RECURSION_LIMIT = 20


def create_sqlite_checkpointer(db_path: Path | None = None) -> tuple[SqliteSaver, sqlite3.Connection]:
    """Open a thread-safe SQLite connection and return `(SqliteSaver, connection)`.

    `check_same_thread=False` is required because FastAPI executes sync `def` routes
    across worker threads. Callers should close the returned connection on shutdown.
    """
    target_path = db_path or get_settings().checkpoint_db_path
    target_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target_path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver, conn


@dataclass(frozen=True)
class AgentQueryResult:
    """Structured output returned after executing one onboarding question."""

    answer: str
    citations: list[str]
    unverified_claims: list[str]
    steps: int
    verify_attempts: int
    latency_sec: float
    run_id: str | None = None


def route_after_agent(state: AgentState) -> Literal["tools", "answer"]:
    """Route to `tools` when the agent emitted tool_calls; otherwise go to `answer`."""
    last_msg = state["messages"][-1]
    if getattr(last_msg, "tool_calls", None):
        return "tools"
    return "answer"


def make_route_after_tools(
    max_steps: int,
) -> Callable[[AgentState], Literal["agent", "answer"]]:
    """Check step budget *after* tools execute so messages never end on dangling tool_calls."""

    def route_after_tools(state: AgentState) -> Literal["agent", "answer"]:
        if state.get("steps", 0) >= max_steps:
            return "answer"
        return "agent"

    return route_after_tools


def make_route_after_verify(
    max_verify_retries: int,
) -> Callable[[AgentState], Literal["agent", "__end__"]]:
    """Allow at most `max_verify_retries` corrective loops before terminating safely."""

    def route_after_verify(state: AgentState) -> Literal["agent", "__end__"]:
        if not state.get("unverified_claims"):
            return END
        if state.get("verify_attempts", 0) <= max_verify_retries:
            return "agent"
        return END

    return route_after_verify


def build_graph(
    agent_llm: Runnable | None = None,
    answer_llm: Runnable | None = None,
    vector_store: CodebaseVectorStore | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    max_steps: int | None = None,
    max_verify_retries: int | None = None,
) -> CompiledStateGraph:
    """Compile the 4-node cyclic LangGraph (`agent <-> tools -> answer -> verify`)."""
    settings = get_settings()
    resolved_max_steps = max_steps if max_steps is not None else settings.max_agent_steps
    resolved_max_retries = (
        max_verify_retries
        if max_verify_retries is not None
        else settings.max_verify_retries
    )
    resolved_checkpointer = checkpointer if checkpointer is not None else MemorySaver()

    nodes = build_nodes(
        agent_llm=agent_llm,
        answer_llm=answer_llm,
        vector_store=vector_store,
        max_steps=resolved_max_steps,
    )

    workflow = StateGraph(AgentState)
    workflow.add_node("agent", nodes["agent"])
    workflow.add_node("tools", nodes["tools"])
    workflow.add_node("answer", nodes["answer"])
    workflow.add_node("verify", nodes["verify"])

    workflow.add_edge(START, "agent")
    workflow.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", "answer": "answer"},
    )
    workflow.add_conditional_edges(
        "tools",
        make_route_after_tools(resolved_max_steps),
        {"agent": "agent", "answer": "answer"},
    )
    workflow.add_edge("answer", "verify")
    workflow.add_conditional_edges(
        "verify",
        make_route_after_verify(resolved_max_retries),
        {"agent": "agent", END: END},
    )

    return workflow.compile(checkpointer=resolved_checkpointer)


def _format_citations(answer_text: str) -> list[str]:
    """Extract unique formatted `[file:Lstart-Lend]` citations in order of appearance."""
    seen: set[str] = set()
    formatted: list[str] = []
    for path, start_line, end_line in extract_citations(answer_text):
        label = f"[{path}:L{start_line}]" if start_line == end_line else f"[{path}:L{start_line}-L{end_line}]"
        if label not in seen:
            seen.add(label)
            formatted.append(label)
    return formatted


def run_onboarding_query(
    graph: CompiledStateGraph,
    question: str,
    repo_id: str,
    repo_root: str | Path,
    session_id: str = "default",
    recursion_limit: int = DEFAULT_RECURSION_LIMIT,
    tags: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> AgentQueryResult:
    """Invoke the compiled graph safely with thread isolation and recursion guard."""
    started = time.perf_counter()
    # Scope thread_id by repo_id so chat history never leaks across repositories.
    thread_id = f"{repo_id}:{session_id}"
    payload = build_turn_input(
        question=question,
        repo_id=repo_id,
        repo_root=str(repo_root),
    )
    run_tags = [f"repo:{repo_id}", f"session:{session_id}", *(tags or [])]
    run_metadata: dict[str, Any] = {
        "repo_id": repo_id,
        "session_id": session_id,
        "thread_id": thread_id,
        **(metadata or {}),
    }
    run_id = uuid7()
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": recursion_limit,
        "run_id": run_id,
        "run_name": "codebase_onboarding_agent",
        "tags": run_tags,
        "metadata": run_metadata,
    }

    try:
        final_state = graph.invoke(payload, config=config)
    except GraphRecursionError as exc:
        logger.warning("Graph recursion limit (%d) reached for %s", recursion_limit, thread_id)
        raise RuntimeError(
            "Agent reached safety recursion limit before completing. Please narrow your question."
        ) from exc

    answer_text = str(final_state.get("final_answer", ""))
    elapsed = round(time.perf_counter() - started, 2)
    return AgentQueryResult(
        answer=answer_text,
        citations=_format_citations(answer_text),
        unverified_claims=list(final_state.get("unverified_claims", [])),
        steps=int(final_state.get("steps", 0)),
        verify_attempts=int(final_state.get("verify_attempts", 0)),
        latency_sec=elapsed,
        run_id=str(run_id),
    )
