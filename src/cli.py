"""Interactive and one-shot CLI runner for the Codebase Onboarding Agent."""

import argparse
from pathlib import Path
import sys
from typing import Sequence

from src.config import Settings, configure_langsmith, get_settings
from src.graph.workflow import AgentQueryResult, build_graph, run_onboarding_query
from src.ingestion.git_loader import parse_github_url
from src.ingestion.incremental import sync_repository
from src.ingestion.vectorstore import CodebaseVectorStore, index_repository


def ensure_repo_indexed(
    repo_url: str,
    force_reindex: bool = False,
    sync: bool = False,
    settings: Settings | None = None,
    vector_store: CodebaseVectorStore | None = None,
) -> tuple[str, Path, bool]:
    """Return `(repo_id, repo_root, newly_indexed)` while reusing existing Chroma indexes."""
    cfg = settings or get_settings()
    cfg.ensure_directories()
    store = vector_store or CodebaseVectorStore(persist_dir=cfg.chroma_dir)

    repo_id, _ = parse_github_url(repo_url)
    repo_root = cfg.repos_dir / repo_id.replace("/", "__")

    if sync and not force_reindex:
        sync_res = sync_repository(repo_url=repo_url, settings=cfg, vector_store=store)
        return sync_res.repo_id, repo_root, sync_res.mode != "noop"

    if not force_reindex and (repo_root / ".git").is_dir():
        existing = store.collection.get(where={"repo_id": repo_id}, limit=1, include=[])
        if existing.get("ids"):
            return repo_id, repo_root, False

    summary = index_repository(repo_url=repo_url, settings=cfg, vector_store=store)
    return summary.repo_id, summary.repo_root, True


def format_query_result(result: AgentQueryResult) -> str:
    """Format grounded answer, verified citations, warnings, and metrics for CLI output."""
    lines = ["\n=== Answer ===", result.answer.strip()]

    if result.citations:
        lines.append("\n=== Citations ===")
        lines.extend(f"- {cite}" for cite in result.citations)

    if result.unverified_claims:
        lines.append("\n=== Unverified Claims Warning ===")
        lines.extend(f"- {claim}" for claim in result.unverified_claims)

    lines.append(
        f"\n[metrics] steps={result.steps} | verify_attempts={result.verify_attempts} "
        f"| latency={result.latency_sec}s"
    )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    """Configure CLI flags for single-shot or interactive multi-turn Q&A."""
    parser = argparse.ArgumentParser(
        description="Codebase Onboarding Agent (LangGraph + Groq/Gemini + ChromaDB)"
    )
    parser.add_argument(
        "--repo",
        required=True,
        help="Public HTTPS GitHub URL (e.g. https://github.com/pallets/itsdangerous)",
    )
    parser.add_argument(
        "--question",
        "-q",
        default=None,
        help="Optional single question (omit for interactive multi-turn chat).",
    )
    parser.add_argument(
        "--session",
        default="cli",
        help="Session ID for multi-turn conversation memory (default: cli).",
    )
    parser.add_argument(
        "--reindex",
        action="store_true",
        help="Force re-cloning/re-indexing even if the repository is already in ChromaDB.",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Run incremental git diff sync before starting chat.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the onboarding CLI in one-shot or interactive multi-turn mode."""
    args = build_arg_parser().parse_args(argv)
    configure_langsmith()

    try:
        repo_id, repo_root, newly_indexed = ensure_repo_indexed(
            repo_url=args.repo,
            force_reindex=args.reindex,
            sync=args.sync,
        )
    except Exception as exc:
        print(f"Error preparing repository: {exc}", file=sys.stderr)
        return 1

    status_label = "newly indexed" if newly_indexed else "loaded from existing index"
    print(f"Ready: {repo_id} ({status_label} at {repo_root})")

    graph = build_graph()

    if args.question:
        result = run_onboarding_query(
            graph=graph,
            question=args.question,
            repo_id=repo_id,
            repo_root=repo_root,
            session_id=args.session,
            tags=["source:cli"],
        )
        print(format_query_result(result))
        return 0

    print("Interactive mode started. Type 'exit' or 'quit' to stop.\n")
    while True:
        try:
            question = input("Ask > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Bye!")
            break

        try:
            result = run_onboarding_query(
                graph=graph,
                question=question,
                repo_id=repo_id,
                repo_root=repo_root,
                session_id=args.session,
                tags=["source:cli"],
            )
            print(format_query_result(result))
            print()
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
