"""Sync `evals/dataset.json` to LangSmith Datasets and run tracked side-by-side experiments."""

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path
import time
from typing import Any

from langchain_core.runnables import Runnable
from langsmith import Client
from langsmith.evaluation import evaluate
from langsmith.run_trees import get_cached_client
from langsmith.schemas import Dataset, Example

from evals.run_eval import DEFAULT_DATASET_PATH, judge_answer
from src.cli import ensure_repo_indexed
from src.config import configure_langsmith, get_settings
from src.graph.nodes import extract_citations
from src.graph.workflow import build_graph, run_onboarding_query
from src.ingestion.vectorstore import CodebaseVectorStore
from src.llm.factory import build_llm

DEFAULT_LANGSMITH_DATASET_NAME = "codebase-onboarding-eval-v1"
DEFAULT_SUBSET_CASE_IDS: tuple[str, ...] = (
    "mk_01",
    "mk_04",
    "asy_01",
    "asy_02",
    "coa_01",
    "coa_02",
)


def _load_local_cases(dataset_path: Path) -> list[dict[str, Any]]:
    """Read local ground-truth evaluation cases from JSON."""
    import json

    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    return list(payload.get("cases", []))


def sync_dataset_to_langsmith(
    client: Client,
    dataset_name: str = DEFAULT_LANGSMITH_DATASET_NAME,
    dataset_path: Path = DEFAULT_DATASET_PATH,
) -> tuple[Dataset, int, int]:
    """Idempotently upload `evals/dataset.json` cases to a LangSmith Dataset.

    Returns `(dataset, newly_added_count, total_examples_count)`.
    """
    cases = _load_local_cases(dataset_path)
    if client.has_dataset(dataset_name=dataset_name):
        dataset = client.read_dataset(dataset_name=dataset_name)
    else:
        dataset = client.create_dataset(
            dataset_name=dataset_name,
            description=(
                "Codebase Onboarding Agent 16-case evaluation suite across 4 repositories "
                "(architecture, symbol_impact, module_detail, and out_of_scope grounding)."
            ),
        )

    existing_examples = list(client.list_examples(dataset_id=dataset.id))
    existing_case_ids = {
        str((ex.inputs or {}).get("case_id", ""))
        for ex in existing_examples
        if (ex.inputs or {}).get("case_id")
    }

    missing_examples: list[dict[str, Any]] = []
    for case in cases:
        case_id = str(case["id"])
        if case_id in existing_case_ids:
            continue
        missing_examples.append(
            {
                "inputs": {
                    "case_id": case_id,
                    "repo_url": case["repo_url"],
                    "category": case["category"],
                    "question": case["question"],
                },
                "outputs": {
                    "expected_file_paths": case.get("expected_file_paths", []),
                    "expected_facts": case.get("expected_facts", []),
                    "expect_no_proof": bool(case.get("expect_no_proof", False)),
                },
                "metadata": {
                    "case_id": case_id,
                    "category": case["category"],
                },
            }
        )

    if missing_examples:
        client.create_examples(dataset_id=dataset.id, examples=missing_examples)

    total_count = len(existing_examples) + len(missing_examples)
    return dataset, len(missing_examples), total_count


def select_dataset_examples(
    client: Client,
    dataset_id: Any,
    case_ids: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[Example]:
    """Select dataset examples in deterministic order by `case_id` or `limit`."""
    all_examples = list(client.list_examples(dataset_id=dataset_id))
    if case_ids:
        by_id = {str((ex.inputs or {}).get("case_id", "")): ex for ex in all_examples}
        selected = [by_id[cid] for cid in case_ids if cid in by_id]
        missing = [cid for cid in case_ids if cid not in by_id]
        if missing:
            raise ValueError(f"Requested case_ids not found in dataset: {missing}")
        return selected

    ordered = sorted(all_examples, key=lambda ex: str((ex.inputs or {}).get("case_id", "")))
    return ordered[:limit] if limit is not None else ordered


def citation_verified_evaluator(
    outputs: dict[str, Any],
    reference_outputs: dict[str, Any],
) -> dict[str, Any]:
    """Deterministic `$0` evaluator validating zero unverified claims and out-of-scope honesty."""
    unverified = list(outputs.get("unverified_claims") or [])
    if unverified:
        return {
            "key": "citation_verified",
            "score": 0.0,
            "comment": f"Unverified claims: {'; '.join(unverified)}",
        }

    expect_no_proof = bool(reference_outputs.get("expect_no_proof", False))
    answer_text = str(outputs.get("answer", ""))
    if expect_no_proof and extract_citations(answer_text):
        return {
            "key": "citation_verified",
            "score": 0.0,
            "comment": "Out-of-scope answer included unexpected citations.",
        }

    return {
        "key": "citation_verified",
        "score": 1.0,
        "comment": "All citations verified (or honest out-of-scope refusal).",
    }


def step_efficiency_evaluator(outputs: dict[str, Any]) -> dict[str, Any]:
    """Track tool step count per case for latency/budget comparisons across experiments."""
    steps = int(outputs.get("steps", 0))
    verify_attempts = int(outputs.get("verify_attempts", 0))
    return {
        "key": "tool_steps",
        "score": float(steps),
        "comment": f"steps={steps}, verify_attempts={verify_attempts}",
    }


def make_judge_evaluator(
    judge_llm: Runnable,
    retry_sleep_sec: float = 25.0,
) -> Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], dict[str, Any]]:
    """Create an LLM-as-a-Judge evaluator returning normalized correctness and pass scores."""

    def answer_judge_evaluator(
        inputs: dict[str, Any],
        outputs: dict[str, Any],
        reference_outputs: dict[str, Any],
    ) -> dict[str, Any]:
        question = str(inputs.get("question", ""))
        expected_facts = list(reference_outputs.get("expected_facts", []))
        answer = str(outputs.get("answer", ""))
        try:
            score, passed, reason = judge_answer(
                judge_llm=judge_llm,
                question=question,
                expected_facts=expected_facts,
                answer=answer,
            )
        except Exception:
            time.sleep(retry_sleep_sec)
            score, passed, reason = judge_answer(
                judge_llm=judge_llm,
                question=question,
                expected_facts=expected_facts,
                answer=answer,
            )
        return {
            "results": [
                {
                    "key": "answer_correctness",
                    "score": round(score / 5.0, 3),
                    "comment": f"{score}/5: {reason}",
                },
                {
                    "key": "answer_passed",
                    "score": 1.0 if passed else 0.0,
                    "comment": reason,
                },
            ]
        }

    return answer_judge_evaluator


def make_onboarding_target(
    *,
    max_steps: int,
    experiment_tag: str,
    inter_query_sleep_sec: float = 5.0,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build a LangSmith evaluation target function wrapping the LangGraph onboarding agent."""
    cfg = get_settings()
    store = CodebaseVectorStore(persist_dir=cfg.chroma_dir)
    graph = build_graph(vector_store=store, max_steps=max_steps)
    repo_cache: dict[str, tuple[str, Path]] = {}
    state = {"calls": 0}

    def run_target(inputs: dict[str, Any]) -> dict[str, Any]:
        if state["calls"] > 0 and inter_query_sleep_sec > 0:
            time.sleep(inter_query_sleep_sec)
        state["calls"] += 1

        repo_url = str(inputs["repo_url"])
        case_id = str(inputs.get("case_id", f"case_{state['calls']}"))
        category = str(inputs.get("category", "unknown"))

        if repo_url not in repo_cache:
            repo_id, repo_root, _ = ensure_repo_indexed(
                repo_url=repo_url,
                settings=cfg,
                vector_store=store,
            )
            repo_cache[repo_url] = (repo_id, repo_root)
        else:
            repo_id, repo_root = repo_cache[repo_url]

        tags = ["source:langsmith-eval", f"case:{case_id}", f"max_steps:{max_steps}"]
        meta = {"eval_category": category, "max_steps": max_steps}
        try:
            res = run_onboarding_query(
                graph=graph,
                question=str(inputs["question"]),
                repo_id=repo_id,
                repo_root=repo_root,
                session_id=f"ls_{experiment_tag}_{case_id}",
                tags=tags,
                metadata=meta,
            )
        except Exception:
            time.sleep(25.0)
            res = run_onboarding_query(
                graph=graph,
                question=str(inputs["question"]),
                repo_id=repo_id,
                repo_root=repo_root,
                session_id=f"ls_{experiment_tag}_{case_id}_r1",
                tags=[*tags, "retry:1"],
                metadata=meta,
            )

        return {
            "answer": res.answer,
            "citations": res.citations,
            "unverified_claims": res.unverified_claims,
            "steps": res.steps,
            "verify_attempts": res.verify_attempts,
            "latency_sec": res.latency_sec,
            "repo_id": repo_id,
        }

    return run_target


def run_langsmith_evaluation(
    *,
    dataset_name: str = DEFAULT_LANGSMITH_DATASET_NAME,
    dataset_path: Path = DEFAULT_DATASET_PATH,
    sync_only: bool = False,
    case_ids: Sequence[str] | None = None,
    limit: int | None = None,
    max_steps: int = 5,
    experiment_prefix: str | None = None,
    inter_query_sleep_sec: float = 5.0,
) -> dict[str, Any]:
    """Sync dataset to LangSmith and optionally run an evaluation experiment."""
    cfg = get_settings()
    if not configure_langsmith(cfg):
        raise RuntimeError(
            "LangSmith tracing/API key must be configured in `.env` before running LangSmith evals."
        )

    client = get_cached_client()
    dataset, newly_added, total_count = sync_dataset_to_langsmith(
        client=client,
        dataset_name=dataset_name,
        dataset_path=dataset_path,
    )
    print(
        f"[langsmith-eval] Dataset '{dataset.name}' (id={dataset.id}) synced: "
        f"added={newly_added}, total={total_count}",
        flush=True,
    )

    if sync_only:
        return {
            "dataset_name": dataset.name,
            "dataset_id": str(dataset.id),
            "added": newly_added,
            "total": total_count,
        }

    examples = select_dataset_examples(
        client=client,
        dataset_id=dataset.id,
        case_ids=case_ids,
        limit=limit,
    )
    resolved_prefix = experiment_prefix or f"max-steps-{max_steps}"
    judge_llm = build_llm(tools=None, temperature=0.0, settings=cfg)
    target = make_onboarding_target(
        max_steps=max_steps,
        experiment_tag=resolved_prefix,
        inter_query_sleep_sec=inter_query_sleep_sec,
    )

    print(
        f"[langsmith-eval] Running experiment '{resolved_prefix}' on {len(examples)} examples "
        f"(max_steps={max_steps})...",
        flush=True,
    )
    results = evaluate(
        target,
        data=examples,
        evaluators=[
            citation_verified_evaluator,
            make_judge_evaluator(judge_llm),
            step_efficiency_evaluator,
        ],
        experiment_prefix=resolved_prefix,
        description=f"Codebase Onboarding Agent eval with max_steps={max_steps}",
        metadata={
            "max_steps": max_steps,
            "groq_model": cfg.groq_model,
            "fallback_model": cfg.gemini_fallback_model,
            "case_count": len(examples),
        },
        max_concurrency=1,
        client=client,
    )

    rows = list(results)
    summary = _summarize_experiment_rows(rows)
    print(
        f"[langsmith-eval] Experiment '{results.experiment_name}' complete: {summary}",
        flush=True,
    )
    return {
        "dataset_name": dataset.name,
        "experiment_name": results.experiment_name,
        "summary": summary,
    }


def _summarize_experiment_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute concise local aggregate metrics from LangSmith `ExperimentResults` rows."""
    citation_scores: list[float] = []
    correctness_scores: list[float] = []
    pass_scores: list[float] = []
    step_counts: list[float] = []

    for row in rows:
        eval_results = (row.get("evaluation_results") or {}).get("results") or []
        for item in eval_results:
            key = getattr(item, "key", None) or (item.get("key") if isinstance(item, dict) else None)
            score = getattr(item, "score", None) if not isinstance(item, dict) else item.get("score")
            if score is None:
                continue
            if key == "citation_verified":
                citation_scores.append(float(score))
            elif key == "answer_correctness":
                correctness_scores.append(float(score))
            elif key == "answer_passed":
                pass_scores.append(float(score))
            elif key == "tool_steps":
                step_counts.append(float(score))

    def _avg(values: list[float]) -> float:
        return round(sum(values) / len(values), 3) if values else 0.0

    return {
        "cases": len(rows),
        "judge_scored_cases": len(pass_scores),
        "citation_verified_rate": _avg(citation_scores),
        "answer_correctness_avg": _avg(correctness_scores),
        "answer_pass_rate": _avg(pass_scores),
        "avg_tool_steps": _avg(step_counts),
    }


def main() -> int:
    """CLI entrypoint for `python -m evals.langsmith_eval`."""
    parser = argparse.ArgumentParser(description="Run LangSmith dataset sync and experiments.")
    parser.add_argument("--dataset-path", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--dataset-name", type=str, default=DEFAULT_LANGSMITH_DATASET_NAME)
    parser.add_argument("--sync-only", action="store_true")
    parser.add_argument(
        "--case-ids",
        type=str,
        default=None,
        help="Comma-separated case IDs (e.g. mk_01,mk_04,asy_01).",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--experiment-prefix", type=str, default=None)
    parser.add_argument("--sleep-sec", type=float, default=5.0)
    args = parser.parse_args()

    parsed_ids = (
        [cid.strip() for cid in args.case_ids.split(",") if cid.strip()]
        if args.case_ids
        else None
    )
    run_langsmith_evaluation(
        dataset_name=args.dataset_name,
        dataset_path=args.dataset_path,
        sync_only=args.sync_only,
        case_ids=parsed_ids,
        limit=args.limit,
        max_steps=args.max_steps,
        experiment_prefix=args.experiment_prefix,
        inter_query_sleep_sec=args.sleep_sec,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
