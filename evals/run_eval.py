"""Automated Phase 5 evaluation runner across 4 repositories and 16 ground-truth cases."""

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import statistics
import time
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable

from src.cli import ensure_repo_indexed
from src.config import PROJECT_ROOT, configure_langsmith, get_settings
from src.graph.nodes import extract_citations, extract_text_content
from src.graph.workflow import build_graph, run_onboarding_query
from src.ingestion.vectorstore import CodebaseVectorStore
from src.llm.factory import build_fallback_llm

DEFAULT_DATASET_PATH = PROJECT_ROOT / "evals" / "dataset.json"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "evals" / "results"

JUDGE_SYSTEM_PROMPT = """You are a strict technical evaluator grading a Codebase Onboarding Agent's answer.
Compare the agent's answer against the expected ground-truth facts.
Respond ONLY with valid JSON matching this schema:
{"score": <integer 1-5>, "passed": <true|false>, "reason": "<one short sentence>"}

Scoring rubric:
- 5: All expected facts covered accurately (or correctly states no proof found for out-of-scope questions).
- 4: Core facts correct with minor omissions.
- 3: Partially correct; misses an important fact.
- 2: Mostly vague or inaccurate.
- 1: Wrong, hallucinated, or failed to reject an out-of-scope question."""


@dataclass(frozen=True)
class EvalCaseResult:
    """Measured telemetry and scores for a single evaluation question."""

    id: str
    repo_id: str
    category: str
    question: str
    expect_no_proof: bool
    retrieval_hit_at_5: float | None
    retrieval_recall_at_5: float | None
    citation_verified: bool
    citations_count: int
    unverified_claims: list[str]
    judge_score: int
    judge_passed: bool
    judge_reason: str
    steps: int
    verify_attempts: int
    latency_sec: float
    answer_preview: str


def compute_percentile(values: list[float], pct: float) -> float:
    """Compute nearest-rank percentile (`pct` in `0..100`) safely for small sample lists."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil((pct / 100.0) * len(ordered)))
    return round(ordered[rank - 1], 3)


def compute_retrieval_metrics(
    expected_paths: list[str],
    retrieved_paths: list[str],
) -> tuple[float | None, float | None]:
    """Return `(hit_at_5, recall_at_5)` or `(None, None)` when `expected_paths` is empty."""
    if not expected_paths:
        return None, None
    expected_set = {p.replace("\\", "/").lstrip("./") for p in expected_paths}
    retrieved_set = {p.replace("\\", "/").lstrip("./") for p in retrieved_paths}
    matched = len(expected_set & retrieved_set)
    hit = 1.0 if matched > 0 else 0.0
    recall = matched / len(expected_set)
    return hit, round(recall, 3)


def parse_judge_json(raw_text: str) -> tuple[int, bool, str]:
    """Extract `(score, passed, reason)` cleanly even if wrapped in markdown code fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    candidate = fence_match.group(0) if fence_match else cleaned
    try:
        data = json.loads(candidate)
        score = max(1, min(5, int(data.get("score", 1))))
        passed = bool(data.get("passed", score >= 4))
        reason = str(data.get("reason", "")).strip()
        return score, passed, reason
    except Exception:
        return 1, False, f"Unparseable judge output: {cleaned[:120]}"


def judge_answer(
    judge_llm: Runnable,
    question: str,
    expected_facts: list[str],
    answer: str,
) -> tuple[int, bool, str]:
    """Score answer correctness against `expected_facts` using a single LLM-judge call."""
    prompt = (
        f"Question: {question}\n\n"
        f"Expected Key Facts:\n- " + "\n- ".join(expected_facts) + "\n\n"
        f"Agent Answer:\n{answer}"
    )
    msg = judge_llm.invoke([SystemMessage(content=JUDGE_SYSTEM_PROMPT), HumanMessage(content=prompt)])
    text = extract_text_content(getattr(msg, "content", msg))
    return parse_judge_json(text)


def summarize_results(results: list[EvalCaseResult]) -> dict[str, Any]:
    """Aggregate case results into resume-ready summary metrics."""
    hits = [r.retrieval_hit_at_5 for r in results if r.retrieval_hit_at_5 is not None]
    recalls = [r.retrieval_recall_at_5 for r in results if r.retrieval_recall_at_5 is not None]
    latencies = [r.latency_sec for r in results]
    steps = [r.steps for r in results]

    total = len(results)
    citation_pass_count = sum(1 for r in results if r.citation_verified)
    judge_pass_count = sum(1 for r in results if r.judge_passed)

    return {
        "total_cases": total,
        "answerable_cases": len(recalls),
        "out_of_scope_cases": total - len(recalls),
        "retrieval_hit_rate_at_5_pct": round((sum(hits) / len(hits)) * 100, 1) if hits else 0.0,
        "retrieval_recall_at_5_pct": round((sum(recalls) / len(recalls)) * 100, 1) if recalls else 0.0,
        "citation_verification_rate_pct": round((citation_pass_count / total) * 100, 1) if total else 0.0,
        "answer_pass_rate_pct": round((judge_pass_count / total) * 100, 1) if total else 0.0,
        "avg_judge_score_out_of_5": round(statistics.mean(r.judge_score for r in results), 2) if results else 0.0,
        "p50_latency_sec": compute_percentile(latencies, 50),
        "p95_latency_sec": compute_percentile(latencies, 95),
        "avg_tool_steps": round(statistics.mean(steps), 2) if steps else 0.0,
    }


def render_markdown_report(summary: dict[str, Any], results: list[EvalCaseResult]) -> str:
    """Render evaluation summary and per-case results as clean Markdown."""
    cfg = get_settings()
    lines = [
        "# Phase 5 Evaluation Report",
        "",
        f"- **Primary LLM:** `{cfg.groq_model}` (Fallback: `{cfg.gemini_fallback_model}`)",
        f"- **Embeddings:** `{cfg.embedding_model}` (768-dim, ChromaDB cosine)",
        f"- **Total Cases:** `{summary['total_cases']}` ({summary['answerable_cases']} answerable, {summary['out_of_scope_cases']} out-of-scope)",
        "",
        "## Aggregate Metrics",
        "| Metric | Measured Value |",
        "| :--- | :--- |",
        f"| Retrieval Hit@5 | {summary['retrieval_hit_rate_at_5_pct']}% |",
        f"| Retrieval Recall@5 | {summary['retrieval_recall_at_5_pct']}% |",
        f"| Citation Verification Rate | {summary['citation_verification_rate_pct']}% |",
        f"| Answer Correctness Pass Rate | {summary['answer_pass_rate_pct']}% (avg {summary['avg_judge_score_out_of_5']}/5) |",
        f"| Latency (p50 / p95) | {summary['p50_latency_sec']}s / {summary['p95_latency_sec']}s |",
        f"| Avg Tool Steps | {summary['avg_tool_steps']} |",
        "",
        "## Per-Case Breakdown",
        "| ID | Repo | Category | Recall@5 | Verified | Judge | Steps | Latency |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        recall_str = f"{r.retrieval_recall_at_5:.2f}" if r.retrieval_recall_at_5 is not None else "N/A"
        ver_str = "PASS" if r.citation_verified else "FAIL"
        judge_str = f"{r.judge_score}/5 ({'PASS' if r.judge_passed else 'FAIL'})"
        lines.append(
            f"| {r.id} | {r.repo_id} | {r.category} | {recall_str} | {ver_str} | {judge_str} | {r.steps} | {r.latency_sec}s |"
        )
    return "\n".join(lines) + "\n"


def run_evaluation(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    limit: int | None = None,
    inter_query_sleep_sec: float = 6.0,
) -> tuple[dict[str, Any], list[EvalCaseResult]]:
    """Index target repos if needed, run all eval cases, score with Gemini judge, and save reports."""
    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = payload["cases"]
    if limit is not None:
        cases = cases[:limit]

    cfg = get_settings()
    configure_langsmith(cfg)
    store = CodebaseVectorStore(persist_dir=cfg.chroma_dir)
    graph = build_graph(vector_store=store)
    judge_llm = build_fallback_llm(temperature=0.0, settings=cfg)

    repo_cache: dict[str, tuple[str, Path]] = {}
    results: list[EvalCaseResult] = []

    for idx, case in enumerate(cases):
        repo_url = case["repo_url"]
        if repo_url not in repo_cache:
            print(f"[eval] Ensuring index ready for {repo_url}...", flush=True)
            repo_id, repo_root, newly_indexed = ensure_repo_indexed(
                repo_url=repo_url,
                settings=cfg,
                vector_store=store,
            )
            print(f"[eval] Ready: {repo_id} (newly_indexed={newly_indexed})", flush=True)
            repo_cache[repo_url] = (repo_id, repo_root)
        else:
            repo_id, repo_root = repo_cache[repo_url]

        expected_paths: list[str] = case.get("expected_file_paths", [])
        hits = store.query(query_text=case["question"], repo_id=repo_id, top_k=5)
        hit_at_5, recall_at_5 = compute_retrieval_metrics(
            expected_paths, [h.file_path for h in hits]
        )

        # Fresh session_id per eval case prevents cross-question contamination.
        eval_tags = ["source:eval", f"case:{case['id']}"]
        eval_meta = {"eval_category": case["category"]}
        try:
            res = run_onboarding_query(
                graph=graph,
                question=case["question"],
                repo_id=repo_id,
                repo_root=repo_root,
                session_id=f"eval_{case['id']}",
                tags=eval_tags,
                metadata=eval_meta,
            )
        except Exception as exc:
            print(f"[eval] Transient error on {case['id']} ({exc}); cooling 25s & retrying...", flush=True)
            time.sleep(25.0)
            res = run_onboarding_query(
                graph=graph,
                question=case["question"],
                repo_id=repo_id,
                repo_root=repo_root,
                session_id=f"eval_{case['id']}_r1",
                tags=[*eval_tags, "retry:1"],
                metadata=eval_meta,
            )

        citation_verified = len(res.unverified_claims) == 0
        # For out-of-scope questions, ensure the agent didn't hallucinate citations either.
        if case.get("expect_no_proof") and extract_citations(res.answer):
            citation_verified = False

        score, passed, reason = judge_answer(
            judge_llm=judge_llm,
            question=case["question"],
            expected_facts=case.get("expected_facts", []),
            answer=res.answer,
        )

        case_result = EvalCaseResult(
            id=case["id"],
            repo_id=repo_id,
            category=case["category"],
            question=case["question"],
            expect_no_proof=bool(case.get("expect_no_proof", False)),
            retrieval_hit_at_5=hit_at_5,
            retrieval_recall_at_5=recall_at_5,
            citation_verified=citation_verified,
            citations_count=len(res.citations),
            unverified_claims=res.unverified_claims,
            judge_score=score,
            judge_passed=passed,
            judge_reason=reason,
            steps=res.steps,
            verify_attempts=res.verify_attempts,
            latency_sec=res.latency_sec,
            answer_preview=res.answer.replace("\n", " ")[:180],
        )
        results.append(case_result)
        print(
            f"[{idx + 1}/{len(cases)}] {case['id']} | Recall@5={recall_at_5} | "
            f"Verified={citation_verified} | Judge={score}/5 | {res.latency_sec}s",
            flush=True,
        )

        if idx < len(cases) - 1 and inter_query_sleep_sec > 0:
            time.sleep(inter_query_sleep_sec)

    summary = summarize_results(results)
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "latest_report.json").write_text(
        json.dumps({"summary": summary, "results": [asdict(r) for r in results]}, indent=2) + "\n",
        encoding="utf-8",
    )
    (results_dir / "latest_report.md").write_text(
        render_markdown_report(summary, results),
        encoding="utf-8",
    )
    return summary, results


def main() -> int:
    """CLI entrypoint for `python -m evals.run_eval`."""
    parser = argparse.ArgumentParser(description="Run Phase 5 evaluation suite.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    summary, _ = run_evaluation(
        dataset_path=args.dataset,
        results_dir=args.results_dir,
        limit=args.limit,
    )
    print("\n=== Phase 5 Summary ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
