"""Offline unit tests for Phase 5 evaluation metric and report helpers."""

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from evals.run_eval import (
    EvalCaseResult,
    compute_percentile,
    compute_retrieval_metrics,
    judge_answer,
    parse_judge_json,
    render_markdown_report,
    summarize_results,
)


def test_compute_retrieval_metrics_and_percentiles() -> None:
    """Verify Hit@5, Recall@5, out-of-scope None handling, and p50/p95 math."""
    assert compute_retrieval_metrics([], ["a.py"]) == (None, None)
    assert compute_retrieval_metrics(["src/a.py", "src/b.py"], [r"src\a.py", "c.py"]) == (1.0, 0.5)
    assert compute_retrieval_metrics(["src/a.py"], ["other.py"]) == (0.0, 0.0)

    latencies = [1.0, 2.0, 3.0, 4.0, 10.0]
    assert compute_percentile(latencies, 50) == 3.0
    assert compute_percentile(latencies, 95) == 10.0


def test_parse_judge_json_and_summary_aggregation() -> None:
    """Verify markdown-wrapped JSON parsing and summary aggregation."""
    score, passed, reason = parse_judge_json('```json\n{"score": 5, "passed": true, "reason": "Exact match"}\n```')
    assert (score, passed, reason) == (5, True, "Exact match")

    fake_judge = RunnableLambda(lambda _msgs: AIMessage(content='{"score": 4, "passed": true, "reason": "Good"}'))
    j_score, j_passed, _ = judge_answer(fake_judge, "Q?", ["Fact 1"], "Answer")
    assert (j_score, j_passed) == (4, True)

    sample = [
        EvalCaseResult(
            id="c1",
            repo_id="o/r",
            category="architecture",
            question="Q1",
            expect_no_proof=False,
            retrieval_hit_at_5=1.0,
            retrieval_recall_at_5=1.0,
            citation_verified=True,
            citations_count=2,
            unverified_claims=[],
            judge_score=5,
            judge_passed=True,
            judge_reason="Exact",
            steps=2,
            verify_attempts=0,
            latency_sec=5.0,
            answer_preview="Ans",
        ),
        EvalCaseResult(
            id="c2",
            repo_id="o/r",
            category="out_of_scope",
            question="Q2",
            expect_no_proof=True,
            retrieval_hit_at_5=None,
            retrieval_recall_at_5=None,
            citation_verified=True,
            citations_count=0,
            unverified_claims=[],
            judge_score=5,
            judge_passed=True,
            judge_reason="Refused",
            steps=1,
            verify_attempts=0,
            latency_sec=3.0,
            answer_preview="No proof",
        ),
    ]
    summary = summarize_results(sample)
    assert summary["retrieval_recall_at_5_pct"] == 100.0
    assert summary["citation_verification_rate_pct"] == 100.0
    assert summary["answer_pass_rate_pct"] == 100.0
    md = render_markdown_report(summary, sample)
    assert "Phase 5 Evaluation Report" in md
    assert "| c1 |" in md
