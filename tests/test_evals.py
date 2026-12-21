"""Offline unit tests for Phase 5 evaluation metric and report helpers."""

from types import SimpleNamespace
from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from evals.langsmith_eval import (
    citation_verified_evaluator,
    make_judge_evaluator,
    step_efficiency_evaluator,
    sync_dataset_to_langsmith,
)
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


def test_langsmith_evaluators_citation_steps_and_judge() -> None:
    """Verify deterministic citation/step evaluators and multi-metric LLM judge wrapper."""
    ok_res = citation_verified_evaluator(
        outputs={"answer": "Valid [a.py:L1-L2].", "unverified_claims": []},
        reference_outputs={"expect_no_proof": False},
    )
    assert ok_res["key"] == "citation_verified" and ok_res["score"] == 1.0

    unverified_res = citation_verified_evaluator(
        outputs={"answer": "Bad [nope.py:L1].", "unverified_claims": ["missing file"]},
        reference_outputs={"expect_no_proof": False},
    )
    assert unverified_res["score"] == 0.0

    hallucinated_oos = citation_verified_evaluator(
        outputs={"answer": "Actually see [src/a.py:L1].", "unverified_claims": []},
        reference_outputs={"expect_no_proof": True},
    )
    assert hallucinated_oos["score"] == 0.0

    step_res = step_efficiency_evaluator({"steps": 3, "verify_attempts": 1})
    assert step_res == {"key": "tool_steps", "score": 3.0, "comment": "steps=3, verify_attempts=1"}

    fake_judge = RunnableLambda(
        lambda _msgs: AIMessage(content='{"score": 4, "passed": true, "reason": "Mostly complete"}')
    )
    judge_fn = make_judge_evaluator(fake_judge)
    eval_out = judge_fn(
        inputs={"question": "How does X work?"},
        outputs={"answer": "X calls Y."},
        reference_outputs={"expected_facts": ["X calls Y"]},
    )
    assert eval_out["results"] == [
        {"key": "answer_correctness", "score": 0.8, "comment": "4/5: Mostly complete"},
        {"key": "answer_passed", "score": 1.0, "comment": "Mostly complete"},
    ]


def test_sync_dataset_to_langsmith_is_idempotent() -> None:
    """Verify sync_dataset_to_langsmith uploads only missing case_ids on repeat runs."""

    class _FakeClient:
        def __init__(self) -> None:
            self.created_batches: list[list[dict[str, Any]]] = []
            self.examples: list[Any] = [SimpleNamespace(inputs={"case_id": "its_01"})]

        def has_dataset(self, *, dataset_name: str) -> bool:
            return True

        def read_dataset(self, *, dataset_name: str) -> Any:
            return SimpleNamespace(id="ds-123", name=dataset_name)

        def create_dataset(self, **_kwargs: Any) -> Any:
            raise AssertionError("Should reuse existing dataset")

        def list_examples(self, *, dataset_id: str) -> list[Any]:
            assert dataset_id == "ds-123"
            return list(self.examples)

        def create_examples(self, *, dataset_id: str, examples: list[dict[str, Any]]) -> None:
            assert dataset_id == "ds-123"
            self.created_batches.append(examples)
            for item in examples:
                self.examples.append(SimpleNamespace(inputs=item["inputs"]))

    fake_client = _FakeClient()
    dataset, added_first, total_first = sync_dataset_to_langsmith(
        client=fake_client,  # type: ignore[arg-type]
        dataset_name="test-ds",
    )
    assert dataset.id == "ds-123"
    assert added_first == 15
    assert total_first == 16

    # Second run must detect all 16 case_ids and upload 0 duplicates.
    _, added_second, total_second = sync_dataset_to_langsmith(
        client=fake_client,  # type: ignore[arg-type]
        dataset_name="test-ds",
    )
    assert added_second == 0
    assert total_second == 16
