"""Ground-truth 24-case GradProofBench test asserting 100% Recall, 0.0% FPR, and 100% EXACT Root-Cause Set Accuracy."""

from __future__ import annotations

from gradproof.bench.zoo import run_benchmark_suite


def test_gradproof_bench_24_cases_exact_root_cause_sets_and_zero_false_positives() -> None:
    summary = run_benchmark_suite(seed=42)
    assert summary.total_cases == 24
    assert summary.bug_cases == 16
    assert summary.clean_cases == 8
    assert summary.recall == 1.0, [c.model_dump() for c in summary.cases if not c.exact_match]
    assert summary.false_positive_rate == 0.0, [
        c.model_dump() for c in summary.cases if not c.exact_match
    ]
    assert summary.exact_root_cause_accuracy == 1.0, [
        c.model_dump() for c in summary.cases if not c.exact_match
    ]
    assert summary.total_unexpected_diagnoses == 0, [
        c.model_dump() for c in summary.cases if c.unexpected_root_causes
    ]

    for case in summary.cases:
        expected = set(case.expected_root_causes) if case.expected_bug else set()
        actual = set(case.detected_root_causes)
        assert actual == expected, f"Case {case.case_id}: expected {expected}, got {actual}"
