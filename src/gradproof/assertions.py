"""Pytest-independent assertion helper for CI and production scripts."""

from __future__ import annotations

from gradproof.adapters.base import TrainingSubject
from gradproof.bench.zoo import default_probes
from gradproof.core.models import VerificationReport
from gradproof.probes.base import VerificationRunner


def assert_gradproof_clean(subject: TrainingSubject, *, seed: int = 42) -> VerificationReport:
    """Run all gradproof metamorphic probes and raise AssertionError with diagnostics on any bug."""
    runner = VerificationRunner(default_probes())
    report = runner.run(subject, seed=seed)
    if not report.passed:
        lines = [
            f"gradproof detected {report.failed_count} mathematical training bug(s) on '{subject.name}':"
        ]
        for f in report.findings:
            if not f.passed:
                lines.append(f"  - [{f.probe_id} / {f.root_cause.value}] {f.summary}")
                if f.remediation:
                    lines.append(f"    Fix: {f.remediation}")
        raise AssertionError("\n".join(lines))
    return report
