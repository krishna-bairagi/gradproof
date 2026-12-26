"""Base probe protocol and VerificationRunner orchestrating all metamorphic checks."""

from __future__ import annotations

import time
from typing import Protocol

from gradproof.adapters.base import TrainingSubject
from gradproof.core.models import (
    ProbeFinding,
    ProbeStatus,
    RootCause,
    Severity,
    ToleranceClass,
    VerificationReport,
)


class MetamorphicProbe(Protocol):
    """Single deterministic mathematical correctness probe."""

    probe_id: str
    title: str

    def run(self, subject: TrainingSubject, *, seed: int = 42) -> ProbeFinding: ...


class VerificationRunner:
    """Executes an ordered set of metamorphic probes against a ``TrainingSubject``."""

    def __init__(self, probes: list[MetamorphicProbe], *, default_seed: int = 42) -> None:
        self.probes = probes
        self.default_seed = default_seed

    def run(self, subject: TrainingSubject, *, seed: int | None = None) -> VerificationReport:
        t0 = time.perf_counter()
        use_seed = self.default_seed if seed is None else seed
        findings: list[ProbeFinding] = []

        if not self.probes:
            findings.append(
                ProbeFinding(
                    probe_id="empty_probe_suite",
                    title="Non-Empty Probe Suite",
                    status=ProbeStatus.FAIL,
                    passed=False,
                    tolerance_class=ToleranceClass.STRUCTURAL,
                    severity=Severity.HIGH,
                    root_cause=RootCause.ALGEBRAIC_MISMATCH,
                    summary="VerificationRunner executed 0 probes; an empty suite cannot pass.",
                )
            )
        else:
            for probe in self.probes:
                pt0 = time.perf_counter()
                finding = probe.run(subject, seed=use_seed)
                finding.duration_ms = round((time.perf_counter() - pt0) * 1000.0, 2)
                findings.append(finding)

        passed_count = sum(1 for f in findings if f.status == ProbeStatus.PASS)
        skipped_count = sum(1 for f in findings if f.status == ProbeStatus.SKIP)
        failed_count = sum(
            1
            for f in findings
            if f.status in {ProbeStatus.FAIL, ProbeStatus.ERROR, ProbeStatus.INCONCLUSIVE}
        )
        all_skipped = len(findings) > 0 and skipped_count == len(findings)
        return VerificationReport(
            subject_name=subject.name,
            device=str(subject.device),
            dtype=str(subject.dtype).replace("torch.", ""),
            passed=(failed_count == 0 and not all_skipped),
            passed_count=passed_count,
            failed_count=failed_count,
            skipped_count=skipped_count,
            total_duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            findings=findings,
        )
