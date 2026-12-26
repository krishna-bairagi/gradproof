"""gradproof: Differential metamorphic correctness & causal localization engine for PyTorch training."""

from __future__ import annotations

__version__ = "0.1.0"

from gradproof.adapters.base import BatchSpec, PackedSample, TrainingSubject
from gradproof.adapters.transformers import (
    CausalLMSubject,
    TinyLlamaConfig,
    TinyLlamaLM,
    TrainingLoopPolicy,
)
from gradproof.assertions import assert_gradproof_clean
from gradproof.bench.zoo import default_probes, run_benchmark_suite, run_bisect_case
from gradproof.bisect.localizer import CausalBisector
from gradproof.bisect.repro_gen import write_standalone_reproducer
from gradproof.core.models import (
    BenchSummary,
    BisectResult,
    ProbeFinding,
    ProbeStatus,
    RootCause,
    Severity,
    ToleranceClass,
    VerificationReport,
)
from gradproof.probes.base import VerificationRunner
from gradproof.probes.checkpoint import CheckpointParityProbe
from gradproof.probes.grad_accum import GradAccumEquivalenceProbe
from gradproof.probes.hygiene import AutogradHygieneProbe, KvCacheParityProbe
from gradproof.probes.packing import PackingLeakageProbe
from gradproof.probes.padding import PaddingAndShiftProbe

__all__ = [
    "AutogradHygieneProbe",
    "BatchSpec",
    "BenchSummary",
    "BisectResult",
    "CausalBisector",
    "CausalLMSubject",
    "CheckpointParityProbe",
    "GradAccumEquivalenceProbe",
    "KvCacheParityProbe",
    "PackedSample",
    "PackingLeakageProbe",
    "PaddingAndShiftProbe",
    "ProbeFinding",
    "ProbeStatus",
    "RootCause",
    "Severity",
    "TinyLlamaConfig",
    "TinyLlamaLM",
    "ToleranceClass",
    "TrainingLoopPolicy",
    "TrainingSubject",
    "VerificationReport",
    "VerificationRunner",
    "__version__",
    "assert_gradproof_clean",
    "default_probes",
    "run_benchmark_suite",
    "run_bisect_case",
    "write_standalone_reproducer",
]
