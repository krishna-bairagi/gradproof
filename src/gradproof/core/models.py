"""Strictly typed models for gradproof probes, tolerances, causal bisection, and reports."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class ProbeStatus(StrEnum):
    """Explicit outcome status so skipped/errored probes can never masquerade as PASS."""

    PASS = "pass"
    FAIL = "fail"
    SKIP = "skip"
    ERROR = "error"
    INCONCLUSIVE = "inconclusive"


class ToleranceClass(StrEnum):
    """Formal mathematical tolerance tier (eliminates arbitrary magic epsilons)."""

    STRUCTURAL = "structural"  # Exact zero (e.g., cross-doc Jacobian, pad gradient, RNG equality)
    REASSOCIATION = "reassociation"  # Dual-precision FP64 discriminator with strict primary budget
    PRECISION_BOUNDED = "precision_bounded"  # Cross-precision (e.g. BF16/MPS vs FP64) bounded drift


class Severity(StrEnum):
    """Severity of a detected mathematical training failure."""

    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    INFO = "info"


class RootCause(StrEnum):
    """Machine-classified root cause of a training correctness violation."""

    NONE = "none"
    CROSS_DOC_ATTENTION_MASK = "cross_doc_attention_mask"
    ROPE_POSITION_NOT_RESET = "rope_position_not_reset"
    CROSS_DOC_LABEL_SHIFT = "cross_doc_label_shift"
    PACKING_STATEFUL_LEAK = "packing_stateful_leak"
    GRAD_ACCUM_TOKEN_WEIGHTING = "grad_accum_token_weighting"
    GRAD_ACCUM_LOSS_MISMATCH = "grad_accum_loss_mismatch"
    GRAD_ACCUM_CLIP_TIMING = "grad_accum_clip_timing"
    GRAD_ACCUM_SCHEDULER_STEP = "grad_accum_scheduler_step"
    GRAD_ACCUM_OPTIMIZER_DRIFT = "grad_accum_optimizer_drift"
    PADDING_LOSS_CONTAMINATION = "padding_loss_contamination"
    PADDING_ATTENTION_LEAK = "padding_attention_leak"
    LABEL_SHIFT_OFF_BY_ONE = "label_shift_off_by_one"
    BATCH_PERMUTATION_VARIANCE = "batch_permutation_variance"
    DISCONNECTED_PARAMETER = "disconnected_parameter"
    NAN_OR_INF_GRADIENT = "nan_or_inf_gradient"
    WEIGHT_DECAY_ON_NORM_OR_BIAS = "weight_decay_on_norm_or_bias"
    KV_CACHE_DRIFT = "kv_cache_drift"
    CHECKPOINT_WEIGHT_DRIFT = "checkpoint_weight_drift"
    CHECKPOINT_BUFFER_DRIFT = "checkpoint_buffer_drift"
    CHECKPOINT_OPTIMIZER_STATE_DRIFT = "checkpoint_optimizer_state_drift"
    CHECKPOINT_SCHEDULER_DRIFT = "checkpoint_scheduler_drift"
    CHECKPOINT_RNG_DRIFT = "checkpoint_rng_drift"
    NUMERICAL_KERNEL_DRIFT = "numerical_kernel_drift"
    ALGEBRAIC_MISMATCH = "algebraic_mismatch"


class ProbeMetrics(BaseModel):
    """Measured numerical evidence produced by a metamorphic probe."""

    max_abs_diff: float = 0.0
    rel_l2_diff: float = 0.0
    worst_param_rel_l2: float = 0.0
    worst_param_name: str = ""
    cosine_similarity: float = 1.0
    fp64_rel_l2_diff: float | None = None
    fp64_max_abs_diff: float | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class ProbeFinding(BaseModel):
    """Result of executing a single metamorphic correctness probe."""

    probe_id: str
    title: str
    status: ProbeStatus = ProbeStatus.PASS
    passed: bool
    tolerance_class: ToleranceClass
    severity: Severity = Severity.INFO
    root_cause: RootCause = RootCause.NONE
    summary: str
    remediation: str = ""
    duration_ms: float = 0.0
    metrics: ProbeMetrics = Field(default_factory=ProbeMetrics)
    evidence: list[str] = Field(default_factory=list)


class ModuleAttribution(BaseModel):
    """Per-module causal divergence measurement (nullable when not directly intervened)."""

    module_name: str
    module_type: str
    direct_output_max_abs: float
    direct_output_rel_l2: float
    local_aligned_max_abs: float | None = None
    local_aligned_rel_l2: float | None = None
    patched_final_kl: float | None = None
    patched_final_max_abs: float | None = None
    kl_reduction_pct: float | None = None


class BisectStep(BaseModel):
    """Single step in the causal counterfactual bisection trace."""

    step: int
    phase: str  # "binary_search" | "local_aligned_attribution"
    module_name: str
    baseline_kl: float
    patched_kl: float
    baseline_max_abs: float
    patched_max_abs: float
    kl_reduction_pct: float | None
    decision: str


class BisectResult(BaseModel):
    """Full causal localization result with culprit module(s), ATen ops, and reproducer path."""

    reference_label: str
    target_label: str
    diverged: bool
    baseline_kl: float
    baseline_max_abs: float
    baseline_top1_flip_rate: float | None
    strategy_used: (
        str  # "binary_search" | "local_aligned_fallback" | "no_divergence" | "unresolved"
    )
    passes_executed: int
    pass_breakdown: dict[str, int] = Field(default_factory=dict)
    culprit_modules: list[str] = Field(default_factory=list)
    steps: list[BisectStep] = Field(default_factory=list)
    attributions: list[ModuleAttribution] = Field(default_factory=list)
    culprit_aten_ops: list[str] = Field(default_factory=list)
    reproducer_path: str | None = None
    duration_ms: float = 0.0


class VerificationReport(BaseModel):
    """Aggregated correctness report across all probes for a training subject."""

    subject_name: str
    device: str
    dtype: str
    passed: bool
    passed_count: int
    failed_count: int
    skipped_count: int = 0
    total_duration_ms: float
    findings: list[ProbeFinding] = Field(default_factory=list)


class BenchCaseResult(BaseModel):
    """Outcome of a single case inside GradProofBench."""

    case_id: str
    category: str
    expected_bug: bool
    expected_root_causes: list[RootCause] = Field(default_factory=list)
    detected_bug: bool
    detected_root_causes: list[RootCause] = Field(default_factory=list)
    unexpected_root_causes: list[RootCause] = Field(default_factory=list)
    exact_match: bool
    duration_ms: float
    upstream_reference: str = ""


class BenchSummary(BaseModel):
    """Summary metrics for GradProofBench (Recall, FPR, Exact Root-Cause Set Accuracy, Runtime)."""

    total_cases: int
    bug_cases: int
    clean_cases: int
    true_positives: int
    false_negatives: int
    true_negatives: int
    false_positives: int
    recall: float
    false_positive_rate: float
    exact_root_cause_accuracy: float
    total_unexpected_diagnoses: int
    total_duration_ms: float
    cases: list[BenchCaseResult] = Field(default_factory=list)
