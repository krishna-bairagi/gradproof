"""Regression tests for EVERY P0 and critical P1 finding from Codex Astra 6.3 garrytan/gstack /review + /test-audit."""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from gradproof import (
    CausalBisector,
    CausalLMSubject,
    ProbeStatus,
    TinyLlamaConfig,
    TinyLlamaLM,
    VerificationRunner,
    run_bisect_case,
    write_standalone_reproducer,
)
from gradproof.adapters.base import BatchSpec
from gradproof.adapters.transformers import RMSNorm
from gradproof.core.determinism import capture_rng_state, rng_snapshots_equal
from gradproof.core.tolerances import (
    TensorComparison,
    compare_named_tensors,
    compare_tensors,
    evaluate_reassociation_verdict,
    logits_kl_and_flip_rate,
)
from gradproof.probes.grad_accum import _concat_microbatches


def test_p0_01_gradproof_imports_cleanly_without_pytest() -> None:
    """Installing gradproof without dev-only pytest MUST NOT fail on import!"""
    code = (
        "import sys; sys.modules['pytest'] = None; "
        "import gradproof; "
        "assert hasattr(gradproof, 'assert_gradproof_clean'); "
        "assert hasattr(gradproof, 'CausalBisector')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_p0_02_rmsnorm_preserves_true_fp64_precision_below_fp32_eps() -> None:
    """RMSNorm in float64 MUST NOT downcast via .float() (preserves 2**-30 perturbation)."""
    norm = RMSNorm(2).to(dtype=torch.float64)
    x = torch.tensor([[1.0, 1.0 + 2.0**-30]], dtype=torch.float64)
    y = norm(x)
    assert y.dtype == torch.float64
    assert float((y[0, 1] - y[0, 0]).abs().item()) > 0.0


def test_p0_05_and_p0_06_bisector_never_fabricates_untested_or_nan_100pct() -> None:
    """Untested modules stay None (never synthetic 0.0%); non-finite baselines never yield 100% on useless patches."""
    res = run_bisect_case("layer5_attn_scale", seed=42)
    # Binary search does not test every stage -> untested stages MUST have None, NOT fabricated 0.0!
    assert any(a.kl_reduction_pct is None for a in res.attributions)
    assert res.pass_breakdown["discovery"] == 1
    assert res.pass_breakdown["baseline"] == 2
    assert res.passes_executed == sum(res.pass_breakdown.values())

    # Non-finite target model (always outputs NaN) MUST NOT report fictitious 100% reduction!
    class _CleanNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(4, 4)
            self.l2 = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.l2(self.l1(x))

    class _AlwaysNanNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.l1 = nn.Linear(4, 4)
            self.l2 = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _ = self.l2(self.l1(x))
            return torch.full((2, 4), float("nan"))

    x = torch.randn(2, 4)
    bis = CausalBisector().bisect(
        _CleanNet(),
        _AlwaysNanNet(),
        run_ref=lambda m: m(x),
        run_tgt=lambda m: m(x),
    )
    assert bis.diverged is True
    assert bis.baseline_top1_flip_rate is None
    assert math.isinf(bis.baseline_kl)
    for st in bis.steps:
        assert st.kl_reduction_pct != 100.0


def test_p1_tolerances_shape_check_per_param_worst_and_strict_primary_budget() -> None:
    """Shapes checked before flatten; small corrupted layer not hidden by 1e12 layer; 0.99% FP32 drift rejected."""
    with pytest.raises(ValueError, match="shape mismatch"):
        compare_tensors(torch.ones(2, 3), torch.ones(3, 2))

    # Swapped parameter keys MUST fail!
    key_cmp = compare_named_tensors({"a": torch.ones(4)}, {"b": torch.ones(4)})
    assert key_cmp.key_mismatch != ""

    # 1e12 layer MUST NOT hide a 100%-corrupted 1.0 layer!
    hidden = compare_named_tensors(
        {"big": torch.full((4,), 1e12), "small": torch.ones(4)},
        {"big": torch.full((4,), 1e12), "small": torch.zeros(4)},
    )
    assert hidden.worst_param_rel_l2 == pytest.approx(1.0, rel=1e-6)
    assert hidden.worst_param_name == "small"

    # 0.99% FP32-only drift MUST NOT be forgiven even with clean FP64 twin!
    prim = TensorComparison(
        max_abs=1e-2, rel_l2=0.0099, cosine=0.9999, has_nan_or_inf=False, worst_param_rel_l2=0.0099
    )
    twin = TensorComparison(
        max_abs=1e-15, rel_l2=1e-15, cosine=1.0, has_nan_or_inf=False, worst_param_rel_l2=1e-15
    )
    ok, _ = evaluate_reassociation_verdict(prim, twin, primary_rel_l2_budget=5e-4)
    assert ok is False

    # Analytical KL check (not just > 0!)
    ref_l = torch.tensor([[0.0, 0.0]], dtype=torch.float64)  # p = [0.5, 0.5]
    tgt_l = torch.tensor(
        [[math.log(0.75), math.log(0.25)]], dtype=torch.float64
    )  # q = [0.75, 0.25]
    expected_kl = 0.5 * math.log(0.5 / 0.75) + 0.5 * math.log(0.5 / 0.25)
    kl, _, _ = logits_kl_and_flip_rate(ref_l, tgt_l)
    assert kl == pytest.approx(expected_kl, rel=1e-9)


def test_p1_subject_init_preserves_caller_rng_and_supports_generic_hf_model_output() -> None:
    """CausalLMSubject.__init__ must not mutate caller RNG; forward_logits works on models without doc_ids and returning .logits."""
    torch.manual_seed(777)
    before = capture_rng_state()
    _ = CausalLMSubject("rng_safe", lambda: TinyLlamaLM(TinyLlamaConfig()))
    after = capture_rng_state()
    assert rng_snapshots_equal(before, after)

    class _MinimalHfLikeModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 8)
            self.proj = nn.Linear(8, 32)

        def forward(
            self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
        ) -> SimpleNamespace:
            return SimpleNamespace(logits=self.proj(self.emb(input_ids)))

    subj = CausalLMSubject(
        "hf_like",
        _MinimalHfLikeModel,
        vocab_size=32,
        supports_packing=False,
        supports_kv_cache=False,
    )
    m = subj.build_model()
    batch = BatchSpec(
        input_ids=torch.tensor([[1, 2, 3]]),
        labels=torch.tensor([[1, 2, 3]]),
        attention_mask=torch.ones((1, 3), dtype=torch.long),
        doc_ids=torch.zeros((1, 3), dtype=torch.long),
    )
    logits = subj.forward_logits(m, batch)
    assert logits.shape == (1, 3, 32)


def test_p1_variable_width_microbatch_concat_and_empty_probe_suite_fails() -> None:
    """Microbatches with genuinely different sequence widths [1,4] and [1,12] concatenate cleanly; empty suite fails."""
    mb1 = BatchSpec(
        input_ids=torch.ones((1, 4), dtype=torch.long), labels=torch.ones((1, 4), dtype=torch.long)
    )
    mb2 = BatchSpec(
        input_ids=torch.ones((1, 12), dtype=torch.long),
        labels=torch.ones((1, 12), dtype=torch.long),
    )
    combined = _concat_microbatches([mb1, mb2], pad_id=0, ignore_index=-100)
    assert combined.input_ids.shape == (2, 12)
    assert combined.labels[0, 4:].tolist() == [-100] * 8

    subj = CausalLMSubject("empty_check", lambda: TinyLlamaLM(TinyLlamaConfig()))
    rep = VerificationRunner([]).run(subj)
    assert rep.passed is False
    assert rep.findings[0].status == ProbeStatus.FAIL


def test_p1_standalone_reproducer_runs_with_gradproof_blocked_and_custom_seed(
    tmp_path: Path,
) -> None:
    """Generated reproducer MUST run in an isolated environment where `import gradproof` is forbidden!"""
    res = run_bisect_case("layer2_bf16_attn", seed=123)
    assert res.diverged is True
    assert "layers.2" in res.culprit_modules
    repro = write_standalone_reproducer(res, tmp_path, case_hint="layer2_bf16_attn", seed=123)

    runner_code = (
        "import runpy, sys; "
        "sys.modules['gradproof'] = None; "
        f"runpy.run_path({str(repro)!r}, run_name='__main__')"
    )
    proc = subprocess.run(
        [sys.executable, "-O", "-c", runner_code], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert "zero gradproof imports" in proc.stdout


def test_p1_bisector_restores_training_mode_and_handles_reused_modules_and_leaf_models() -> None:
    """Bisector preserves .training flag, supports reused shared blocks, and handles leaf nn.Linear."""

    class _SharedNet(nn.Module):
        def __init__(self, scale: float = 1.0) -> None:
            super().__init__()
            self.shared = nn.Linear(4, 4, bias=False)
            self.scale = scale

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.shared(x)
            return self.shared(h) * self.scale

    ref = _SharedNet(1.0).train()
    tgt = _SharedNet(2.0).train()
    tgt.load_state_dict(ref.state_dict())
    x = torch.randn(2, 4)

    res = CausalBisector().bisect(ref, tgt, run_ref=lambda m: m(x), run_tgt=lambda m: m(x))
    assert res.diverged is True
    assert ref.training is True
    assert tgt.training is True

    # Leaf nn.Linear models (no child modules) must not crash with IndexError!
    l1 = nn.Linear(4, 4)
    l2 = nn.Linear(4, 4)
    with torch.no_grad():
        l2.weight.copy_(l1.weight * 2.0)
        l2.bias.copy_(l1.bias)
    leaf_res = CausalBisector().bisect(l1, l2, run_ref=lambda m: m(x), run_tgt=lambda m: m(x))
    assert leaf_res.diverged is True
    assert leaf_res.culprit_modules == ["<root>"]
