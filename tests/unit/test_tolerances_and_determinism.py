"""Unit tests for 3-tier tolerance model, dual-precision FP64 discriminator, and determinism."""

from __future__ import annotations

import torch

from gradproof.core.determinism import deterministic_context
from gradproof.core.tolerances import (
    TensorComparison,
    compare_tensors,
    evaluate_reassociation_verdict,
    logits_kl_and_flip_rate,
)


def test_dual_precision_fp64_discriminator_separates_reassociation_from_algebraic_bug() -> None:
    # Case 1: Benign FP32 reassociation noise (rel_l2=2e-4 in FP32, collapses to 1e-15 in FP64 -> PASS!)
    primary_noisy = TensorComparison(
        max_abs=1e-4, rel_l2=2e-4, cosine=0.999999, has_nan_or_inf=False
    )
    fp64_exact = TensorComparison(max_abs=1e-15, rel_l2=1e-15, cosine=1.0, has_nan_or_inf=False)
    ok, msg = evaluate_reassociation_verdict(primary_noisy, fp64_exact)
    assert ok is True
    assert "parity" in msg.lower()

    # Case 2: Genuine algebraic bug (persists in FP64 at rel_l2=0.12 -> FAIL!)
    primary_bug = TensorComparison(max_abs=0.05, rel_l2=0.12, cosine=0.98, has_nan_or_inf=False)
    fp64_bug = TensorComparison(max_abs=0.05, rel_l2=0.12, cosine=0.98, has_nan_or_inf=False)
    ok_bug, msg_bug = evaluate_reassociation_verdict(primary_bug, fp64_bug)
    assert ok_bug is False
    assert "algebraic" in msg_bug.lower()


def test_compare_tensors_and_kl_flip_rate_math() -> None:
    a = torch.tensor([[2.0, 0.0, -1.0], [0.5, 1.5, 0.2]])
    b = torch.tensor([[2.0, 0.0, -1.0], [1.6, 1.5, 0.2]])  # Flips argmax on token 1!
    cmp = compare_tensors(a, a)
    assert cmp.max_abs == 0.0 and cmp.rel_l2 == 0.0 and cmp.cosine == 1.0

    kl, max_abs, flip_rate = logits_kl_and_flip_rate(a, b)
    assert kl > 0.0
    assert abs(max_abs - 1.1) < 1e-6
    assert abs(flip_rate - 0.5) < 1e-6


def test_deterministic_context_restores_caller_rng() -> None:
    torch.manual_seed(1234)
    before = torch.rand(4)
    torch.manual_seed(1234)
    with deterministic_context(999):
        _ = torch.rand(10)
    after = torch.rand(4)
    assert torch.equal(before, after)
