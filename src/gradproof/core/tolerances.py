"""Three-tier mathematical tolerance model + Dual-Precision FP64 Discriminator.

Core invariants:
    1. ``compare_tensors`` validates identical tensor shapes BEFORE flattening.
    2. ``compare_named_tensors`` validates identical parameter-name sets, matching shapes, AND
       computes BOTH global relative L2 AND worst per-parameter relative L2 (so a large layer
       cannot hide a 100%-corrupted small layer).
    3. ``evaluate_reassociation_verdict`` strictly enforces caller primary budgets (never
       silently forgiving 1% FP32 drift) and requires true collapse to <= 1e-10 in FP64.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TensorComparison:
    """Numerical distance statistics between two tensors or named tensor maps."""

    max_abs: float
    rel_l2: float
    cosine: float
    has_nan_or_inf: bool
    worst_param_rel_l2: float = 0.0
    worst_param_name: str = ""
    key_mismatch: str = ""


def compare_tensors(ref: torch.Tensor, target: torch.Tensor) -> TensorComparison:
    """Compare two same-shape tensors in float64 precision on CPU without modifying gradients."""
    if tuple(ref.shape) != tuple(target.shape):
        raise ValueError(f"Tensor shape mismatch: {tuple(ref.shape)} vs {tuple(target.shape)}")

    r = ref.detach().cpu().to(dtype=torch.float64).reshape(-1)
    t = target.detach().cpu().to(dtype=torch.float64).reshape(-1)
    if r.numel() == 0:
        return TensorComparison(max_abs=0.0, rel_l2=0.0, cosine=1.0, has_nan_or_inf=False)

    has_bad = bool(not torch.isfinite(r).all() or not torch.isfinite(t).all())
    if has_bad:
        return TensorComparison(
            max_abs=float("inf"),
            rel_l2=float("inf"),
            cosine=0.0,
            has_nan_or_inf=True,
            worst_param_rel_l2=float("inf"),
        )

    if torch.equal(r, t):
        return TensorComparison(max_abs=0.0, rel_l2=0.0, cosine=1.0, has_nan_or_inf=False)

    diff = r - t
    max_abs = float(diff.abs().max().item())
    # Scale by max magnitude before norms to prevent overflow on extreme finite inputs
    scale = max(float(r.abs().max().item()), float(t.abs().max().item()), 1e-300)
    rs = r / scale
    ts = t / scale
    ds = rs - ts

    ref_norm = float(torch.linalg.vector_norm(rs).item())
    tgt_norm = float(torch.linalg.vector_norm(ts).item())
    diff_norm = float(torch.linalg.vector_norm(ds).item())

    denom = max(ref_norm, tgt_norm, 1e-15)
    rel_l2 = 0.0 if diff_norm == 0.0 else diff_norm / denom

    if ref_norm < 1e-15 and tgt_norm < 1e-15:
        cosine = 1.0
    elif ref_norm < 1e-15 or tgt_norm < 1e-15:
        cosine = 0.0
    else:
        cosine = float(torch.dot(rs, ts).item() / (ref_norm * tgt_norm))
        cosine = max(-1.0, min(1.0, cosine))

    return TensorComparison(
        max_abs=max_abs,
        rel_l2=rel_l2,
        cosine=cosine,
        has_nan_or_inf=False,
        worst_param_rel_l2=rel_l2,
    )


def compare_named_tensors(
    ref_map: dict[str, torch.Tensor],
    tgt_map: dict[str, torch.Tensor],
) -> TensorComparison:
    """Compare two named tensor dictionaries with strict key-set, shape, and per-parameter checks."""
    ref_keys = set(ref_map.keys())
    tgt_keys = set(tgt_map.keys())
    if ref_keys != tgt_keys:
        missing = sorted(ref_keys - tgt_keys)
        extra = sorted(tgt_keys - ref_keys)
        return TensorComparison(
            max_abs=float("inf"),
            rel_l2=float("inf"),
            cosine=0.0,
            has_nan_or_inf=False,
            worst_param_rel_l2=float("inf"),
            key_mismatch=f"missing={missing[:4]}, extra={extra[:4]}",
        )

    if not ref_keys:
        return TensorComparison(max_abs=0.0, rel_l2=0.0, cosine=1.0, has_nan_or_inf=False)

    worst_rel = 0.0
    worst_name = ""
    any_nan = False
    ref_chunks: list[torch.Tensor] = []
    tgt_chunks: list[torch.Tensor] = []

    for name in sorted(ref_keys):
        rt = ref_map[name]
        tt = tgt_map[name]
        if tuple(rt.shape) != tuple(tt.shape):
            return TensorComparison(
                max_abs=float("inf"),
                rel_l2=float("inf"),
                cosine=0.0,
                has_nan_or_inf=False,
                worst_param_rel_l2=float("inf"),
                worst_param_name=name,
                key_mismatch=f"shape mismatch on '{name}': {tuple(rt.shape)} vs {tuple(tt.shape)}",
            )
        pcmp = compare_tensors(rt, tt)
        if pcmp.has_nan_or_inf:
            any_nan = True
            worst_rel = float("inf")
            worst_name = name
        elif pcmp.rel_l2 >= worst_rel and pcmp.max_abs > 1e-12:
            worst_rel = pcmp.rel_l2
            worst_name = name
        ref_chunks.append(rt.detach().cpu().to(dtype=torch.float64).reshape(-1))
        tgt_chunks.append(tt.detach().cpu().to(dtype=torch.float64).reshape(-1))

    if any_nan:
        return TensorComparison(
            max_abs=float("inf"),
            rel_l2=float("inf"),
            cosine=0.0,
            has_nan_or_inf=True,
            worst_param_rel_l2=float("inf"),
            worst_param_name=worst_name,
        )

    global_cmp = compare_tensors(torch.cat(ref_chunks, dim=0), torch.cat(tgt_chunks, dim=0))
    return TensorComparison(
        max_abs=global_cmp.max_abs,
        rel_l2=global_cmp.rel_l2,
        cosine=global_cmp.cosine,
        has_nan_or_inf=global_cmp.has_nan_or_inf,
        worst_param_rel_l2=max(global_cmp.rel_l2, worst_rel),
        worst_param_name=worst_name,
    )


def flatten_named_grads(grads: dict[str, torch.Tensor]) -> torch.Tensor:
    """Deterministically concatenate named gradient tensors in sorted parameter-name order."""
    if not grads:
        return torch.empty(0, dtype=torch.float64)
    chunks = [grads[k].detach().cpu().to(dtype=torch.float64).reshape(-1) for k in sorted(grads)]
    return torch.cat(chunks, dim=0)


def logits_kl_and_flip_rate(
    ref_logits: torch.Tensor, tgt_logits: torch.Tensor
) -> tuple[float, float, float | None]:
    """Compute mean token KL(p_ref || p_tgt), max abs logit diff, and top-1 argmax flip rate."""
    if tuple(ref_logits.shape) != tuple(tgt_logits.shape):
        raise ValueError(
            f"Logit shape mismatch: {tuple(ref_logits.shape)} vs {tuple(tgt_logits.shape)}"
        )
    if ref_logits.numel() == 0 or ref_logits.ndim < 1 or ref_logits.shape[-1] == 0:
        raise ValueError(
            f"Logits must be non-empty with vocab dim > 0, got {tuple(ref_logits.shape)}"
        )

    r = ref_logits.detach().cpu().to(dtype=torch.float64)
    t = tgt_logits.detach().cpu().to(dtype=torch.float64)
    if not torch.isfinite(r).all() or not torch.isfinite(t).all():
        return float("inf"), float("inf"), None

    max_abs = float((r - t).abs().max().item())
    vocab = r.shape[-1]
    r2 = r.reshape(-1, vocab)
    t2 = t.reshape(-1, vocab)
    log_p = torch.log_softmax(r2, dim=-1)
    log_q = torch.log_softmax(t2, dim=-1)
    p = log_p.exp()
    kl_per_token = (p * (log_p - log_q)).sum(dim=-1).clamp(min=0.0)
    mean_kl = float(kl_per_token.mean().item())
    flips = float((r2.argmax(dim=-1) != t2.argmax(dim=-1)).to(torch.float64).mean().item())
    return mean_kl, max_abs, flips


def evaluate_reassociation_verdict(
    primary: TensorComparison,
    fp64_twin: TensorComparison | None,
    *,
    primary_rel_l2_budget: float = 5e-4,
    fp64_rel_l2_floor: float = 1e-10,
    fp64_max_abs_floor: float = 1e-10,
) -> tuple[bool, str]:
    """Decide PASS vs FAIL using strict primary budget + dual-precision FP64 discrimination."""
    if primary.key_mismatch:
        return False, f"Parameter/key mismatch in primary precision: {primary.key_mismatch}."
    if primary.has_nan_or_inf:
        return False, "Non-finite (NaN/Inf) value encountered in primary precision."

    eff_primary_rel = max(primary.rel_l2, primary.worst_param_rel_l2)

    if fp64_twin is not None:
        if fp64_twin.key_mismatch:
            return False, f"Parameter/key mismatch in FP64 twin: {fp64_twin.key_mismatch}."
        if fp64_twin.has_nan_or_inf:
            return False, "Non-finite (NaN/Inf) value encountered in FP64 reference twin."

        eff_fp64_rel = max(fp64_twin.rel_l2, fp64_twin.worst_param_rel_l2)
        fp64_diverged = eff_fp64_rel > fp64_rel_l2_floor and fp64_twin.max_abs > fp64_max_abs_floor
        if fp64_diverged:
            loc = (
                f" (worst param: {fp64_twin.worst_param_name})"
                if fp64_twin.worst_param_name
                else ""
            )
            return (
                False,
                f"Persistent algebraic discrepancy in FP64 (fp64 rel_l2={eff_fp64_rel:.3e}, "
                f"fp64 max_abs={fp64_twin.max_abs:.3e}, primary rel_l2={eff_primary_rel:.3e}, "
                f"cosine={primary.cosine:.6f}){loc}.",
            )

        # FP64 agrees cleanly; enforce caller's strict primary budget (no silent 1% forgiveness!)
        if eff_primary_rel <= primary_rel_l2_budget:
            return (
                True,
                f"Observed parity in FP64 (fp64 rel_l2={eff_fp64_rel:.2e}) and primary "
                f"(rel_l2={eff_primary_rel:.2e} <= budget {primary_rel_l2_budget:.1e}).",
            )
        return (
            False,
            f"Primary precision drift exceeds budget despite FP64 parity "
            f"(primary rel_l2={eff_primary_rel:.3e} > {primary_rel_l2_budget:.1e}, "
            f"fp64 rel_l2={eff_fp64_rel:.2e}).",
        )

    if eff_primary_rel <= primary_rel_l2_budget and not math.isnan(eff_primary_rel):
        return True, f"Within primary budget (rel_l2={eff_primary_rel:.2e})."
    return (
        False,
        f"Exceeds primary budget (rel_l2={eff_primary_rel:.3e} > {primary_rel_l2_budget:.1e}).",
    )
