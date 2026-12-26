"""Autograd Hygiene, Optimizer Weight-Decay Audit & KV-Cache Parity Probes."""

from __future__ import annotations

import torch
import torch.nn as nn

from gradproof.adapters.base import TrainingSubject
from gradproof.adapters.transformers import RMSNorm
from gradproof.core.determinism import deterministic_context
from gradproof.core.models import (
    ProbeFinding,
    ProbeMetrics,
    ProbeStatus,
    RootCause,
    Severity,
    ToleranceClass,
)
from gradproof.core.tolerances import compare_tensors, evaluate_reassociation_verdict

_NORM_TYPES = (RMSNorm, nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.GroupNorm)


def _collect_norm_and_bias_param_ids(model: nn.Module) -> dict[int, str]:
    """Identify true bias and normalization module parameters by module ownership (not string heuristics)."""
    protected: dict[int, str] = {}
    for mod_name, mod in model.named_modules():
        if isinstance(mod, _NORM_TYPES):
            for pname, p in mod.named_parameters(recurse=False):
                full = f"{mod_name}.{pname}" if mod_name else pname
                protected[id(p)] = full
        for pname, p in mod.named_parameters(recurse=False):
            if pname == "bias" or pname.endswith(".bias"):
                full = f"{mod_name}.{pname}" if mod_name else pname
                protected[id(p)] = full
    return protected


class AutogradHygieneProbe:
    """Checks disconnected trainable params (LoRA-safe), NaN/Inf grads, and norm/bias weight decay."""

    probe_id = "autograd_and_optimizer_hygiene"
    title = "Autograd Connectivity, NaN/Inf & Weight-Decay Audit"

    def run(self, subject: TrainingSubject, *, seed: int = 42) -> ProbeFinding:
        with deterministic_context(seed):
            base, _ = subject.make_padded_batches(seed=seed)
            model = subject.build_model(dtype=subject.dtype, device=subject.device)
            model.train()
            opt = subject.build_optimizer(model)

            # 1. Weight-decay parameter group audit using true module ownership + bias detection
            protected_ids = _collect_norm_and_bias_param_ids(model)
            bad_wd_params: list[str] = []
            for group in opt.param_groups:
                wd = float(group.get("weight_decay", 0.0))
                if wd <= 0.0:
                    continue
                for p in group["params"]:
                    if not p.requires_grad:
                        continue
                    if id(p) in protected_ids:
                        bad_wd_params.append(f"{protected_ids[id(p)]} (wd={wd})")

            if bad_wd_params:
                return ProbeFinding(
                    probe_id=self.probe_id,
                    title=self.title,
                    status=ProbeStatus.FAIL,
                    passed=False,
                    tolerance_class=ToleranceClass.STRUCTURAL,
                    severity=Severity.MEDIUM,
                    root_cause=RootCause.WEIGHT_DECAY_ON_NORM_OR_BIAS,
                    summary=(
                        f"Weight decay erroneously applied to {len(bad_wd_params)} norm/bias "
                        f"parameter(s): {', '.join(bad_wd_params[:4])}."
                    ),
                    remediation=(
                        "Split optimizer param_groups so normalization weights (RMSNorm/LayerNorm) "
                        "and biases receive weight_decay=0.0."
                    ),
                    evidence=bad_wd_params[:8],
                )

            # 2. Run one step & verify every requires_grad=True parameter received a finite gradient
            _, named_grads, _ = subject.run_grad_accum_step(model, [base.to(subject.device)])
            trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]

            nan_params = [
                n for n, g in named_grads.items() if not bool(torch.isfinite(g).all().item())
            ]
            if nan_params:
                return ProbeFinding(
                    probe_id=self.probe_id,
                    title=self.title,
                    status=ProbeStatus.FAIL,
                    passed=False,
                    tolerance_class=ToleranceClass.STRUCTURAL,
                    severity=Severity.CRITICAL,
                    root_cause=RootCause.NAN_OR_INF_GRADIENT,
                    summary=f"Non-finite (NaN/Inf) gradient detected in {len(nan_params)} parameter(s): {', '.join(nan_params[:4])}.",
                    remediation="Inspect softmax/norm/loss scaling and enable gradient anomaly detection on the failing tensor.",
                    evidence=nan_params[:8],
                )

            disconnected = [n for n in trainable_names if n not in named_grads]
            if disconnected:
                return ProbeFinding(
                    probe_id=self.probe_id,
                    title=self.title,
                    status=ProbeStatus.FAIL,
                    passed=False,
                    tolerance_class=ToleranceClass.STRUCTURAL,
                    severity=Severity.HIGH,
                    root_cause=RootCause.DISCONNECTED_PARAMETER,
                    summary=(
                        f"{len(disconnected)} trainable parameter(s) (requires_grad=True) received "
                        f"NO gradient (disconnected from loss graph): {', '.join(disconnected[:4])}."
                    ),
                    remediation=(
                        "Wire the parameter into forward(), or freeze it explicitly with requires_grad=False "
                        "(e.g. LoRA base weights)."
                    ),
                    evidence=disconnected[:8],
                )

            return ProbeFinding(
                probe_id=self.probe_id,
                title=self.title,
                status=ProbeStatus.PASS,
                passed=True,
                tolerance_class=ToleranceClass.STRUCTURAL,
                summary=(
                    f"All {len(trainable_names)} trainable parameter(s) connected with finite gradients; "
                    f"weight-decay parameter groups clean."
                ),
                metrics=ProbeMetrics(extra={"trainable_params_checked": len(trainable_names)}),
            )


class KvCacheParityProbe:
    """Verifies autoregressive token-by-token KV-cache decoding matches full causal forward logits."""

    probe_id = "kv_cache_parity"
    title = "KV-Cache vs Full-Forward Logit Equivalence"

    def run(self, subject: TrainingSubject, *, seed: int = 42) -> ProbeFinding:
        if not subject.supports_kv_cache:
            return ProbeFinding(
                probe_id=self.probe_id,
                title=self.title,
                status=ProbeStatus.SKIP,
                passed=True,
                tolerance_class=ToleranceClass.REASSOCIATION,
                summary="Skipped (subject declares supports_kv_cache=False).",
            )

        with deterministic_context(seed):
            base, _ = subject.make_padded_batches(seed=seed)

            def _eval_dtype(
                dtype: torch.dtype, device: torch.device
            ) -> tuple[bool, float, float, float]:
                m = subject.build_model(dtype=dtype, device=device)
                m.eval()
                b = base.to(device)
                with torch.no_grad():
                    full_logits = subject.forward_logits(m, b)
                    try:
                        cache_logits = subject.forward_kv_cache(m, b.input_ids)
                    except NotImplementedError:
                        return False, 0.0, 0.0, 1.0
                cmp = compare_tensors(full_logits, cache_logits)
                return True, cmp.max_abs, cmp.rel_l2, cmp.cosine

            ok_p, p_max, p_rel, p_cos = _eval_dtype(subject.dtype, subject.device)
            if not ok_p:
                return ProbeFinding(
                    probe_id=self.probe_id,
                    title=self.title,
                    status=ProbeStatus.SKIP,
                    passed=True,
                    tolerance_class=ToleranceClass.REASSOCIATION,
                    summary="Skipped (model does not implement forward_kv_cache).",
                )
            _, f_max, f_rel, f_cos = _eval_dtype(torch.float64, torch.device("cpu"))

            from gradproof.core.tolerances import TensorComparison

            ok, reason = evaluate_reassociation_verdict(
                TensorComparison(p_max, p_rel, p_cos, False),
                TensorComparison(f_max, f_rel, f_cos, False),
            )
            if not ok:
                return ProbeFinding(
                    probe_id=self.probe_id,
                    title=self.title,
                    status=ProbeStatus.FAIL,
                    passed=False,
                    tolerance_class=ToleranceClass.REASSOCIATION,
                    severity=Severity.CRITICAL,
                    root_cause=RootCause.KV_CACHE_DRIFT,
                    summary=(
                        f"Incremental KV-cache logits diverge from full causal forward ({reason}). "
                        f"Check RoPE position_ids offset or past_key_values concatenation."
                    ),
                    remediation=(
                        "Verify position_ids == past_seq_len at each decode step and ensure RoPE is "
                        "applied with exact sequence offset before appending to the KV cache."
                    ),
                    metrics=ProbeMetrics(
                        max_abs_diff=p_max,
                        rel_l2_diff=p_rel,
                        cosine_similarity=p_cos,
                        fp64_max_abs_diff=f_max,
                        fp64_rel_l2_diff=f_rel,
                    ),
                )

            return ProbeFinding(
                probe_id=self.probe_id,
                title=self.title,
                status=ProbeStatus.PASS,
                passed=True,
                tolerance_class=ToleranceClass.REASSOCIATION,
                summary=f"KV-cache decode matches full forward (fp64 rel_l2={f_rel:.2e}).",
                metrics=ProbeMetrics(
                    max_abs_diff=p_max,
                    rel_l2_diff=p_rel,
                    cosine_similarity=p_cos,
                    fp64_max_abs_diff=f_max,
                    fp64_rel_l2_diff=f_rel,
                ),
            )
