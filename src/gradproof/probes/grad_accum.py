"""Variable-Length Gradient Accumulation Equivalence Probe.

Compares the subject's gradient-accumulation loop against an INDEPENDENT full-batch mathematical
oracle (never using the subject's accumulation loop as its own oracle!):
  1. Finite scalar loss parity (primary + FP64 twin).
  2. Named gradient parity before clipping (with per-parameter worst rel_L2 & NaN classification).
  3. Independent mathematically clipped gradient parity (verifies clipping actually occurs and
     matches post-accumulation clipping!).
  4. Real LR scheduler step count (must be EXACTLY 1 per optimizer update — catches 0 AND >1!).
  5. Post-update parameter parity using independent optimizers on both branches.
  6. Supports genuinely different sequence widths across microbatches via safe right-padding.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from gradproof.adapters.base import BatchSpec, TrainingSubject
from gradproof.core.determinism import deterministic_context
from gradproof.core.models import (
    ProbeFinding,
    ProbeMetrics,
    ProbeStatus,
    RootCause,
    Severity,
    ToleranceClass,
)
from gradproof.core.tolerances import (
    TensorComparison,
    compare_named_tensors,
    compare_tensors,
    evaluate_reassociation_verdict,
)


def _pad_to_width(batch: BatchSpec, target_len: int, pad_id: int, ignore_index: int) -> BatchSpec:
    cur_len = batch.input_ids.shape[1]
    if cur_len == target_len:
        return batch
    bsz = batch.input_ids.shape[0]
    diff = target_len - cur_len
    dev = batch.input_ids.device

    ids = torch.cat(
        [batch.input_ids, torch.full((bsz, diff), pad_id, dtype=batch.input_ids.dtype, device=dev)],
        dim=1,
    )
    labels = torch.cat(
        [batch.labels, torch.full((bsz, diff), ignore_index, dtype=batch.labels.dtype, device=dev)],
        dim=1,
    )
    if batch.attention_mask is not None:
        mask = torch.cat(
            [
                batch.attention_mask,
                torch.zeros((bsz, diff), dtype=batch.attention_mask.dtype, device=dev),
            ],
            dim=1,
        )
    else:
        mask = torch.cat(
            [
                torch.ones((bsz, cur_len), dtype=torch.long, device=dev),
                torch.zeros((bsz, diff), dtype=torch.long, device=dev),
            ],
            dim=1,
        )
    pos = None
    if batch.position_ids is not None:
        pos = torch.cat(
            [
                batch.position_ids,
                torch.zeros((bsz, diff), dtype=batch.position_ids.dtype, device=dev),
            ],
            dim=1,
        )
    return BatchSpec(input_ids=ids, labels=labels, attention_mask=mask, position_ids=pos)


def _concat_microbatches(
    microbatches: list[BatchSpec], *, pad_id: int, ignore_index: int
) -> BatchSpec:
    max_len = max(mb.input_ids.shape[1] for mb in microbatches)
    aligned = [_pad_to_width(mb, max_len, pad_id, ignore_index) for mb in microbatches]
    masks = [mb.attention_mask for mb in aligned if mb.attention_mask is not None]
    pos_list = [mb.position_ids for mb in aligned if mb.position_ids is not None]
    return BatchSpec(
        input_ids=torch.cat([mb.input_ids for mb in aligned], dim=0),
        labels=torch.cat([mb.labels for mb in aligned], dim=0),
        attention_mask=torch.cat(masks, dim=0) if len(masks) == len(aligned) else None,
        position_ids=torch.cat(pos_list, dim=0) if len(pos_list) == len(aligned) else None,
    )


def _independent_full_batch_oracle(
    subject: TrainingSubject,
    model: nn.Module,
    full_batch: BatchSpec,
    *,
    max_grad_norm: float | None = None,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, dict[str, torch.Tensor], float]:
    """Compute reference full-batch loss & gradients independently of subject.run_grad_accum_step."""
    model.zero_grad(set_to_none=True)
    loss_mean, _ = subject.compute_loss(model, full_batch, reduction="mean")
    loss_mean.backward()  # type: ignore[no-untyped-call]
    raw_grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    pre_clip_norm = (
        float(
            torch.linalg.vector_norm(
                torch.cat([g.detach().cpu().to(torch.float64).reshape(-1) for g in raw_grads])
            ).item()
        )
        if raw_grads
        else 0.0
    )

    if max_grad_norm is not None:
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], max_grad_norm
        )

    named_grads = {
        name: p.grad.detach().clone()
        for name, p in model.named_parameters()
        if p.requires_grad and p.grad is not None
    }
    if optimizer is not None:
        optimizer.step()
    return float(loss_mean.detach().item()), named_grads, pre_clip_norm


@dataclass(frozen=True)
class _AccumEval:
    loss_cmp: TensorComparison
    grad_cmp: TensorComparison
    param_cmp: TensorComparison
    sched_steps_reported: int
    sched_steps_observed: int | None
    pre_clip_norm: float


class GradAccumEquivalenceProbe:
    """Verifies variable-length gradient accumulation == independent full-batch oracle."""

    probe_id = "grad_accum_equivalence"
    title = "Variable-Length Gradient Accumulation Equivalence"

    def _compare_accum_vs_oracle(
        self,
        subject: TrainingSubject,
        *,
        seed: int,
        dtype: torch.dtype,
        device: torch.device,
        max_grad_norm: float | None = None,
        with_optimizer: bool = False,
    ) -> _AccumEval:
        mbs_cpu = subject.make_variable_length_microbatches(seed=seed)
        mbs = [mb.to(device) for mb in mbs_cpu]
        full_batch = _concat_microbatches(
            mbs, pad_id=subject.pad_token_id, ignore_index=subject.ignore_index
        )

        # Independent full-batch oracle
        m_ref = subject.build_model(dtype=dtype, device=device)
        m_ref.eval()
        opt_ref = subject.build_optimizer(m_ref) if with_optimizer else None
        loss_ref, grads_ref, pre_clip_norm = _independent_full_batch_oracle(
            subject, m_ref, full_batch, max_grad_norm=max_grad_norm, optimizer=opt_ref
        )

        # Candidate subject accumulation path
        m_acc = subject.build_model(dtype=dtype, device=device)
        m_acc.eval()
        opt_acc = subject.build_optimizer(m_acc) if with_optimizer else None
        sched_acc: Any | None = subject.build_scheduler(opt_acc) if opt_acc is not None else None
        sched_before = int(getattr(sched_acc, "last_epoch", 0)) if sched_acc is not None else None

        loss_acc, grads_acc, sched_reported = subject.run_grad_accum_step(
            m_acc,
            mbs,
            optimizer=opt_acc,
            scheduler=sched_acc,
            max_grad_norm=max_grad_norm,
        )
        sched_observed: int | None = None
        if sched_acc is not None and sched_before is not None:
            sched_observed = int(getattr(sched_acc, "last_epoch", sched_before)) - sched_before

        loss_cmp = compare_tensors(
            torch.tensor([loss_ref], dtype=torch.float64),
            torch.tensor([loss_acc], dtype=torch.float64),
        )
        grad_cmp = compare_named_tensors(grads_ref, grads_acc)
        param_cmp = compare_named_tensors(
            {n: p.detach() for n, p in m_ref.named_parameters()},
            {n: p.detach() for n, p in m_acc.named_parameters()},
        )
        return _AccumEval(
            loss_cmp=loss_cmp,
            grad_cmp=grad_cmp,
            param_cmp=param_cmp,
            sched_steps_reported=sched_reported,
            sched_steps_observed=sched_observed,
            pre_clip_norm=pre_clip_norm,
        )

    def run(self, subject: TrainingSubject, *, seed: int = 42) -> ProbeFinding:
        with deterministic_context(seed):
            # 1. Unclipped accumulation with independent optimizers (primary + FP64 twin)
            prim = self._compare_accum_vs_oracle(
                subject,
                seed=seed,
                dtype=subject.dtype,
                device=subject.device,
                max_grad_norm=None,
                with_optimizer=True,
            )
            twin = self._compare_accum_vs_oracle(
                subject,
                seed=seed,
                dtype=torch.float64,
                device=torch.device("cpu"),
                max_grad_norm=None,
                with_optimizer=True,
            )

            # Classify non-finite gradients cleanly as NAN_OR_INF_GRADIENT (never mislabel as token weighting!)
            if prim.grad_cmp.has_nan_or_inf or twin.grad_cmp.has_nan_or_inf:
                return ProbeFinding(
                    probe_id=self.probe_id,
                    title=self.title,
                    status=ProbeStatus.FAIL,
                    passed=False,
                    tolerance_class=ToleranceClass.STRUCTURAL,
                    severity=Severity.CRITICAL,
                    root_cause=RootCause.NAN_OR_INF_GRADIENT,
                    summary="Non-finite (NaN/Inf) gradient observed during variable-length gradient accumulation.",
                    remediation="Inspect backward pass for NaN/Inf gradients before optimizer update.",
                    metrics=ProbeMetrics(
                        max_abs_diff=float("inf"),
                        rel_l2_diff=float("inf"),
                        worst_param_name=prim.grad_cmp.worst_param_name,
                    ),
                )

            grad_ok, grad_reason = evaluate_reassociation_verdict(prim.grad_cmp, twin.grad_cmp)
            loss_ok, loss_reason = evaluate_reassociation_verdict(prim.loss_cmp, twin.loss_cmp)

            if not grad_ok:
                return ProbeFinding(
                    probe_id=self.probe_id,
                    title=self.title,
                    status=ProbeStatus.FAIL,
                    passed=False,
                    tolerance_class=ToleranceClass.REASSOCIATION,
                    severity=Severity.CRITICAL,
                    root_cause=RootCause.GRAD_ACCUM_TOKEN_WEIGHTING,
                    summary=(
                        f"Variable-length gradient accumulation diverges from independent full-batch "
                        f"oracle ({grad_reason})."
                    ),
                    remediation=(
                        "Sum token losses (reduction='sum') across all K microbatches and divide by "
                        "total valid non-ignored tokens across the accumulation window instead of "
                        "averaging per-microbatch mean losses."
                    ),
                    metrics=ProbeMetrics(
                        max_abs_diff=prim.grad_cmp.max_abs,
                        rel_l2_diff=prim.grad_cmp.rel_l2,
                        worst_param_rel_l2=prim.grad_cmp.worst_param_rel_l2,
                        worst_param_name=prim.grad_cmp.worst_param_name,
                        cosine_similarity=prim.grad_cmp.cosine,
                        fp64_max_abs_diff=twin.grad_cmp.max_abs,
                        fp64_rel_l2_diff=twin.grad_cmp.rel_l2,
                        extra={"loss_max_abs": prim.loss_cmp.max_abs},
                    ),
                    evidence=[
                        f"primary grad rel_l2={prim.grad_cmp.rel_l2:.3e}, cosine={prim.grad_cmp.cosine:.6f}",
                        f"fp64 twin grad rel_l2={twin.grad_cmp.rel_l2:.3e}, loss_diff={twin.loss_cmp.max_abs:.3e}",
                    ],
                )

            if not loss_ok:
                return ProbeFinding(
                    probe_id=self.probe_id,
                    title=self.title,
                    status=ProbeStatus.FAIL,
                    passed=False,
                    tolerance_class=ToleranceClass.REASSOCIATION,
                    severity=Severity.HIGH,
                    root_cause=RootCause.GRAD_ACCUM_LOSS_MISMATCH,
                    summary=f"Accumulated scalar loss diverges from full-batch oracle ({loss_reason}).",
                    remediation="Ensure reported accumulated loss equals total_token_loss / total_valid_tokens.",
                    metrics=ProbeMetrics(
                        max_abs_diff=prim.loss_cmp.max_abs,
                        rel_l2_diff=prim.loss_cmp.rel_l2,
                        fp64_max_abs_diff=twin.loss_cmp.max_abs,
                        fp64_rel_l2_diff=twin.loss_cmp.rel_l2,
                    ),
                )

            # 2. Real LR scheduler step count (check BEFORE post-update params so multi-step LR decay isn't mislabeled!)
            if prim.sched_steps_observed is not None and (
                prim.sched_steps_observed != 1 or prim.sched_steps_reported != 1
            ):
                return ProbeFinding(
                    probe_id=self.probe_id,
                    title=self.title,
                    status=ProbeStatus.FAIL,
                    passed=False,
                    tolerance_class=ToleranceClass.STRUCTURAL,
                    severity=Severity.HIGH,
                    root_cause=RootCause.GRAD_ACCUM_SCHEDULER_STEP,
                    summary=(
                        f"LR scheduler stepped {prim.sched_steps_observed} time(s) "
                        f"(reported={prim.sched_steps_reported}) during a single K-microbatch update (expected exactly 1)."
                    ),
                    remediation=(
                        "Call scheduler.step() strictly once per optimizer.step(), NOT inside the "
                        "inner microbatch backward loop (and never skip stepping it)."
                    ),
                    metrics=ProbeMetrics(
                        extra={
                            "scheduler_steps_observed": prim.sched_steps_observed,
                            "scheduler_steps_reported": prim.sched_steps_reported,
                            "expected": 1,
                        }
                    ),
                    evidence=[f"scheduler_steps_observed={prim.sched_steps_observed} (expected 1)"],
                )

            # 3. Post-update parameter parity (catches double/missing optimizer.step()!)
            param_ok, param_reason = evaluate_reassociation_verdict(prim.param_cmp, twin.param_cmp)
            if not param_ok:
                return ProbeFinding(
                    probe_id=self.probe_id,
                    title=self.title,
                    status=ProbeStatus.FAIL,
                    passed=False,
                    tolerance_class=ToleranceClass.REASSOCIATION,
                    severity=Severity.CRITICAL,
                    root_cause=RootCause.GRAD_ACCUM_OPTIMIZER_DRIFT,
                    summary=(
                        f"Post-step parameters diverge from full-batch optimizer update ({param_reason}): "
                        f"check optimizer.step() frequency."
                    ),
                    remediation="Invoke optimizer.step() strictly once after accumulating all K microbatches.",
                    metrics=ProbeMetrics(
                        max_abs_diff=prim.param_cmp.max_abs,
                        rel_l2_diff=prim.param_cmp.rel_l2,
                        fp64_max_abs_diff=twin.param_cmp.max_abs,
                        fp64_rel_l2_diff=twin.param_cmp.rel_l2,
                    ),
                )

            # 4. Independent gradient clipping check (choose max_grad_norm strictly below pre_clip_norm!)
            clip_target = max(1e-4, min(0.05, prim.pre_clip_norm * 0.25))
            clip_prim = self._compare_accum_vs_oracle(
                subject,
                seed=seed,
                dtype=subject.dtype,
                device=subject.device,
                max_grad_norm=clip_target,
                with_optimizer=False,
            )
            clip_twin = self._compare_accum_vs_oracle(
                subject,
                seed=seed,
                dtype=torch.float64,
                device=torch.device("cpu"),
                max_grad_norm=clip_target,
                with_optimizer=False,
            )
            clip_ok, clip_reason = evaluate_reassociation_verdict(
                clip_prim.grad_cmp, clip_twin.grad_cmp
            )
            if not clip_ok:
                return ProbeFinding(
                    probe_id=self.probe_id,
                    title=self.title,
                    status=ProbeStatus.FAIL,
                    passed=False,
                    tolerance_class=ToleranceClass.REASSOCIATION,
                    severity=Severity.HIGH,
                    root_cause=RootCause.GRAD_ACCUM_CLIP_TIMING,
                    summary=(
                        f"Clipped gradients under accumulation (max_norm={clip_target:.4f}) diverge from "
                        f"independent post-accumulation clipping ({clip_reason})."
                    ),
                    remediation=(
                        "Invoke torch.nn.utils.clip_grad_norm_ ONCE after all K microbatches finish "
                        "accumulating, right before optimizer.step()."
                    ),
                    metrics=ProbeMetrics(
                        max_abs_diff=clip_prim.grad_cmp.max_abs,
                        rel_l2_diff=clip_prim.grad_cmp.rel_l2,
                        cosine_similarity=clip_prim.grad_cmp.cosine,
                        fp64_max_abs_diff=clip_twin.grad_cmp.max_abs,
                        fp64_rel_l2_diff=clip_twin.grad_cmp.rel_l2,
                    ),
                    evidence=[
                        f"clipped grad fp64 rel_l2={clip_twin.grad_cmp.rel_l2:.3e} (max_norm={clip_target:.4f})"
                    ],
                )

            return ProbeFinding(
                probe_id=self.probe_id,
                title=self.title,
                status=ProbeStatus.PASS,
                passed=True,
                tolerance_class=ToleranceClass.REASSOCIATION,
                summary=(
                    f"Variable-length accumulation matches independent oracle "
                    f"(fp64 grad rel_l2={twin.grad_cmp.rel_l2:.2e}, loss Δ={twin.loss_cmp.max_abs:.2e}, "
                    f"clipped fp64 rel_l2={clip_twin.grad_cmp.rel_l2:.2e}, sched_steps={prim.sched_steps_observed})."
                ),
                metrics=ProbeMetrics(
                    max_abs_diff=prim.grad_cmp.max_abs,
                    rel_l2_diff=prim.grad_cmp.rel_l2,
                    worst_param_rel_l2=prim.grad_cmp.worst_param_rel_l2,
                    cosine_similarity=prim.grad_cmp.cosine,
                    fp64_max_abs_diff=twin.grad_cmp.max_abs,
                    fp64_rel_l2_diff=twin.grad_cmp.rel_l2,
                    extra={"scheduler_steps_observed": prim.sched_steps_observed},
                ),
            )
