"""Padding Contamination, Independent Causal Label-Shift & Batch Permutation Probe.

Checks:
  1. Left & Right Padding Attention Isolation (primary + FP64; never forgives severe primary leaks!).
  2. Padding Loss & Gradient Isolation (right-pad AND properly-masked left-pad!).
  3. Independent Causal Label-Shift Oracle: compares subject's loss directly against
     ``F.cross_entropy(logits[:, :-1], labels[:, 1:], ignore_index=...)`` — catches unshifted,
     double-shifted (``:-2 / 2:``), AND constant losses!
  4. Batch Permutation Invariance: compares BOTH scalar loss AND named gradients in primary & FP64.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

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
    compare_named_tensors,
    compare_tensors,
    evaluate_reassociation_verdict,
)


def _reverse_batch(batch: BatchSpec) -> BatchSpec:
    return BatchSpec(
        input_ids=torch.flip(batch.input_ids, dims=[0]),
        labels=torch.flip(batch.labels, dims=[0]),
        attention_mask=torch.flip(batch.attention_mask, dims=[0])
        if batch.attention_mask is not None
        else None,
        position_ids=torch.flip(batch.position_ids, dims=[0])
        if batch.position_ids is not None
        else None,
        doc_ids=torch.flip(batch.doc_ids, dims=[0]) if batch.doc_ids is not None else None,
    )


class PaddingAndShiftProbe:
    """Detects padding loss/attention leaks, causal label-shift bugs, and permutation drift."""

    probe_id = "padding_shift_permutation"
    title = "Padding Isolation, Label-Shift & Batch Permutation Invariance"

    def _run_loss_and_grads(
        self,
        subject: TrainingSubject,
        batch: BatchSpec,
        *,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[float, torch.Tensor, dict[str, torch.Tensor]]:
        m = subject.build_model(dtype=dtype, device=device)
        m.eval()
        m.zero_grad(set_to_none=True)
        b_dev = batch.to(device)
        loss, logits = subject.compute_loss(m, b_dev, reduction="mean")
        loss.backward()  # type: ignore[no-untyped-call]
        grads = {
            name: p.grad.detach().clone()
            for name, p in m.named_parameters()
            if p.requires_grad and p.grad is not None
        }
        return float(loss.detach().item()), logits.detach(), grads

    def run(self, subject: TrainingSubject, *, seed: int = 42) -> ProbeFinding:
        with deterministic_context(seed):
            base, padded = subject.make_padded_batches(seed=seed)
            bsz, base_len = base.input_ids.shape
            left_pad_len = 4

            # Construct properly masked left-padded batch (mask first real label so pad never predicts it!)
            left_pad_ids = torch.full((bsz, left_pad_len), subject.pad_token_id, dtype=torch.long)
            left_ids = torch.cat([left_pad_ids, base.input_ids], dim=1)
            left_mask = torch.cat(
                [
                    torch.zeros((bsz, left_pad_len), dtype=torch.long),
                    torch.ones((bsz, base_len), dtype=torch.long),
                ],
                dim=1,
            )
            left_labels = torch.cat(
                [
                    torch.full((bsz, left_pad_len), subject.ignore_index, dtype=torch.long),
                    base.labels.clone(),
                ],
                dim=1,
            )
            left_labels[:, left_pad_len] = subject.ignore_index
            left_pos = torch.cat(
                [
                    torch.zeros((bsz, left_pad_len), dtype=torch.long),
                    torch.arange(base_len, dtype=torch.long).unsqueeze(0).expand(bsz, base_len),
                ],
                dim=1,
            )
            left_padded = BatchSpec(
                input_ids=left_ids,
                labels=left_labels,
                attention_mask=left_mask,
                position_ids=left_pos,
            )

            # 1. Left & Right Padding Attention Isolation (primary + FP64, strict primary budget!)
            loss_b, logits_b, grads_b = self._run_loss_and_grads(
                subject, base, dtype=subject.dtype, device=subject.device
            )
            loss_p, logits_p, grads_p = self._run_loss_and_grads(
                subject, padded, dtype=subject.dtype, device=subject.device
            )
            _, logits_l, _ = self._run_loss_and_grads(
                subject, left_padded, dtype=subject.dtype, device=subject.device
            )

            loss_b64, logits_b64, grads_b64 = self._run_loss_and_grads(
                subject, base, dtype=torch.float64, device=torch.device("cpu")
            )
            loss_p64, logits_p64, grads_p64 = self._run_loss_and_grads(
                subject, padded, dtype=torch.float64, device=torch.device("cpu")
            )
            _, logits_l64, _ = self._run_loss_and_grads(
                subject, left_padded, dtype=torch.float64, device=torch.device("cpu")
            )

            r_prim = compare_tensors(logits_b, logits_p[:, :base_len, :])
            l_prim = compare_tensors(logits_b, logits_l[:, left_pad_len:, :])
            worst_prim = l_prim if l_prim.max_abs >= r_prim.max_abs else r_prim

            r_64 = compare_tensors(logits_b64, logits_p64[:, :base_len, :])
            l_64 = compare_tensors(logits_b64, logits_l64[:, left_pad_len:, :])
            worst_64 = l_64 if l_64.max_abs >= r_64.max_abs else r_64

            attn_ok, attn_reason = evaluate_reassociation_verdict(worst_prim, worst_64)
            if not attn_ok:
                return ProbeFinding(
                    probe_id=self.probe_id,
                    title=self.title,
                    status=ProbeStatus.FAIL,
                    passed=False,
                    tolerance_class=ToleranceClass.STRUCTURAL,
                    severity=Severity.CRITICAL,
                    root_cause=RootCause.PADDING_ATTENTION_LEAK,
                    summary=(
                        f"Non-pad logits changed under left/right padding ({attn_reason}): "
                        f"attention_mask is not masking pad keys."
                    ),
                    remediation="Mask pad key positions (attention_mask == 0) with -inf before attention softmax.",
                    metrics=ProbeMetrics(
                        max_abs_diff=worst_prim.max_abs,
                        rel_l2_diff=worst_prim.rel_l2,
                        fp64_max_abs_diff=worst_64.max_abs,
                        fp64_rel_l2_diff=worst_64.rel_l2,
                    ),
                    evidence=[
                        f"left_pad_logit_max_abs_fp64={l_64.max_abs:.3e}",
                        f"right_pad_logit_max_abs_fp64={r_64.max_abs:.3e}",
                    ],
                )

            # 2. Padding loss & named-gradient isolation
            pad_loss_prim = compare_tensors(
                torch.tensor([loss_b], dtype=torch.float64),
                torch.tensor([loss_p], dtype=torch.float64),
            )
            pad_loss_64 = compare_tensors(
                torch.tensor([loss_b64], dtype=torch.float64),
                torch.tensor([loss_p64], dtype=torch.float64),
            )
            pad_grad_prim = compare_named_tensors(grads_b, grads_p)
            pad_grad_64 = compare_named_tensors(grads_b64, grads_p64)

            pad_loss_ok, pad_loss_reason = evaluate_reassociation_verdict(
                pad_loss_prim, pad_loss_64
            )
            pad_grad_ok, pad_grad_reason = evaluate_reassociation_verdict(
                pad_grad_prim, pad_grad_64
            )
            if not pad_loss_ok or not pad_grad_ok:
                return ProbeFinding(
                    probe_id=self.probe_id,
                    title=self.title,
                    status=ProbeStatus.FAIL,
                    passed=False,
                    tolerance_class=ToleranceClass.REASSOCIATION,
                    severity=Severity.CRITICAL,
                    root_cause=RootCause.PADDING_LOSS_CONTAMINATION,
                    summary=(
                        f"Appending masked padding tokens altered loss/gradients "
                        f"(loss: {pad_loss_reason}; grad: {pad_grad_reason})."
                    ),
                    remediation="Set labels[attention_mask == 0] = -100 (ignore_index) before cross-entropy loss.",
                    metrics=ProbeMetrics(
                        max_abs_diff=pad_loss_prim.max_abs,
                        rel_l2_diff=pad_grad_prim.rel_l2,
                        worst_param_rel_l2=pad_grad_prim.worst_param_rel_l2,
                        cosine_similarity=pad_grad_prim.cosine,
                        fp64_max_abs_diff=pad_loss_64.max_abs,
                        fp64_rel_l2_diff=pad_grad_64.rel_l2,
                    ),
                    evidence=[
                        f"base_loss={loss_b:.6f}, padded_loss={loss_p:.6f}",
                        f"fp64 grad rel_l2={pad_grad_64.rel_l2:.3e}",
                    ],
                )

            # 3. Independent Causal Label-Shift Oracle (catches unshifted, double-shifted, AND constant loss!)
            oracle_shifted_loss = float(
                F.cross_entropy(
                    logits_b64[:, :-1, :].contiguous().view(-1, logits_b64.shape[-1]),
                    base.labels[:, 1:].contiguous().view(-1),
                    ignore_index=subject.ignore_index,
                    reduction="mean",
                ).item()
            )
            shift_delta = abs(loss_b64 - oracle_shifted_loss)
            if shift_delta > 1e-9:
                return ProbeFinding(
                    probe_id=self.probe_id,
                    title=self.title,
                    status=ProbeStatus.FAIL,
                    passed=False,
                    tolerance_class=ToleranceClass.STRUCTURAL,
                    severity=Severity.CRITICAL,
                    root_cause=RootCause.LABEL_SHIFT_OFF_BY_ONE,
                    summary=(
                        f"Causal next-token loss diverges from shifted CE oracle by {shift_delta:.3e} "
                        f"(subject loss={loss_b64:.6f}, shifted oracle={oracle_shifted_loss:.6f}): "
                        f"labels are misaligned (missing or off-by-one shift)."
                    ),
                    remediation=(
                        "Shift logits and labels by exactly 1 for next-token prediction: "
                        "cross_entropy(logits[:, :-1], labels[:, 1:], ignore_index=-100)."
                    ),
                    metrics=ProbeMetrics(max_abs_diff=shift_delta, fp64_max_abs_diff=shift_delta),
                    evidence=[
                        f"subject_loss_fp64={loss_b64:.6f}",
                        f"shifted_ce_oracle_fp64={oracle_shifted_loss:.6f}",
                    ],
                )

            # 4. Batch Permutation Invariance (BOTH scalar loss AND named gradients!)
            rev = _reverse_batch(base)
            loss_rev, _, grads_rev = self._run_loss_and_grads(
                subject, rev, dtype=subject.dtype, device=subject.device
            )
            loss_rev64, _, grads_rev64 = self._run_loss_and_grads(
                subject, rev, dtype=torch.float64, device=torch.device("cpu")
            )
            perm_loss_prim = compare_tensors(
                torch.tensor([loss_b], dtype=torch.float64),
                torch.tensor([loss_rev], dtype=torch.float64),
            )
            perm_loss_64 = compare_tensors(
                torch.tensor([loss_b64], dtype=torch.float64),
                torch.tensor([loss_rev64], dtype=torch.float64),
            )
            perm_grad_prim = compare_named_tensors(grads_b, grads_rev)
            perm_grad_64 = compare_named_tensors(grads_b64, grads_rev64)

            perm_loss_ok, perm_loss_reason = evaluate_reassociation_verdict(
                perm_loss_prim, perm_loss_64
            )
            perm_grad_ok, perm_grad_reason = evaluate_reassociation_verdict(
                perm_grad_prim, perm_grad_64
            )
            if not perm_loss_ok or not perm_grad_ok:
                return ProbeFinding(
                    probe_id=self.probe_id,
                    title=self.title,
                    status=ProbeStatus.FAIL,
                    passed=False,
                    tolerance_class=ToleranceClass.REASSOCIATION,
                    severity=Severity.HIGH,
                    root_cause=RootCause.BATCH_PERMUTATION_VARIANCE,
                    summary=(
                        f"Batch permutation changed loss/gradients "
                        f"(loss: {perm_loss_reason}; grad: {perm_grad_reason})."
                    ),
                    remediation="Remove cross-example batch dependencies or leaky batch-order statistics.",
                    metrics=ProbeMetrics(
                        max_abs_diff=max(perm_loss_prim.max_abs, perm_grad_prim.max_abs),
                        rel_l2_diff=perm_grad_prim.rel_l2,
                        cosine_similarity=perm_grad_prim.cosine,
                        fp64_rel_l2_diff=perm_grad_64.rel_l2,
                    ),
                )

            return ProbeFinding(
                probe_id=self.probe_id,
                title=self.title,
                status=ProbeStatus.PASS,
                passed=True,
                tolerance_class=ToleranceClass.STRUCTURAL,
                summary=(
                    f"Padding isolation (fp64 grad rel_l2={pad_grad_64.rel_l2:.2e}), "
                    f"causal label-shift oracle (Δ={shift_delta:.1e}), and batch permutation "
                    f"(fp64 rel_l2={perm_grad_64.rel_l2:.2e}) verified."
                ),
                metrics=ProbeMetrics(
                    max_abs_diff=max(pad_loss_prim.max_abs, shift_delta),
                    rel_l2_diff=max(pad_grad_prim.rel_l2, perm_grad_prim.rel_l2),
                    cosine_similarity=min(pad_grad_prim.cosine, perm_grad_prim.cosine),
                    fp64_rel_l2_diff=max(pad_grad_64.rel_l2, perm_grad_64.rel_l2),
                ),
            )
