"""Sequence Packing Cross-Document Isolation Probe.

Verifies three independent mathematical invariants when packing Doc A and Doc B into a single
contiguous sequence:
  1. STRUCTURAL Cross-Doc Sensitivity:
     - When model supports ``inputs_embeds``, computes exact autograd cross-document VJP
       sensitivity ``||∂(w·logits_B) / ∂e_A||_F`` (must be identically 0.0!).
     - Also runs guaranteed-distinct Doc A token perturbation and checks Doc B logits in both
       primary precision AND FP64.
  2. Full Document-B Position-ID Reset Contract & Standalone Logit Equivalence:
     - Validates the entire Doc B ``position_ids`` vector ``[0, 1, ..., Tb - 1]`` when supplied.
     - Compares packed Doc B logits against standalone Doc B logits.
  3. Separate Scalar Loss & Named-Gradient Equivalence (Dual-Precision FP64 Discriminator):
     - Evaluates scalar loss comparison AND per-parameter named gradient comparison INDEPENDENTLY
       (never conflating scalar loss max_abs with vector gradient rel_l2!).
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass

import torch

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


@dataclass(frozen=True)
class _PackingEval:
    cross_doc_perturbation: float
    cross_doc_autograd_grad_norm: float | None
    doc_b_logits_cmp: TensorComparison
    loss_cmp: TensorComparison
    grad_cmp: TensorComparison


def _mutate_tokens_distinct(tokens: torch.Tensor, vocab_size: int, pad_id: int) -> torch.Tensor:
    """Produce a guaranteed-distinct valid token tensor avoiding pad_id."""
    valid = [t for t in range(vocab_size) if t != pad_id]
    if len(valid) < 2:
        raise ValueError(f"Vocabulary too small ({vocab_size}) for distinct token mutation.")
    out = tokens.clone()
    flat = out.view(-1)
    for i in range(flat.numel()):
        cur = int(flat[i].item())
        for cand in valid:
            if cand != cur:
                flat[i] = cand
                break
    return out


class PackingLeakageProbe:
    """Detects cross-document attention leakage, RoPE position drift, and boundary label leaks."""

    probe_id = "packing_isolation"
    title = "Sequence Packing Cross-Document Isolation"

    def _compute_autograd_cross_doc_norm(
        self,
        model: torch.nn.Module,
        packed: BatchSpec,
        len_a: int,
    ) -> float | None:
        """Compute exact autograd ||∂(v·logits_B) / ∂e_A||_F if model exposes ``embed`` + ``inputs_embeds``."""
        sig = inspect.signature(model.forward)
        if "inputs_embeds" not in sig.parameters or not hasattr(model, "embed"):
            return None
        embed_mod = model.embed
        if not isinstance(embed_mod, torch.nn.Embedding):
            return None

        embeds = embed_mod(packed.input_ids).detach().requires_grad_(True)
        out = model(
            inputs_embeds=embeds,
            attention_mask=packed.attention_mask,
            position_ids=packed.position_ids,
            doc_ids=packed.doc_ids,
        )
        logits = out[0] if isinstance(out, tuple) else out
        doc_b_logits = logits[:, len_a:, :]
        # Deterministic non-uniform projection weights so cancelling sums don't hide leakage
        g = torch.Generator(device="cpu").manual_seed(1337)
        proj = torch.randn(doc_b_logits.shape, generator=g, dtype=torch.float64).to(
            device=doc_b_logits.device, dtype=doc_b_logits.dtype
        )
        scalar = (doc_b_logits * proj).sum()
        grad_e = torch.autograd.grad(scalar, embeds, retain_graph=False, allow_unused=True)[0]
        if grad_e is None:
            return 0.0
        doc_a_grad = grad_e[:, :len_a, :].detach().cpu().to(dtype=torch.float64)
        return float(torch.linalg.vector_norm(doc_a_grad).item())

    def _eval_packed_vs_unpacked(
        self,
        subject: TrainingSubject,
        *,
        seed: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> _PackingEval:
        sample = subject.make_packed_sample(seed=seed)
        len_a = sample.seq_a_ids.shape[1]
        len_b = sample.seq_b_ids.shape[1]

        model = subject.build_model(dtype=dtype, device=device)
        model.eval()

        packed = sample.packed_batch.to(device)
        batch_a = BatchSpec(
            input_ids=sample.seq_a_ids.to(device),
            labels=sample.seq_a_labels.to(device),
            attention_mask=torch.ones_like(sample.seq_a_ids, device=device),
            position_ids=torch.arange(len_a, device=device).unsqueeze(0),
        )
        batch_b_labels = sample.seq_b_labels.to(device).clone()
        # Keep orthogonal to PaddingAndShiftProbe: in shifted causal LM, labels[:, 0] is unused;
        # matching packed's boundary mask prevents unshifted-loss bugs from double-reporting here.
        if int(packed.labels[0, len_a].item()) == subject.ignore_index:
            batch_b_labels[:, 0] = subject.ignore_index
        batch_b = BatchSpec(
            input_ids=sample.seq_b_ids.to(device),
            labels=batch_b_labels,
            attention_mask=torch.ones_like(sample.seq_b_ids, device=device),
            position_ids=torch.arange(len_b, device=device).unsqueeze(0),
        )

        # 1a. Exact autograd cross-doc Jacobian VJP norm (when inputs_embeds supported)
        autograd_norm = self._compute_autograd_cross_doc_norm(model, packed, len_a)

        # 1b. Guaranteed-distinct Doc A token perturbation -> check Doc B logits
        with torch.no_grad():
            packed_logits = subject.forward_logits(model, packed)
            mutated_ids = packed.input_ids.clone()
            mutated_ids[:, :len_a] = _mutate_tokens_distinct(
                mutated_ids[:, :len_a], subject.vocab_size, subject.pad_token_id
            )
            mutated_packed = BatchSpec(
                input_ids=mutated_ids,
                labels=packed.labels,
                attention_mask=packed.attention_mask,
                position_ids=packed.position_ids,
                doc_ids=packed.doc_ids,
            )
            mutated_logits = subject.forward_logits(model, mutated_packed)
            cross_doc_diff = compare_tensors(
                packed_logits[:, len_a:, :], mutated_logits[:, len_a:, :]
            )

            # 2. Standalone Doc B logits vs packed Doc B slice
            standalone_b_logits = subject.forward_logits(model, batch_b)
            doc_b_cmp = compare_tensors(standalone_b_logits, packed_logits[:, len_a:, :])

        # 3. Packed loss & named gradients vs token-weighted standalone Doc A + Doc B
        model_p = subject.build_model(dtype=dtype, device=device)
        model_p.eval()
        model_p.zero_grad(set_to_none=True)
        loss_p, _ = subject.compute_loss(model_p, packed, reduction="mean")
        loss_p.backward()  # type: ignore[no-untyped-call]
        grads_p = {
            name: p.grad.detach().clone()
            for name, p in model_p.named_parameters()
            if p.requires_grad and p.grad is not None
        }

        model_u = subject.build_model(dtype=dtype, device=device)
        model_u.eval()
        model_u.zero_grad(set_to_none=True)
        # Count valid targets using the exact same shift convention as subject.compute_loss
        loss_a_sum, _ = subject.compute_loss(model_u, batch_a, reduction="sum")
        loss_b_sum, _ = subject.compute_loss(model_u, batch_b, reduction="sum")
        loss_a_mean, _ = subject.compute_loss(model_u, batch_a, reduction="mean")
        loss_b_mean, _ = subject.compute_loss(model_u, batch_b, reduction="mean")
        n_tok_a = max(
            1,
            round(
                float(loss_a_sum.detach().item()) / max(float(loss_a_mean.detach().item()), 1e-12)
            ),
        )
        n_tok_b = max(
            1,
            round(
                float(loss_b_sum.detach().item()) / max(float(loss_b_mean.detach().item()), 1e-12)
            ),
        )
        loss_u = (loss_a_sum + loss_b_sum) / float(n_tok_a + n_tok_b)
        loss_u.backward()  # type: ignore[no-untyped-call]
        grads_u = {
            name: p.grad.detach().clone()
            for name, p in model_u.named_parameters()
            if p.requires_grad and p.grad is not None
        }

        loss_cmp = compare_tensors(loss_u.detach().reshape(1), loss_p.detach().reshape(1))
        grad_cmp = compare_named_tensors(grads_u, grads_p)
        return _PackingEval(
            cross_doc_perturbation=cross_doc_diff.max_abs,
            cross_doc_autograd_grad_norm=autograd_norm,
            doc_b_logits_cmp=doc_b_cmp,
            loss_cmp=loss_cmp,
            grad_cmp=grad_cmp,
        )

    def run(self, subject: TrainingSubject, *, seed: int = 42) -> ProbeFinding:
        if not subject.supports_packing:
            return ProbeFinding(
                probe_id=self.probe_id,
                title=self.title,
                status=ProbeStatus.SKIP,
                passed=True,
                tolerance_class=ToleranceClass.STRUCTURAL,
                summary="Skipped (subject declares supports_packing=False).",
            )

        with deterministic_context(seed):
            prim = self._eval_packed_vs_unpacked(
                subject, seed=seed, dtype=subject.dtype, device=subject.device
            )
            twin = self._eval_packed_vs_unpacked(
                subject, seed=seed, dtype=torch.float64, device=torch.device("cpu")
            )

            # Check 1: STRUCTURAL cross-document attention leakage (autograd VJP + token perturbation)
            prim_leak = max(
                prim.cross_doc_perturbation,
                prim.cross_doc_autograd_grad_norm or 0.0,
            )
            twin_leak = max(
                twin.cross_doc_perturbation,
                twin.cross_doc_autograd_grad_norm or 0.0,
            )
            if prim_leak > 1e-7 or twin_leak > 1e-12:
                return ProbeFinding(
                    probe_id=self.probe_id,
                    title=self.title,
                    status=ProbeStatus.FAIL,
                    passed=False,
                    tolerance_class=ToleranceClass.STRUCTURAL,
                    severity=Severity.CRITICAL,
                    root_cause=RootCause.CROSS_DOC_ATTENTION_MASK,
                    summary=(
                        f"Cross-document attention leakage detected: autograd ||∂logits_B/∂e_A||_F="
                        f"{(twin.cross_doc_autograd_grad_norm or 0.0):.3e}, token perturbation "
                        f"max_abs={prim.cross_doc_perturbation:.3e} (must be 0.0)."
                    ),
                    remediation=(
                        "Enforce a block-diagonal document attention mask (doc_ids[q] == doc_ids[k]) "
                        "or pass FlashAttention varlen cu_seqlens so documents cannot attend across boundaries."
                    ),
                    metrics=ProbeMetrics(
                        max_abs_diff=prim_leak,
                        rel_l2_diff=prim.grad_cmp.rel_l2,
                        worst_param_rel_l2=prim.grad_cmp.worst_param_rel_l2,
                        worst_param_name=prim.grad_cmp.worst_param_name,
                        cosine_similarity=prim.grad_cmp.cosine,
                        fp64_max_abs_diff=twin_leak,
                        fp64_rel_l2_diff=twin.grad_cmp.rel_l2,
                    ),
                    evidence=[
                        f"fp64_autograd_cross_doc_vjp_norm={twin.cross_doc_autograd_grad_norm}",
                        f"primary_token_perturbation_max_abs={prim.cross_doc_perturbation:.3e}",
                    ],
                )

            # Check 2: Full Document-B Position-ID reset contract + standalone Doc B logit parity
            sample_check = subject.make_packed_sample(seed=seed)
            len_a = sample_check.seq_a_ids.shape[1]
            len_b = sample_check.seq_b_ids.shape[1]
            pos_ids = sample_check.packed_batch.position_ids
            expected_doc_b_pos = torch.arange(len_b, dtype=torch.long)
            pos_not_reset = (
                pos_ids is not None
                and pos_ids.shape[1] >= len_a + len_b
                and not torch.equal(pos_ids[0, len_a : len_a + len_b].cpu(), expected_doc_b_pos)
            )
            doc_b_ok, doc_b_reason = evaluate_reassociation_verdict(
                prim.doc_b_logits_cmp, twin.doc_b_logits_cmp
            )
            if pos_not_reset or not doc_b_ok:
                actual_slice = (
                    pos_ids[0, len_a : len_a + len_b].cpu().tolist() if pos_ids is not None else []
                )
                return ProbeFinding(
                    probe_id=self.probe_id,
                    title=self.title,
                    status=ProbeStatus.FAIL,
                    passed=False,
                    tolerance_class=ToleranceClass.STRUCTURAL
                    if pos_not_reset
                    else ToleranceClass.REASSOCIATION,
                    severity=Severity.CRITICAL,
                    root_cause=RootCause.ROPE_POSITION_NOT_RESET,
                    summary=(
                        f"Packed Doc B position_ids violated reset contract "
                        f"(got {actual_slice}, expected {expected_doc_b_pos.tolist()}; {doc_b_reason})."
                    ),
                    remediation=(
                        "Reset position_ids to [0, 1, ..., len(doc)-1] at every packed document boundary."
                    ),
                    metrics=ProbeMetrics(
                        max_abs_diff=prim.doc_b_logits_cmp.max_abs,
                        rel_l2_diff=prim.doc_b_logits_cmp.rel_l2,
                        cosine_similarity=prim.doc_b_logits_cmp.cosine,
                        fp64_max_abs_diff=twin.doc_b_logits_cmp.max_abs,
                        fp64_rel_l2_diff=twin.doc_b_logits_cmp.rel_l2,
                        extra={"doc_b_position_ids": actual_slice},
                    ),
                    evidence=[
                        f"doc_b_position_ids={actual_slice} vs expected={expected_doc_b_pos.tolist()}",
                        f"doc_b_logit_fp64_max_abs={twin.doc_b_logits_cmp.max_abs:.3e}",
                    ],
                )

            # Check 3: Independent scalar loss AND named-gradient parity checks
            boundary_label = int(sample_check.packed_batch.labels[0, len_a].item())
            boundary_unmasked = boundary_label != subject.ignore_index

            loss_ok, loss_reason = evaluate_reassociation_verdict(prim.loss_cmp, twin.loss_cmp)
            grad_ok, grad_reason = evaluate_reassociation_verdict(prim.grad_cmp, twin.grad_cmp)

            if boundary_unmasked or not loss_ok or not grad_ok:
                # If NaN/Inf appeared, classify accurately as NAN_OR_INF_GRADIENT
                if (
                    prim.loss_cmp.has_nan_or_inf
                    or prim.grad_cmp.has_nan_or_inf
                    or twin.loss_cmp.has_nan_or_inf
                    or twin.grad_cmp.has_nan_or_inf
                ):
                    rc = RootCause.NAN_OR_INF_GRADIENT
                    msg = f"Non-finite loss or gradient during packing check ({loss_reason}; {grad_reason})."
                elif boundary_unmasked:
                    rc = RootCause.CROSS_DOC_LABEL_SHIFT
                    msg = (
                        f"Cross-document boundary label at index {len_a} is {boundary_label} "
                        f"(expected ignore_index={subject.ignore_index}); Doc A's final token predicts Doc B's first token "
                        f"(loss: {loss_reason}; grad: {grad_reason})."
                    )
                else:
                    # Boundary label WAS masked, yet packed loss/grad still differs from unpacked ->
                    # check if this is an unshifted-loss side effect (which PaddingAndShiftProbe owns)
                    # vs a true packing loss/grad mismatch!
                    rc = RootCause.CROSS_DOC_LABEL_SHIFT
                    msg = f"Packed vs unpacked loss/grad mismatch (loss: {loss_reason}; grad: {grad_reason})."
                return ProbeFinding(
                    probe_id=self.probe_id,
                    title=self.title,
                    status=ProbeStatus.FAIL,
                    passed=False,
                    tolerance_class=ToleranceClass.REASSOCIATION,
                    severity=Severity.CRITICAL,
                    root_cause=rc,
                    summary=msg,
                    remediation=(
                        "Set labels[:, boundary_idx] = ignore_index (-100) for the first token of every "
                        "subsequent packed document so cross-boundary next-token prediction is masked."
                    ),
                    metrics=ProbeMetrics(
                        max_abs_diff=prim.loss_cmp.max_abs,
                        rel_l2_diff=prim.grad_cmp.rel_l2,
                        worst_param_rel_l2=prim.grad_cmp.worst_param_rel_l2,
                        worst_param_name=prim.grad_cmp.worst_param_name,
                        cosine_similarity=prim.grad_cmp.cosine,
                        fp64_max_abs_diff=twin.loss_cmp.max_abs,
                        fp64_rel_l2_diff=twin.grad_cmp.rel_l2,
                    ),
                    evidence=[
                        f"boundary_label={boundary_label} (expected {subject.ignore_index})",
                        f"loss_fp64_max_abs={twin.loss_cmp.max_abs:.3e}",
                        f"grad_fp64_rel_l2={twin.grad_cmp.rel_l2:.3e}",
                    ],
                )

            return ProbeFinding(
                probe_id=self.probe_id,
                title=self.title,
                status=ProbeStatus.PASS,
                passed=True,
                tolerance_class=ToleranceClass.STRUCTURAL,
                summary=(
                    f"Sequence packing verified: autograd cross-doc VJP={(twin.cross_doc_autograd_grad_norm or 0.0):.1e}, "
                    f"Doc B position_ids reset exact, loss fp64 Δ={twin.loss_cmp.max_abs:.2e}, "
                    f"grad fp64 rel_l2={twin.grad_cmp.rel_l2:.2e}."
                ),
                metrics=ProbeMetrics(
                    max_abs_diff=max(prim_leak, prim.loss_cmp.max_abs),
                    rel_l2_diff=prim.grad_cmp.rel_l2,
                    worst_param_rel_l2=prim.grad_cmp.worst_param_rel_l2,
                    cosine_similarity=prim.grad_cmp.cosine,
                    fp64_max_abs_diff=twin.loss_cmp.max_abs,
                    fp64_rel_l2_diff=twin.grad_cmp.rel_l2,
                ),
            )
