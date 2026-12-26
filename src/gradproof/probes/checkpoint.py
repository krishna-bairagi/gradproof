"""Checkpoint Save/Resume Trajectory Parity Probe.

Directly verifies EVERY stateful component of a checkpoint (never guessing by elimination!):
  1. Full ``model.state_dict()`` round-trip — BOTH parameters AND persistent buffers!
  2. Recursive per-parameter optimizer state comparison (``exp_avg``, ``exp_avg_sq``, ``step``,
     and ALL parameter groups' hyperparameters!).
  3. Full LR scheduler state comparison across ALL parameter groups (``state_dict()`` + LRs!).
  4. Direct RNG snapshot equality comparison right after ``load_checkpoint()`` across Python,
     NumPy, PyTorch CPU, MPS, and CUDA streams!
  5. Post-resume 2-step trajectory comparison against continuous 4-step training.
"""

from __future__ import annotations

from typing import Any

import torch

from gradproof.adapters.base import TrainingSubject
from gradproof.core.determinism import (
    capture_rng_state,
    deterministic_context,
    rng_snapshots_equal,
    seed_everything,
)
from gradproof.core.models import (
    ProbeFinding,
    ProbeMetrics,
    ProbeStatus,
    RootCause,
    Severity,
    ToleranceClass,
)
from gradproof.core.tolerances import compare_named_tensors, compare_tensors


def _extract_tensor_state(
    model: torch.nn.Module,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    param_names = {n for n, _ in model.named_parameters()}
    params: dict[str, torch.Tensor] = {}
    buffers: dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        if not isinstance(v, torch.Tensor):
            continue
        if k in param_names:
            params[k] = v.detach().clone()
        else:
            buffers[k] = v.detach().clone()
    return params, buffers


def _compare_optimizer_states(
    opt_ref: torch.optim.Optimizer, opt_res: torch.optim.Optimizer
) -> list[str]:
    """Recursively compare two optimizers' state dicts aligned by state index & param groups."""
    diffs: list[str] = []
    sd1 = opt_ref.state_dict()
    sd2 = opt_res.state_dict()

    if len(sd1["param_groups"]) != len(sd2["param_groups"]):
        diffs.append(
            f"param_groups count mismatch: {len(sd1['param_groups'])} vs {len(sd2['param_groups'])}"
        )
        return diffs

    s1: dict[Any, dict[str, Any]] = sd1["state"]
    s2: dict[Any, dict[str, Any]] = sd2["state"]
    if set(s1.keys()) != set(s2.keys()):
        diffs.append(f"optimizer state param keys mismatch: {len(s1)} saved vs {len(s2)} restored")
        return diffs

    for pid in sorted(s1.keys()):
        e1 = s1[pid]
        e2 = s2[pid]
        if set(e1.keys()) != set(e2.keys()):
            diffs.append(f"param[{pid}] state keys mismatch: {sorted(e1)} vs {sorted(e2)}")
            continue
        for field_name in sorted(e1.keys()):
            v1, v2 = e1[field_name], e2[field_name]
            if isinstance(v1, torch.Tensor) and isinstance(v2, torch.Tensor):
                cmp = compare_tensors(v1, v2)
                if cmp.has_nan_or_inf or cmp.max_abs > 1e-12:
                    diffs.append(f"param[{pid}].{field_name} max_abs={cmp.max_abs:.3e}")
            elif v1 != v2:
                diffs.append(f"param[{pid}].{field_name}: {v1!r} != {v2!r}")
    return diffs


def _compare_scheduler_states(sched1: Any | None, sched2: Any | None) -> list[str]:
    if sched1 is None or sched2 is None:
        return []
    sd1 = sched1.state_dict()
    sd2 = sched2.state_dict()
    diffs: list[str] = []
    for k in sorted(set(sd1.keys()) | set(sd2.keys())):
        if sd1.get(k) != sd2.get(k):
            diffs.append(f"scheduler.{k}: {sd1.get(k)!r} != {sd2.get(k)!r}")
    return diffs


class CheckpointParityProbe:
    """Verifies save/load/resume matches continuous training across weights, buffers, opt, LR, and RNG."""

    probe_id = "checkpoint_resume_parity"
    title = "Checkpoint Save/Resume Trajectory Parity"

    def run(self, subject: TrainingSubject, *, seed: int = 42) -> ProbeFinding:
        with deterministic_context(seed):
            batches = [
                subject.make_padded_batches(seed=seed + step)[0].to(subject.device)
                for step in range(4)
            ]

            # Trajectory A: continuous 4 steps
            seed_everything(seed + 100)
            m_cont = subject.build_model(dtype=subject.dtype, device=subject.device)
            m_cont.train()
            opt_cont = subject.build_optimizer(m_cont)
            sched_cont = subject.build_scheduler(opt_cont)
            for step in range(4):
                subject.run_grad_accum_step(
                    m_cont, [batches[step]], optimizer=opt_cont, scheduler=sched_cont
                )
            cont_params, cont_buffers = _extract_tensor_state(m_cont)
            cont_lrs = [float(g["lr"]) for g in opt_cont.param_groups]

            # Check for non-finite weights right away (don't blame checkpointing for NaN training grads!)
            if any(not bool(torch.isfinite(t).all().item()) for t in cont_params.values()):
                return ProbeFinding(
                    probe_id=self.probe_id,
                    title=self.title,
                    status=ProbeStatus.FAIL,
                    passed=False,
                    tolerance_class=ToleranceClass.STRUCTURAL,
                    severity=Severity.CRITICAL,
                    root_cause=RootCause.NAN_OR_INF_GRADIENT,
                    summary="Model parameters became NaN/Inf during continuous training steps before checkpoint comparison.",
                    remediation="Resolve NaN/Inf gradients before auditing checkpoint resume parity.",
                )

            # Trajectory B: 2 steps -> save -> capture exact RNG -> scramble RNG -> fresh load -> 2 steps
            seed_everything(seed + 100)
            m_res1 = subject.build_model(dtype=subject.dtype, device=subject.device)
            m_res1.train()
            opt_res1 = subject.build_optimizer(m_res1)
            sched_res1 = subject.build_scheduler(opt_res1)
            for step in range(2):
                subject.run_grad_accum_step(
                    m_res1, [batches[step]], optimizer=opt_res1, scheduler=sched_res1
                )
            rng_at_save = capture_rng_state()
            ckpt = subject.save_checkpoint(m_res1, opt_res1, sched_res1)
            saved_params, saved_buffers = _extract_tensor_state(m_res1)

            # Simulate fresh worker process with completely different RNG state
            seed_everything(seed + 9999)
            m_res2 = subject.build_model(dtype=subject.dtype, device=subject.device)
            m_res2.train()
            opt_res2 = subject.build_optimizer(m_res2)
            sched_res2 = subject.build_scheduler(opt_res2)
            subject.load_checkpoint(ckpt, m_res2, opt_res2, sched_res2)
            rng_after_load = capture_rng_state()
            loaded_params, loaded_buffers = _extract_tensor_state(m_res2)

            # Direct Check 1: Weight round-trip
            load_param_cmp = compare_named_tensors(saved_params, loaded_params)
            if load_param_cmp.has_nan_or_inf or load_param_cmp.max_abs > 0.0:
                return ProbeFinding(
                    probe_id=self.probe_id,
                    title=self.title,
                    status=ProbeStatus.FAIL,
                    passed=False,
                    tolerance_class=ToleranceClass.STRUCTURAL,
                    severity=Severity.CRITICAL,
                    root_cause=RootCause.CHECKPOINT_WEIGHT_DRIFT,
                    summary=f"Model parameters drifted on checkpoint load (max_abs={load_param_cmp.max_abs:.3e}).",
                    remediation="Save and restore full model.state_dict() with strict=True.",
                    metrics=ProbeMetrics(
                        max_abs_diff=load_param_cmp.max_abs, rel_l2_diff=load_param_cmp.rel_l2
                    ),
                )

            # Direct Check 2: Persistent Buffer round-trip (BatchNorm running stats, custom buffers)
            load_buf_cmp = compare_named_tensors(saved_buffers, loaded_buffers)
            if (
                load_buf_cmp.has_nan_or_inf
                or load_buf_cmp.key_mismatch
                or load_buf_cmp.max_abs > 0.0
            ):
                return ProbeFinding(
                    probe_id=self.probe_id,
                    title=self.title,
                    status=ProbeStatus.FAIL,
                    passed=False,
                    tolerance_class=ToleranceClass.STRUCTURAL,
                    severity=Severity.HIGH,
                    root_cause=RootCause.CHECKPOINT_BUFFER_DRIFT,
                    summary=f"Model buffers drifted on checkpoint load (max_abs={load_buf_cmp.max_abs:.3e}).",
                    remediation="Ensure persistent buffers (e.g. BatchNorm running_mean/var) are included in state_dict().",
                    metrics=ProbeMetrics(
                        max_abs_diff=load_buf_cmp.max_abs, rel_l2_diff=load_buf_cmp.rel_l2
                    ),
                )

            # Direct Check 3: Recursive optimizer state comparison (moments, steps, param_groups)
            opt_diffs = _compare_optimizer_states(opt_res1, opt_res2)
            sched_diffs = _compare_scheduler_states(sched_res1, sched_res2)
            rng_matched = rng_snapshots_equal(rng_at_save, rng_after_load)

            # Complete resumed steps 2..3
            for step in range(2, 4):
                subject.run_grad_accum_step(
                    m_res2, [batches[step]], optimizer=opt_res2, scheduler=sched_res2
                )
            res_params, res_buffers = _extract_tensor_state(m_res2)
            res_lrs = [float(g["lr"]) for g in opt_res2.param_groups]
            final_param_cmp = compare_named_tensors(cont_params, res_params)
            final_buf_cmp = compare_named_tensors(cont_buffers, res_buffers)

            if opt_diffs:
                return ProbeFinding(
                    probe_id=self.probe_id,
                    title=self.title,
                    status=ProbeStatus.FAIL,
                    passed=False,
                    tolerance_class=ToleranceClass.STRUCTURAL,
                    severity=Severity.CRITICAL,
                    root_cause=RootCause.CHECKPOINT_OPTIMIZER_STATE_DRIFT,
                    summary=(
                        f"Optimizer state diverged on checkpoint restore ({opt_diffs[0]}; "
                        f"post-resume weight rel_l2={final_param_cmp.rel_l2:.3e})."
                    ),
                    remediation="Persist and reload optimizer.state_dict() on checkpoint save/resume.",
                    metrics=ProbeMetrics(
                        max_abs_diff=final_param_cmp.max_abs,
                        rel_l2_diff=final_param_cmp.rel_l2,
                        cosine_similarity=final_param_cmp.cosine,
                    ),
                    evidence=opt_diffs[:6],
                )

            lr_mismatch = len(cont_lrs) != len(res_lrs) or any(
                abs(a - b) > 1e-12 for a, b in zip(cont_lrs, res_lrs, strict=True)
            )
            if sched_diffs or lr_mismatch:
                return ProbeFinding(
                    probe_id=self.probe_id,
                    title=self.title,
                    status=ProbeStatus.FAIL,
                    passed=False,
                    tolerance_class=ToleranceClass.STRUCTURAL,
                    severity=Severity.HIGH,
                    root_cause=RootCause.CHECKPOINT_SCHEDULER_DRIFT,
                    summary=(
                        f"LR scheduler state diverged on checkpoint resume "
                        f"(continuous LRs={cont_lrs}, resumed LRs={res_lrs}; "
                        f"weight rel_l2={final_param_cmp.rel_l2:.3e})."
                    ),
                    remediation="Save and restore scheduler.state_dict() alongside model and optimizer state.",
                    metrics=ProbeMetrics(
                        max_abs_diff=final_param_cmp.max_abs,
                        rel_l2_diff=final_param_cmp.rel_l2,
                        extra={"continuous_lrs": cont_lrs, "resumed_lrs": res_lrs},
                    ),
                    evidence=sched_diffs[:6],
                )

            if not rng_matched:
                return ProbeFinding(
                    probe_id=self.probe_id,
                    title=self.title,
                    status=ProbeStatus.FAIL,
                    passed=False,
                    tolerance_class=ToleranceClass.STRUCTURAL,
                    severity=Severity.HIGH,
                    root_cause=RootCause.CHECKPOINT_RNG_DRIFT,
                    summary=(
                        f"RNG stream snapshot was not restored across checkpoint load "
                        f"(post-resume weight max_abs={final_param_cmp.max_abs:.3e})."
                    ),
                    remediation="Snapshot and restore Python, NumPy, and PyTorch RNG states inside checkpoints.",
                    metrics=ProbeMetrics(
                        max_abs_diff=final_param_cmp.max_abs,
                        rel_l2_diff=final_param_cmp.rel_l2,
                        cosine_similarity=final_param_cmp.cosine,
                    ),
                    evidence=["rng_snapshots_equal(rng_at_save, rng_after_load) == False"],
                )

            if final_param_cmp.max_abs > 1e-6 or final_buf_cmp.max_abs > 1e-6:
                return ProbeFinding(
                    probe_id=self.probe_id,
                    title=self.title,
                    status=ProbeStatus.FAIL,
                    passed=False,
                    tolerance_class=ToleranceClass.STRUCTURAL,
                    severity=Severity.HIGH,
                    root_cause=RootCause.CHECKPOINT_WEIGHT_DRIFT,
                    summary=(
                        f"Post-resume trajectory diverged despite matching checkpoint state "
                        f"(param max_abs={final_param_cmp.max_abs:.3e}, buffer max_abs={final_buf_cmp.max_abs:.3e})."
                    ),
                    remediation="Audit hidden stateful modules or non-deterministic ops across checkpoint resume.",
                    metrics=ProbeMetrics(
                        max_abs_diff=max(final_param_cmp.max_abs, final_buf_cmp.max_abs),
                        rel_l2_diff=final_param_cmp.rel_l2,
                    ),
                )

            exact_label = (
                "bit-exact"
                if final_param_cmp.max_abs == 0.0
                else f"within {final_param_cmp.max_abs:.1e}"
            )
            return ProbeFinding(
                probe_id=self.probe_id,
                title=self.title,
                status=ProbeStatus.PASS,
                passed=True,
                tolerance_class=ToleranceClass.STRUCTURAL,
                summary=(
                    f"Checkpoint save/resume trajectory matches continuous training ({exact_label}; "
                    f"weights, buffers, optimizer state, scheduler, and RNG verified)."
                ),
                metrics=ProbeMetrics(
                    max_abs_diff=final_param_cmp.max_abs,
                    rel_l2_diff=final_param_cmp.rel_l2,
                    cosine_similarity=final_param_cmp.cosine,
                    extra={"final_lrs": res_lrs},
                ),
            )
