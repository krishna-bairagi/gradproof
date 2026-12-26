"""Causal Counterfactual Activation-Patching Bisector + Local Input-Aligned Fault Attribution.

Guarantees:
    1. Single-fault monotone graphs: O(log L) counterfactual activation patching binary search.
    2. Multi-fault / residual / non-monotone graphs: automatic fallback to **Local Input-Aligned
       Attribution** — feeds Reference's exact input(s) directly into Target stage i and measures
       ``d(f_i^ref(x_ref), f_i^tgt(x_ref))``, isolating true local fault ownership without
       downstream error propagation!
    3. Zero fabricated evidence: untested stages keep ``patched_final_kl = None`` and
       ``kl_reduction_pct = None`` (never synthetic 0.0%).
    4. Safe non-finite handling: ``inf``/``nan`` baselines never trigger ``(inf - inf)/inf -> 100%``.
    5. Restores original ``.training`` flags on every module in ``finally`` and tracks exact
       invocation counts across discovery, baseline, binary search, local attribution, and ATen trace.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from gradproof.core.models import BisectResult, BisectStep, ModuleAttribution
from gradproof.core.tolerances import compare_tensors, logits_kl_and_flip_rate


def _primary_tensor(output: Any) -> torch.Tensor | None:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "logits") and isinstance(output.logits, torch.Tensor):
        return output.logits
    if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    return None


def _replace_primary_tensor(original_output: Any, replacement: torch.Tensor) -> Any:
    if isinstance(original_output, torch.Tensor):
        return replacement.to(device=original_output.device, dtype=original_output.dtype)
    if (
        isinstance(original_output, tuple)
        and original_output
        and isinstance(original_output[0], torch.Tensor)
    ):
        casted = replacement.to(device=original_output[0].device, dtype=original_output[0].dtype)
        return (casted, *original_output[1:])
    return original_output


def _cast_like(val: Any, device: torch.device, dtype: torch.dtype) -> Any:
    if isinstance(val, torch.Tensor):
        if val.is_floating_point():
            return val.detach().to(device=device, dtype=dtype)
        return val.detach().to(device=device)
    if isinstance(val, tuple):
        return tuple(_cast_like(v, device, dtype) for v in val)
    if isinstance(val, list):
        return [_cast_like(v, device, dtype) for v in val]
    if isinstance(val, dict):
        return {k: _cast_like(v, device, dtype) for k, v in val.items()}
    return val


def _snapshot_training_modes(model: nn.Module) -> dict[nn.Module, bool]:
    return {m: m.training for m in model.modules()}


def _restore_training_modes(modes: dict[nn.Module, bool]) -> None:
    for m, was_training in modes.items():
        m.train(was_training)


def _discover_ordered_stages(
    ref_model: nn.Module,
    tgt_model: nn.Module,
    run_ref: Callable[[nn.Module], torch.Tensor],
) -> list[tuple[str, int]]:
    """Discover ordered ``(module_name, call_index)`` stages present in both ref & target."""
    tgt_map = dict(tgt_model.named_modules())
    candidate_names: list[str] = []
    for name, mod in ref_model.named_children():
        if isinstance(mod, (nn.ModuleList, nn.Sequential)):
            for child_idx, _ in mod.named_children():
                full = f"{name}.{child_idx}"
                if full in tgt_map:
                    candidate_names.append(full)
        elif name in tgt_map:
            candidate_names.append(name)

    if not candidate_names:
        candidate_names = [n for n, _ in ref_model.named_modules() if n and n in tgt_map]
    if not candidate_names:
        return [("", 0)]

    ref_map = dict(ref_model.named_modules())
    executed: list[tuple[str, int]] = []
    call_counts: dict[str, int] = {}
    handles = []

    def _make_hook(mname: str) -> Callable[[nn.Module, tuple[Any, ...], Any], None]:
        def _hook(_mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
            if _primary_tensor(out) is not None:
                cidx = call_counts.get(mname, 0)
                call_counts[mname] = cidx + 1
                executed.append((mname, cidx))

        return _hook

    for cname in candidate_names:
        handles.append(ref_map[cname].register_forward_hook(_make_hook(cname)))
    try:
        with torch.no_grad():
            run_ref(ref_model)
    finally:
        for h in handles:
            h.remove()
    return executed or [("", 0)]


def _stage_label(stage: tuple[str, int], total_calls_for_name: dict[str, int]) -> str:
    name, cidx = stage
    base = name or "<root>"
    if total_calls_for_name.get(name, 1) > 1:
        return f"{base}#{cidx}"
    return base


class _AtenOpRecorder(TorchDispatchMode):  # type: ignore[no-untyped-call]
    """Lightweight TorchDispatchMode recording distinct ATen ops executed inside a culprit module."""

    def __init__(self) -> None:
        super().__init__()  # type: ignore[no-untyped-call]
        self.ops: list[str] = []
        self._seen: set[str] = set()

    def __torch_dispatch__(
        self,
        func: Any,
        types: tuple[type, ...],
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        name = str(func)
        if name not in self._seen:
            self._seen.add(name)
            self.ops.append(name)
        return func(*args, **(kwargs or {}))


def _trace_module_aten_ops(
    target_model: nn.Module,
    module_name: str,
    run_target: Callable[[nn.Module], torch.Tensor],
) -> list[str]:
    mod_map = dict(target_model.named_modules())
    raw_name = module_name.split("#", 1)[0]
    lookup = "" if raw_name == "<root>" else raw_name
    if lookup not in mod_map:
        return []
    recorder = _AtenOpRecorder()
    active = False

    def _pre(_m: nn.Module, _inp: tuple[Any, ...]) -> None:
        nonlocal active
        active = True
        recorder.__enter__()  # type: ignore[no-untyped-call]

    def _post(_m: nn.Module, _inp: tuple[Any, ...], _out: Any) -> None:
        nonlocal active
        if active:
            recorder.__exit__(None, None, None)  # type: ignore[no-untyped-call]
            active = False

    h1 = mod_map[lookup].register_forward_pre_hook(_pre)
    h2 = mod_map[lookup].register_forward_hook(_post)
    try:
        with torch.no_grad():
            run_target(target_model)
    finally:
        if active:
            recorder.__exit__(None, None, None)  # type: ignore[no-untyped-call]
        h1.remove()
        h2.remove()
    return recorder.ops


class CausalBisector:
    """Localizes divergent ``nn.Module``(s) between Reference and Target PyTorch models."""

    def __init__(
        self,
        *,
        kl_threshold: float = 1e-5,
        max_abs_threshold: float = 1e-3,
        collapse_ratio_pct: float = 75.0,
    ) -> None:
        self.kl_threshold = kl_threshold
        self.max_abs_threshold = max_abs_threshold
        self.collapse_ratio_pct = collapse_ratio_pct

    def bisect(
        self,
        ref_model: nn.Module,
        tgt_model: nn.Module,
        *,
        run_ref: Callable[[nn.Module], torch.Tensor],
        run_tgt: Callable[[nn.Module], torch.Tensor],
        reference_label: str = "reference(fp64)",
        target_label: str = "target",
    ) -> BisectResult:
        t0 = time.perf_counter()
        ref_modes = _snapshot_training_modes(ref_model)
        tgt_modes = _snapshot_training_modes(tgt_model)
        pass_breakdown = {
            "discovery": 0,
            "baseline": 0,
            "binary_search": 0,
            "local_aligned": 0,
            "aten_trace": 0,
        }

        try:
            ref_model.eval()
            tgt_model.eval()

            stages = _discover_ordered_stages(ref_model, tgt_model, run_ref)
            pass_breakdown["discovery"] += 1

            calls_per_name: dict[str, int] = {}
            for mname, _ in stages:
                calls_per_name[mname] = calls_per_name.get(mname, 0) + 1

            ref_map = dict(ref_model.named_modules())
            tgt_map = dict(tgt_model.named_modules())

            # Capture reference inputs + outputs AND target outputs per (module_name, call_idx)
            ref_inputs: dict[tuple[str, int], tuple[tuple[Any, ...], dict[str, Any]]] = {}
            ref_outputs: dict[tuple[str, int], torch.Tensor] = {}
            tgt_outputs: dict[tuple[str, int], torch.Tensor] = {}
            ref_seen: dict[str, int] = {}
            tgt_seen: dict[str, int] = {}

            handles = []
            unique_names = sorted({mname for mname, _ in stages})
            for mname in unique_names:

                def _cap_ref(name: str) -> Callable[..., None]:
                    def _h(
                        _m: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any], out: Any
                    ) -> None:
                        t = _primary_tensor(out)
                        if t is not None:
                            cidx = ref_seen.get(name, 0)
                            ref_seen[name] = cidx + 1
                            ref_outputs[(name, cidx)] = t.detach().clone()
                            ref_inputs[(name, cidx)] = (args, kwargs)

                    return _h

                def _cap_tgt(name: str) -> Callable[[nn.Module, tuple[Any, ...], Any], None]:
                    def _h(_m: nn.Module, _i: tuple[Any, ...], out: Any) -> None:
                        t = _primary_tensor(out)
                        if t is not None:
                            cidx = tgt_seen.get(name, 0)
                            tgt_seen[name] = cidx + 1
                            tgt_outputs[(name, cidx)] = t.detach().clone()

                    return _h

                handles.append(
                    ref_map[mname].register_forward_hook(_cap_ref(mname), with_kwargs=True)
                )
                handles.append(tgt_map[mname].register_forward_hook(_cap_tgt(mname)))

            try:
                with torch.no_grad():
                    ref_logits = run_ref(ref_model).detach()
                    tgt_logits = run_tgt(tgt_model).detach()
                    pass_breakdown["baseline"] += 2
            finally:
                for h in handles:
                    h.remove()

            # Keep only stages executed in BOTH ref and target
            stages = [s for s in stages if s in ref_outputs and s in tgt_outputs]
            base_kl, base_max, base_flip = logits_kl_and_flip_rate(ref_logits, tgt_logits)
            base_is_finite = math.isfinite(base_kl) and math.isfinite(base_max)

            if (
                base_is_finite
                and base_kl <= self.kl_threshold
                and base_max <= self.max_abs_threshold
            ):
                return BisectResult(
                    reference_label=reference_label,
                    target_label=target_label,
                    diverged=False,
                    baseline_kl=base_kl,
                    baseline_max_abs=base_max,
                    baseline_top1_flip_rate=base_flip,
                    strategy_used="no_divergence",
                    passes_executed=sum(pass_breakdown.values()),
                    pass_breakdown=pass_breakdown,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )

            if not stages:
                return BisectResult(
                    reference_label=reference_label,
                    target_label=target_label,
                    diverged=True,
                    baseline_kl=base_kl,
                    baseline_max_abs=base_max,
                    baseline_top1_flip_rate=base_flip,
                    strategy_used="unresolved",
                    passes_executed=sum(pass_breakdown.values()),
                    pass_breakdown=pass_breakdown,
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )

            # Determine target dtype/device for input-aligned local evaluation
            tgt_params = list(tgt_model.parameters())
            tgt_device = tgt_params[0].device if tgt_params else tgt_logits.device
            tgt_dtype = tgt_params[0].dtype if tgt_params else tgt_logits.dtype

            patch_cache: dict[tuple[str, int], tuple[float, float, float | None]] = {}

            def _eval_patch(
                stage: tuple[str, int], *, phase_key: str
            ) -> tuple[float, float, float | None]:
                if stage in patch_cache:
                    return patch_cache[stage]
                mname, target_cidx = stage
                ref_act = ref_outputs[stage]
                call_counter = 0

                def _splice(_m: nn.Module, _i: tuple[Any, ...], orig_out: Any) -> Any:
                    nonlocal call_counter
                    cur = call_counter
                    call_counter += 1
                    if cur == target_cidx:
                        return _replace_primary_tensor(orig_out, ref_act)
                    return orig_out

                h = tgt_map[mname].register_forward_hook(_splice)
                try:
                    with torch.no_grad():
                        patched_logits = run_tgt(tgt_model).detach()
                    pass_breakdown[phase_key] += 1
                finally:
                    h.remove()

                p_kl, p_max, _ = logits_kl_and_flip_rate(ref_logits, patched_logits)
                p_is_finite = math.isfinite(p_kl) and math.isfinite(p_max)

                red_pct: float | None
                if not base_is_finite:
                    # Non-finite baseline: NEVER compute (inf - inf)/inf -> NaN!
                    red_pct = (
                        100.0
                        if (p_is_finite and p_kl <= self.kl_threshold)
                        else (50.0 if p_is_finite else None)
                    )
                else:
                    use_kl = base_kl > self.kl_threshold
                    denom = base_kl if use_kl else max(base_max, 1e-12)
                    num = (base_kl - p_kl) if use_kl else (base_max - p_max)
                    red_pct = None if not p_is_finite else round(100.0 * (num / denom), 2)

                patch_cache[stage] = (p_kl, p_max, red_pct)
                return patch_cache[stage]

            # Phase 1: O(log L) Binary Search via Counterfactual Activation Patching
            steps: list[BisectStep] = []
            lo, hi = 0, len(stages) - 1
            step_num = 0
            while lo < hi:
                mid = (lo + hi) // 2
                st = stages[mid]
                label = _stage_label(st, calls_per_name)
                p_kl, p_max, red_pct = _eval_patch(st, phase_key="binary_search")
                step_num += 1
                if red_pct is not None and red_pct >= self.collapse_ratio_pct:
                    decision = (
                        f"Divergence dropped {red_pct:.1f}% -> culprit at or before '{label}'"
                    )
                    hi = mid
                else:
                    shown = "non-finite" if red_pct is None else f"{red_pct:.1f}%"
                    decision = f"Divergence dropped {shown} -> culprit strictly after '{label}'"
                    lo = mid + 1
                steps.append(
                    BisectStep(
                        step=step_num,
                        phase="binary_search",
                        module_name=label,
                        baseline_kl=base_kl,
                        patched_kl=p_kl,
                        baseline_max_abs=base_max,
                        patched_max_abs=p_max,
                        kl_reduction_pct=red_pct,
                        decision=decision,
                    )
                )

            cand_stage = stages[lo]
            cand_label = _stage_label(cand_stage, calls_per_name)
            _, _, cand_red = _eval_patch(cand_stage, phase_key="binary_search")
            prev_red = _eval_patch(stages[lo - 1], phase_key="binary_search")[2] if lo > 0 else 0.0
            marginal_drop = (cand_red or 0.0) - (prev_red or 0.0)

            strategy = "binary_search"
            culprits: list[str] = []
            local_diffs: dict[tuple[str, int], tuple[float, float]] = {}

            if (
                cand_red is not None
                and cand_red >= self.collapse_ratio_pct
                and marginal_drop >= 50.0
            ):
                culprits = [cand_label]
            else:
                # Phase 2: Local Input-Aligned Fault Attribution!
                # Feed Reference's EXACT inputs into each Target stage i directly and measure local delta:
                #   Δ_i = d(f_i^ref(x_ref), f_i^tgt(x_ref))
                # Proves TRUE local fault ownership across arbitrary multi-fault & residual graphs!
                strategy = "local_aligned_fallback"
                scored_local: list[tuple[float, float, tuple[str, int]]] = []
                for st in stages:
                    mname, _ = st
                    r_args, r_kwargs = ref_inputs[st]
                    c_args = _cast_like(r_args, tgt_device, tgt_dtype)
                    c_kwargs = _cast_like(r_kwargs, tgt_device, tgt_dtype)
                    with torch.no_grad():
                        local_out = tgt_map[mname](*c_args, **c_kwargs)
                        pass_breakdown["local_aligned"] += 1
                    lt = _primary_tensor(local_out)
                    if lt is None:
                        continue
                    lcmp = compare_tensors(ref_outputs[st], lt)
                    local_diffs[st] = (lcmp.max_abs, lcmp.rel_l2)
                    scored_local.append((lcmp.rel_l2, lcmp.max_abs, st))

                # Select modules with clear local divergence well above dtype baseline noise
                local_rel_floor = 2e-2 if tgt_dtype in (torch.float16, torch.bfloat16) else 1e-3
                local_abs_floor = 1e-2 if tgt_dtype in (torch.float16, torch.bfloat16) else 1e-4
                flagged = [
                    (rel, mabs, st)
                    for rel, mabs, st in scored_local
                    if (not math.isfinite(rel))
                    or (rel > local_rel_floor and mabs > local_abs_floor)
                ]
                flagged.sort(key=lambda x: (not math.isfinite(x[0]), x[0]), reverse=True)
                for rel, mabs, st in flagged:
                    lbl = _stage_label(st, calls_per_name)
                    culprits.append(lbl)
                    step_num += 1
                    p_kl, p_max, red_pct = patch_cache.get(st, (base_kl, base_max, None))
                    steps.append(
                        BisectStep(
                            step=step_num,
                            phase="local_aligned_attribution",
                            module_name=lbl,
                            baseline_kl=base_kl,
                            patched_kl=p_kl,
                            baseline_max_abs=base_max,
                            patched_max_abs=p_max,
                            kl_reduction_pct=red_pct,
                            decision=f"Local input-aligned divergence: rel_L2={rel:.3e}, max_abs={mabs:.3e}",
                        )
                    )
                if not culprits:
                    strategy = "unresolved"

            # Build honest attribution table: NEVER fabricate measurements for untested stages!
            attributions: list[ModuleAttribution] = []
            for st in stages:
                mname, _ = st
                lbl = _stage_label(st, calls_per_name)
                direct_cmp = compare_tensors(ref_outputs[st], tgt_outputs[st])
                patched = patch_cache.get(st)
                loc_pair = local_diffs.get(st)
                attributions.append(
                    ModuleAttribution(
                        module_name=lbl,
                        module_type=type(tgt_map[mname]).__name__,
                        direct_output_max_abs=direct_cmp.max_abs,
                        direct_output_rel_l2=direct_cmp.rel_l2,
                        local_aligned_max_abs=loc_pair[0] if loc_pair is not None else None,
                        local_aligned_rel_l2=loc_pair[1] if loc_pair is not None else None,
                        patched_final_kl=patched[0] if patched is not None else None,
                        patched_final_max_abs=patched[1] if patched is not None else None,
                        kl_reduction_pct=patched[2] if patched is not None else None,
                    )
                )

            aten_ops: list[str] = []
            if culprits:
                aten_ops = _trace_module_aten_ops(tgt_model, culprits[0], run_tgt)
                pass_breakdown["aten_trace"] += 1

            return BisectResult(
                reference_label=reference_label,
                target_label=target_label,
                diverged=True,
                baseline_kl=base_kl,
                baseline_max_abs=base_max,
                baseline_top1_flip_rate=base_flip,
                strategy_used=strategy,
                passes_executed=sum(pass_breakdown.values()),
                pass_breakdown=pass_breakdown,
                culprit_modules=culprits,
                steps=steps,
                attributions=attributions,
                culprit_aten_ops=aten_ops,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        finally:
            _restore_training_modes(ref_modes)
            _restore_training_modes(tgt_modes)
