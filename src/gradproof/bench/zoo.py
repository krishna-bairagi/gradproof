"""GradProofBench — 24-case ground-truth corpus with STRICT exact root-cause set scoring.

Includes:
  - 16 real silent ML training bug classes (each mapped to its exact expected RootCause set)
  - 8 clean unmodified reference pipelines (including LoRA, dropout+checkpoint, 8-layer, and MPS)
  - 3 built-in 8-layer Transformer causal bisection cases (FP32 single-fault, real BF16 fault,
    and dual simultaneous faults triggering Local Input-Aligned Attribution fallback)
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import torch

from gradproof.adapters.base import TrainingSubject
from gradproof.adapters.transformers import (
    CausalLMSubject,
    TinyLlamaConfig,
    TinyLlamaLM,
    TrainingLoopPolicy,
)
from gradproof.bisect.localizer import CausalBisector
from gradproof.core.determinism import deterministic_context
from gradproof.core.models import (
    BenchCaseResult,
    BenchSummary,
    BisectResult,
    ProbeStatus,
    RootCause,
)
from gradproof.probes.base import MetamorphicProbe, VerificationRunner
from gradproof.probes.checkpoint import CheckpointParityProbe
from gradproof.probes.grad_accum import GradAccumEquivalenceProbe
from gradproof.probes.hygiene import AutogradHygieneProbe, KvCacheParityProbe
from gradproof.probes.packing import PackingLeakageProbe
from gradproof.probes.padding import PaddingAndShiftProbe


def default_probes() -> list[MetamorphicProbe]:
    """Return the full standard suite of 6 metamorphic correctness probes."""
    return [
        PackingLeakageProbe(),
        GradAccumEquivalenceProbe(),
        PaddingAndShiftProbe(),
        AutogradHygieneProbe(),
        KvCacheParityProbe(),
        CheckpointParityProbe(),
    ]


@dataclass(frozen=True)
class ZooCase:
    case_id: str
    category: str
    expected_bug: bool
    expected_root_causes: tuple[RootCause, ...]
    upstream_reference: str
    build_subject: Callable[[], TrainingSubject]


def _make_subject(
    name: str,
    *,
    cfg: TinyLlamaConfig | None = None,
    policy: TrainingLoopPolicy | None = None,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    seed: int = 42,
) -> CausalLMSubject:
    resolved_cfg = cfg or TinyLlamaConfig()
    return CausalLMSubject(
        name=name,
        model_factory=lambda: TinyLlamaLM(resolved_cfg),
        vocab_size=resolved_cfg.vocab_size,
        pad_token_id=resolved_cfg.pad_token_id,
        device=device,
        dtype=dtype,
        policy=policy or TrainingLoopPolicy(),
        seed=seed,
    )


def build_zoo_cases() -> list[ZooCase]:
    """Build the complete 24-case GradProofBench corpus (16 real bugs + 8 clean controls)."""
    mps_dev = "mps" if torch.backends.mps.is_available() else "cpu"
    return [
        # --- 16 SILENT REAL-WORLD TRAINING BUGS ---
        ZooCase(
            case_id="bug_hf_varlen_grad_accum",
            category="grad_accum",
            expected_bug=True,
            expected_root_causes=(RootCause.GRAD_ACCUM_TOKEN_WEIGHTING,),
            upstream_reference="HuggingFace/TRL Oct 2024 gradient accumulation mean-of-means bug",
            build_subject=lambda: _make_subject(
                "bug_hf_varlen_grad_accum",
                policy=TrainingLoopPolicy(grad_accum_mode="naive_mean"),
            ),
        ),
        ZooCase(
            case_id="bug_accum_per_microbatch_clip",
            category="grad_accum",
            expected_bug=True,
            expected_root_causes=(RootCause.GRAD_ACCUM_CLIP_TIMING,),
            upstream_reference="Per-microbatch clip_grad_norm_ inside accumulation loop",
            build_subject=lambda: _make_subject(
                "bug_accum_per_microbatch_clip",
                policy=TrainingLoopPolicy(clip_per_microbatch=True),
            ),
        ),
        ZooCase(
            case_id="bug_accum_scheduler_multi_step",
            category="grad_accum",
            expected_bug=True,
            expected_root_causes=(RootCause.GRAD_ACCUM_SCHEDULER_STEP,),
            upstream_reference="LR scheduler stepped per microbatch instead of per optimizer step",
            build_subject=lambda: _make_subject(
                "bug_accum_scheduler_multi_step",
                policy=TrainingLoopPolicy(step_scheduler_per_microbatch=True),
            ),
        ),
        ZooCase(
            case_id="bug_packing_cross_doc_attn",
            category="packing",
            expected_bug=True,
            expected_root_causes=(RootCause.CROSS_DOC_ATTENTION_MASK,),
            upstream_reference="FlashAttention/packing cross-document causal attention leakage",
            build_subject=lambda: _make_subject(
                "bug_packing_cross_doc_attn",
                cfg=TinyLlamaConfig(ignore_doc_mask=True),
            ),
        ),
        ZooCase(
            case_id="bug_packing_rope_pos_not_reset",
            category="packing",
            expected_bug=True,
            expected_root_causes=(RootCause.ROPE_POSITION_NOT_RESET,),
            upstream_reference="Packed sequence position_ids monotonic instead of reset per doc",
            build_subject=lambda: _make_subject(
                "bug_packing_rope_pos_not_reset",
                policy=TrainingLoopPolicy(reset_packed_position_ids=False),
            ),
        ),
        ZooCase(
            case_id="bug_packing_cross_doc_label_shift",
            category="packing",
            expected_bug=True,
            expected_root_causes=(RootCause.CROSS_DOC_LABEL_SHIFT,),
            upstream_reference="Unmasked cross-document boundary token in packed next-token loss",
            build_subject=lambda: _make_subject(
                "bug_packing_cross_doc_label_shift",
                policy=TrainingLoopPolicy(mask_cross_doc_labels=False),
            ),
        ),
        ZooCase(
            case_id="bug_pad_loss_contamination",
            category="padding",
            expected_bug=True,
            expected_root_causes=(RootCause.PADDING_LOSS_CONTAMINATION,),
            upstream_reference="Pad tokens not masked with ignore_index=-100 in cross-entropy",
            build_subject=lambda: _make_subject(
                "bug_pad_loss_contamination",
                policy=TrainingLoopPolicy(mask_pad_in_loss=False),
            ),
        ),
        ZooCase(
            case_id="bug_pad_attention_leak",
            category="padding",
            expected_bug=True,
            expected_root_causes=(RootCause.PADDING_ATTENTION_LEAK,),
            upstream_reference="attention_mask ignored during causal attention key masking",
            build_subject=lambda: _make_subject(
                "bug_pad_attention_leak",
                cfg=TinyLlamaConfig(ignore_pad_mask=True),
            ),
        ),
        ZooCase(
            case_id="bug_label_shift_off_by_one",
            category="padding",
            expected_bug=True,
            expected_root_causes=(RootCause.LABEL_SHIFT_OFF_BY_ONE,),
            upstream_reference="Missing logits[:, :-1] / labels[:, 1:] shift in causal LM loss",
            build_subject=lambda: _make_subject(
                "bug_label_shift_off_by_one",
                policy=TrainingLoopPolicy(shift_causal_labels=False),
            ),
        ),
        ZooCase(
            case_id="bug_disconnected_trainable_param",
            category="hygiene",
            expected_bug=True,
            expected_root_causes=(RootCause.DISCONNECTED_PARAMETER,),
            upstream_reference="Trainable nn.Parameter silently omitted from forward computation graph",
            build_subject=lambda: _make_subject(
                "bug_disconnected_trainable_param",
                cfg=TinyLlamaConfig(add_disconnected_param=True),
            ),
        ),
        ZooCase(
            case_id="bug_nan_gradient",
            category="hygiene",
            expected_bug=True,
            expected_root_causes=(RootCause.NAN_OR_INF_GRADIENT,),
            upstream_reference="Silent NaN gradient before optimizer update",
            build_subject=lambda: _make_subject(
                "bug_nan_gradient",
                policy=TrainingLoopPolicy(inject_nan_grad=True),
            ),
        ),
        ZooCase(
            case_id="bug_weight_decay_on_norm_bias",
            category="hygiene",
            expected_bug=True,
            expected_root_causes=(RootCause.WEIGHT_DECAY_ON_NORM_OR_BIAS,),
            upstream_reference="Uniform AdamW weight decay erroneously shrinking 1D RMSNorm weights",
            build_subject=lambda: _make_subject(
                "bug_weight_decay_on_norm_bias",
                policy=TrainingLoopPolicy(exclude_norm_and_bias_from_wd=False),
            ),
        ),
        ZooCase(
            case_id="bug_kv_cache_rope_offset",
            category="kv_cache",
            expected_bug=True,
            expected_root_causes=(RootCause.KV_CACHE_DRIFT,),
            upstream_reference="Off-by-one RoPE position_ids offset during incremental KV-cache decode",
            build_subject=lambda: _make_subject(
                "bug_kv_cache_rope_offset",
                cfg=TinyLlamaConfig(buggy_kv_cache_pos_offset=1),
            ),
        ),
        ZooCase(
            case_id="bug_ckpt_dropped_optimizer_state",
            category="checkpoint",
            expected_bug=True,
            expected_root_causes=(RootCause.CHECKPOINT_OPTIMIZER_STATE_DRIFT,),
            upstream_reference="AdamW exp_avg/exp_avg_sq moments omitted from checkpoint restore",
            build_subject=lambda: _make_subject(
                "bug_ckpt_dropped_optimizer_state",
                policy=TrainingLoopPolicy(save_optimizer_state=False),
            ),
        ),
        ZooCase(
            case_id="bug_ckpt_dropped_scheduler_state",
            category="checkpoint",
            expected_bug=True,
            expected_root_causes=(RootCause.CHECKPOINT_SCHEDULER_DRIFT,),
            upstream_reference="LR scheduler state_dict omitted from checkpoint restore",
            build_subject=lambda: _make_subject(
                "bug_ckpt_dropped_scheduler_state",
                policy=TrainingLoopPolicy(save_scheduler_state=False),
            ),
        ),
        ZooCase(
            case_id="bug_ckpt_dropped_rng_state",
            category="checkpoint",
            expected_bug=True,
            expected_root_causes=(RootCause.CHECKPOINT_RNG_DRIFT,),
            upstream_reference="Dropout RNG stream not restored across checkpoint resume",
            build_subject=lambda: _make_subject(
                "bug_ckpt_dropped_rng_state",
                cfg=TinyLlamaConfig(dropout_p=0.15),
                policy=TrainingLoopPolicy(save_rng_state=False),
            ),
        ),
        # --- 8 CLEAN UNMODIFIED REFERENCE PIPELINES (MUST PRODUCE 0.0% FALSE POSITIVES!) ---
        ZooCase(
            case_id="clean_tinyllama_fp32",
            category="clean",
            expected_bug=False,
            expected_root_causes=(),
            upstream_reference="Reference 4-layer TinyLlama (FP32, RoPE, RMSNorm, SwiGLU)",
            build_subject=lambda: _make_subject("clean_tinyllama_fp32"),
        ),
        ZooCase(
            case_id="clean_tinyllama_deep_8layer",
            category="clean",
            expected_bug=False,
            expected_root_causes=(),
            upstream_reference="Reference 8-layer TinyLlama deep stack",
            build_subject=lambda: _make_subject(
                "clean_tinyllama_deep_8layer",
                cfg=TinyLlamaConfig(n_layers=8, d_model=32, n_heads=4, hidden_dim=64),
            ),
        ),
        ZooCase(
            case_id="clean_tinyllama_lora_frozen",
            category="clean",
            expected_bug=False,
            expected_root_causes=(),
            upstream_reference="Reference LoRA fine-tuning (frozen base + trainable adapters)",
            build_subject=lambda: _make_subject(
                "clean_tinyllama_lora_frozen",
                cfg=TinyLlamaConfig(lora_freeze_base=True),
            ),
        ),
        ZooCase(
            case_id="clean_tinyllama_dropout_ckpt",
            category="clean",
            expected_bug=False,
            expected_root_causes=(),
            upstream_reference="Reference Transformer with dropout=0.15 + full RNG checkpointing",
            build_subject=lambda: _make_subject(
                "clean_tinyllama_dropout_ckpt",
                cfg=TinyLlamaConfig(dropout_p=0.15),
            ),
        ),
        ZooCase(
            case_id="clean_tinyllama_large_vocab",
            category="clean",
            expected_bug=False,
            expected_root_causes=(),
            upstream_reference="Reference wider Transformer (vocab=512, d_model=48, heads=6)",
            build_subject=lambda: _make_subject(
                "clean_tinyllama_large_vocab",
                cfg=TinyLlamaConfig(vocab_size=512, d_model=48, n_heads=6, hidden_dim=96),
            ),
        ),
        ZooCase(
            case_id="clean_tinyllama_zero_wd",
            category="clean",
            expected_bug=False,
            expected_root_causes=(),
            upstream_reference="Reference Transformer with weight_decay=0.0",
            build_subject=lambda: _make_subject(
                "clean_tinyllama_zero_wd",
                policy=TrainingLoopPolicy(weight_decay=0.0),
            ),
        ),
        ZooCase(
            case_id="clean_tinyllama_high_lr",
            category="clean",
            expected_bug=False,
            expected_root_causes=(),
            upstream_reference="Reference Transformer with aggressive lr=5e-3",
            build_subject=lambda: _make_subject(
                "clean_tinyllama_high_lr",
                policy=TrainingLoopPolicy(lr=5e-3),
            ),
        ),
        ZooCase(
            case_id="clean_tinyllama_device_native",
            category="clean",
            expected_bug=False,
            expected_root_causes=(),
            upstream_reference=f"Reference Transformer running natively on {mps_dev.upper()}",
            build_subject=lambda: _make_subject(
                "clean_tinyllama_device_native",
                device=mps_dev,
            ),
        ),
    ]


ZOO_CASES_BY_ID: dict[str, ZooCase] = {c.case_id: c for c in build_zoo_cases()}


def run_benchmark_suite(*, seed: int = 42) -> BenchSummary:
    """Execute the 24-case GradProofBench suite with STRICT exact root-cause set scoring."""
    t0 = time.perf_counter()
    runner = VerificationRunner(default_probes())
    results: list[BenchCaseResult] = []

    tp = fn = tn = fp = 0
    exact_rc_matches = 0
    bug_total = 0
    total_unexpected = 0

    for case in build_zoo_cases():
        ct0 = time.perf_counter()
        subject = case.build_subject()
        rep = runner.run(subject, seed=seed)
        detected_set: set[RootCause] = {
            f.root_cause
            for f in rep.findings
            if f.status == ProbeStatus.FAIL and f.root_cause != RootCause.NONE
        }
        expected_set: set[RootCause] = set(case.expected_root_causes)
        unexpected: list[RootCause] = sorted(detected_set - expected_set, key=lambda r: r.value)
        total_unexpected += len(unexpected)
        detected_bug = not rep.passed
        exact_match = (detected_set == expected_set) and (detected_bug == case.expected_bug)

        if case.expected_bug:
            bug_total += 1
            if detected_bug:
                tp += 1
            else:
                fn += 1
            if exact_match:
                exact_rc_matches += 1
        else:
            if detected_bug:
                fp += 1
            else:
                tn += 1

        results.append(
            BenchCaseResult(
                case_id=case.case_id,
                category=case.category,
                expected_bug=case.expected_bug,
                expected_root_causes=list(case.expected_root_causes),
                detected_bug=detected_bug,
                detected_root_causes=sorted(detected_set, key=lambda r: r.value),
                unexpected_root_causes=unexpected,
                exact_match=exact_match,
                duration_ms=round((time.perf_counter() - ct0) * 1000.0, 2),
                upstream_reference=case.upstream_reference,
            )
        )

    clean_total = len(results) - bug_total
    return BenchSummary(
        total_cases=len(results),
        bug_cases=bug_total,
        clean_cases=clean_total,
        true_positives=tp,
        false_negatives=fn,
        true_negatives=tn,
        false_positives=fp,
        recall=round(tp / bug_total, 4) if bug_total else 1.0,
        false_positive_rate=round(fp / clean_total, 4) if clean_total else 0.0,
        exact_root_cause_accuracy=round(exact_rc_matches / bug_total, 4) if bug_total else 1.0,
        total_unexpected_diagnoses=total_unexpected,
        total_duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        cases=results,
    )


def run_bisect_case(case_name: str = "layer5_attn_scale", *, seed: int = 42) -> BisectResult:
    """Run one of the built-in 8-layer Transformer causal bisection scenarios."""
    with deterministic_context(seed):
        base_cfg = TinyLlamaConfig(n_layers=8, d_model=32, n_heads=4, hidden_dim=64, vocab_size=128)
        ref_model = TinyLlamaLM(base_cfg).to(dtype=torch.float64)
        init_sd = {k: v.detach().clone() for k, v in ref_model.state_dict().items()}

        if case_name == "layer5_attn_scale":
            tgt_cfg = TinyLlamaConfig(
                n_layers=8,
                d_model=32,
                n_heads=4,
                hidden_dim=64,
                vocab_size=128,
                buggy_layer_idx=5,
                buggy_layer_scale=0.125,
            )
            tgt_model = TinyLlamaLM(tgt_cfg).to(dtype=torch.float32)
            tgt_model.load_state_dict({k: v.to(dtype=torch.float32) for k, v in init_sd.items()})
            tgt_label = "target(fp32, buggy_scale@layers.5)"
        elif case_name == "layer2_bf16_attn":
            tgt_cfg = TinyLlamaConfig(
                n_layers=8,
                d_model=32,
                n_heads=4,
                hidden_dim=64,
                vocab_size=128,
                buggy_layer_idx=2,
                buggy_layer_scale=1.0,
            )
            # Cast model parameters to genuine torch.bfloat16 BEFORE loading state_dict!
            tgt_model = TinyLlamaLM(tgt_cfg).to(dtype=torch.bfloat16)
            tgt_model.load_state_dict({k: v.to(dtype=torch.bfloat16) for k, v in init_sd.items()})
            assert all(p.dtype == torch.bfloat16 for p in tgt_model.parameters())
            tgt_label = "target(bf16, unscaled_attn@layers.2)"
        elif case_name == "multi_fault_layers_1_and_6":
            tgt_cfg = TinyLlamaConfig(
                n_layers=8, d_model=32, n_heads=4, hidden_dim=64, vocab_size=128
            )
            tgt_model = TinyLlamaLM(tgt_cfg).to(dtype=torch.float32)
            tgt_model.load_state_dict({k: v.to(dtype=torch.float32) for k, v in init_sd.items()})
            tgt_model.layers[1].attn.buggy_scale = 0.05  # type: ignore[union-attr]
            tgt_model.layers[6].attn.buggy_scale = 0.05  # type: ignore[union-attr]
            tgt_label = "target(fp32, dual_fault@layers.1+layers.6)"
        else:
            raise ValueError(
                f"Unknown bisect case {case_name!r}. Choose from: "
                "layer5_attn_scale, layer2_bf16_attn, multi_fault_layers_1_and_6"
            )

        g = torch.Generator(device="cpu").manual_seed(seed + 7)
        input_ids = torch.randint(2, base_cfg.vocab_size, (2, 12), generator=g)

        bisector = CausalBisector()
        return bisector.bisect(
            ref_model,
            tgt_model,
            run_ref=lambda m: m(input_ids=input_ids),
            run_tgt=lambda m: m(input_ids=input_ids),
            reference_label="reference(fp64, clean 8-layer TinyLlama)",
            target_label=tgt_label,
        )
