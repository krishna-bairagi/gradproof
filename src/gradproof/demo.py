"""Zero-setup <3s viral CLI demo for gradproof.

Demonstrates the core insight:
    "Your loss went down smoothly — and your training loop was mathematically wrong."
"""

from __future__ import annotations

from rich.console import Console

from gradproof.adapters.transformers import (
    CausalLMSubject,
    TinyLlamaConfig,
    TinyLlamaLM,
    TrainingLoopPolicy,
)
from gradproof.bench.zoo import default_probes, run_bisect_case
from gradproof.core.models import BisectResult, VerificationReport
from gradproof.probes.base import VerificationRunner
from gradproof.report.terminal import render_bisect_result, render_verification_report


def _simulate_healthy_looking_loss_curve(subject: CausalLMSubject, steps: int = 5) -> list[float]:
    model = subject.build_model()
    model.train()
    opt = subject.build_optimizer(model)
    mbs = subject.make_variable_length_microbatches(seed=42)
    losses: list[float] = []
    for _ in range(steps):
        loss_val, _, _ = subject.run_grad_accum_step(model, mbs, optimizer=opt)
        losses.append(round(loss_val, 4))
    return losses


def run_demo(
    console: Console | None = None,
) -> tuple[VerificationReport, VerificationReport, BisectResult]:
    """Run the 3-act gradproof demo: broken loop -> fixed loop -> O(log L) causal bisector."""
    con = console or Console()
    runner = VerificationRunner(default_probes())

    # Act 1: Broken Transformer loop (naive mean-of-means grad accum + missing doc packing mask)
    broken_cfg = TinyLlamaConfig(
        n_layers=4, d_model=32, n_heads=4, hidden_dim=64, ignore_doc_mask=True
    )
    broken_subject = CausalLMSubject(
        name="broken_sft_pipeline",
        model_factory=lambda: TinyLlamaLM(broken_cfg),
        policy=TrainingLoopPolicy(grad_accum_mode="naive_mean"),
    )
    losses = _simulate_healthy_looking_loss_curve(broken_subject, steps=5)
    con.print(
        "\n[bold]━━━ Act 1: Training loss looks completely healthy on W&B / TensorBoard ━━━[/bold]"
    )
    con.print(
        f"  5-step SFT loss curve: [green]{' → '.join(f'{x:.4f}' for x in losses)}[/green]  [dim](smoothly decreasing!)[/dim]\n"
    )

    broken_report = runner.run(broken_subject, seed=42)
    render_verification_report(broken_report, con)

    # Act 2: Fixed pipeline (token-weighted grad accum + block-diagonal doc packing mask)
    con.print("\n[bold]━━━ Act 2: After applying gradproof's 2 mathematical fixes ━━━[/bold]\n")
    clean_cfg = TinyLlamaConfig(n_layers=4, d_model=32, n_heads=4, hidden_dim=64)
    clean_subject = CausalLMSubject(
        name="fixed_sft_pipeline",
        model_factory=lambda: TinyLlamaLM(clean_cfg),
        policy=TrainingLoopPolicy(grad_accum_mode="token_weighted"),
    )
    clean_report = runner.run(clean_subject, seed=42)
    render_verification_report(clean_report, con)

    # Act 3: O(log L) Causal Counterfactual Activation-Patching Bisector on an 8-layer Transformer
    con.print("\n[bold]━━━ Act 3: O(log L) Causal Bisector on an 8-layer Transformer ━━━[/bold]\n")
    bisect_res = run_bisect_case("layer5_attn_scale", seed=42)
    render_bisect_result(bisect_res, con)

    return broken_report, clean_report, bisect_res
