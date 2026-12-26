"""Typer CLI entrypoint for gradproof (binary names: `gradproof` and `gp`)."""

from __future__ import annotations

import json
from typing import Annotated

import typer
from rich.console import Console

from gradproof import __version__
from gradproof.adapters.base import load_subject_from_spec
from gradproof.bench.zoo import (
    ZOO_CASES_BY_ID,
    default_probes,
    run_benchmark_suite,
    run_bisect_case,
)
from gradproof.bisect.repro_gen import write_standalone_reproducer
from gradproof.demo import run_demo
from gradproof.probes.base import VerificationRunner
from gradproof.report.html_report import write_bisect_html_heatmap, write_verification_html_report
from gradproof.report.sarif import write_sarif_report
from gradproof.report.terminal import (
    render_bench_summary,
    render_bisect_result,
    render_verification_report,
)

app = typer.Typer(
    name="gradproof",
    help="Differential metamorphic correctness & causal divergence localization engine for PyTorch training.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


@app.command("demo")
def demo_cmd() -> None:
    """Run a <3s demo catching silent SFT training bugs whose loss still decreases smoothly."""
    run_demo(console)


@app.command("list-probes")
def list_probes_cmd() -> None:
    """List all built-in metamorphic correctness probes."""
    for p in default_probes():
        console.print(f"  [bold cyan]{p.probe_id:<30}[/bold cyan] {p.title}")


@app.command("list-cases")
def list_cases_cmd() -> None:
    """List all 24 GradProofBench zoo cases."""
    for cid, c in ZOO_CASES_BY_ID.items():
        tag = "[red]BUG  [/red]" if c.expected_bug else "[green]CLEAN[/green]"
        console.print(f"  {tag} [bold]{cid:<36}[/bold] {c.upstream_reference}")


@app.command("check")
def check_cmd(
    target: Annotated[
        str,
        typer.Argument(
            help="Built-in zoo case name (e.g. clean_tinyllama_fp32) or 'pkg.mod:factory'."
        ),
    ],
    seed: Annotated[int, typer.Option("--seed", help="Deterministic seed.")] = 42,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
    sarif_out: Annotated[
        str | None, typer.Option("--sarif", help="Write SARIF 2.1.0 report.")
    ] = None,
    html_out: Annotated[
        str | None, typer.Option("--html", help="Write standalone HTML report.")
    ] = None,
) -> None:
    """Verify a PyTorch training pipeline against all metamorphic correctness probes."""
    if target in ZOO_CASES_BY_ID:
        subject = ZOO_CASES_BY_ID[target].build_subject()
    else:
        try:
            subject = load_subject_from_spec(target)
        except Exception as exc:
            raise typer.BadParameter(str(exc), param_hint="TARGET") from exc

    report = VerificationRunner(default_probes()).run(subject, seed=seed)
    if sarif_out:
        write_sarif_report(report, sarif_out)
    if html_out:
        write_verification_html_report(report, html_out)

    if as_json:
        typer.echo(json.dumps(report.model_dump(mode="json"), indent=2))
    else:
        render_verification_report(report, console)

    if not report.passed:
        raise typer.Exit(code=1)


@app.command("bisect")
def bisect_cmd(
    case: Annotated[
        str,
        typer.Argument(
            help="Built-in bisection scenario (layer5_attn_scale, layer2_bf16_attn, multi_fault_layers_1_and_6)."
        ),
    ] = "layer5_attn_scale",
    seed: Annotated[int, typer.Option("--seed", help="Deterministic seed.")] = 42,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
    html_out: Annotated[
        str | None, typer.Option("--html", help="Write dark-mode HTML divergence heatmap.")
    ] = None,
    repro_dir: Annotated[
        str | None,
        typer.Option("--repro-dir", help="Emit standalone Torch-only reproducer .py file."),
    ] = None,
) -> None:
    """Run O(log L) counterfactual activation-patching bisection (with local-aligned fallback)."""
    try:
        res = run_bisect_case(case, seed=seed)
    except ValueError as exc:
        raise typer.BadParameter(str(exc), param_hint="CASE") from exc

    if repro_dir and res.diverged:
        dest = write_standalone_reproducer(res, repro_dir, case_hint=case, seed=seed)
        res.reproducer_path = str(dest)
    if html_out:
        write_bisect_html_heatmap(res, html_out)

    if as_json:
        typer.echo(json.dumps(res.model_dump(mode="json"), indent=2))
    else:
        render_bisect_result(res, console)


@app.command("bench")
def bench_cmd(
    seed: Annotated[int, typer.Option("--seed", help="Deterministic seed.")] = 42,
    as_json: Annotated[bool, typer.Option("--json", help="Emit JSON benchmark summary.")] = False,
) -> None:
    """Run the 24-case GradProofBench suite measuring Recall, FPR, and Exact Root-Cause Set Accuracy."""
    summary = run_benchmark_suite(seed=seed)
    if as_json:
        typer.echo(json.dumps(summary.model_dump(mode="json"), indent=2))
    else:
        render_bench_summary(summary, console)
    if (
        summary.false_positives > 0
        or summary.false_negatives > 0
        or summary.total_unexpected_diagnoses > 0
        or summary.exact_root_cause_accuracy < 1.0
    ):
        raise typer.Exit(code=1)


@app.command("version")
def version_cmd() -> None:
    """Print gradproof version."""
    typer.echo(f"gradproof {__version__}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
