"""Rich terminal renderers for gradproof verification, bisection, and benchmark reports."""

from __future__ import annotations

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from gradproof.core.models import BenchSummary, BisectResult, ProbeStatus, VerificationReport


def render_verification_report(report: VerificationReport, console: Console | None = None) -> None:
    con = console or Console()
    badge = (
        "[bold green]PASS — PROBES VERIFIED[/bold green]"
        if report.passed
        else "[bold red]FAIL — SILENT TRAINING BUG DETECTED[/bold red]"
    )
    border = "green" if report.passed else "red"
    con.print(
        Panel(
            f"[bold]GRADPROOF VERDICT[/bold]   {badge}\n"
            f"Subject: [cyan]{escape(report.subject_name)}[/cyan]  ·  Device: [bold]{escape(report.device)}[/bold]  ·  "
            f"Dtype: [bold]{escape(report.dtype)}[/bold]  ·  "
            f"[green]{report.passed_count} passed[/green] / [red]{report.failed_count} failed[/red] / "
            f"[dim]{report.skipped_count} skipped[/dim]  ·  {report.total_duration_ms:.1f} ms",
            border_style=border,
        )
    )

    table = Table(show_header=True, header_style="bold cyan", box=None, pad_edge=False)
    table.add_column("Status", width=8)
    table.add_column("Probe", style="bold")
    table.add_column("Tolerance", style="dim")
    table.add_column("Root Cause")
    table.add_column("Time", justify="right", style="dim")

    for f in report.findings:
        if f.status == ProbeStatus.PASS:
            st = "[green]PASS[/green]"
        elif f.status == ProbeStatus.SKIP:
            st = "[dim]SKIP[/dim]"
        else:
            st = "[bold red]FAIL[/bold red]"
        rc = "[dim]none[/dim]" if f.passed else f"[bold red]{escape(f.root_cause.value)}[/bold red]"
        table.add_row(
            st, escape(f.probe_id), escape(f.tolerance_class.value), rc, f"{f.duration_ms:.1f}ms"
        )
    con.print(table)

    for f in report.findings:
        if not f.passed:
            con.print(f"\n[bold red]✗ {escape(f.title)} ({escape(f.root_cause.value)})[/bold red]")
            con.print(f"  {escape(f.summary)}")
            for ev in f.evidence:
                con.print(f"  [dim]• {escape(ev)}[/dim]")
            if f.remediation:
                con.print(f"  [yellow]Fix:[/yellow] {escape(f.remediation)}")


def render_bisect_result(res: BisectResult, console: Console | None = None) -> None:
    con = console or Console()
    if not res.diverged:
        con.print(
            Panel(
                f"[bold green]NO DIVERGENCE[/bold green]  KL={res.baseline_kl:.2e}  max_abs={res.baseline_max_abs:.2e}",
                border_style="green",
            )
        )
        return

    flip_str = (
        "N/A (non-finite)"
        if res.baseline_top1_flip_rate is None
        else f"{res.baseline_top1_flip_rate:.1%}"
    )
    con.print(
        Panel(
            f"[bold cyan]GRADPROOF CAUSAL BISECTOR[/bold cyan]  ·  Strategy: [bold]{escape(res.strategy_used)}[/bold] "
            f"({res.passes_executed} total forwards, {res.duration_ms:.1f} ms)\n"
            f"Ref: {escape(res.reference_label)}  vs  Target: {escape(res.target_label)}\n"
            f"Baseline: KL=[bold red]{res.baseline_kl:.4e}[/bold red]  ·  max_abs=[bold red]{res.baseline_max_abs:.4e}[/bold red]  ·  "
            f"Top-1 token flips=[bold red]{flip_str}[/bold red]\n"
            f"Isolated Culprit Module(s): [bold yellow]{escape(', '.join(res.culprit_modules) or 'unresolved')}[/bold yellow]",
            border_style="yellow",
        )
    )
    for st in res.steps:
        red = "N/A" if st.kl_reduction_pct is None else f"-{st.kl_reduction_pct:.1f}%"
        con.print(
            f"  [dim]step {st.step} ({escape(st.phase)})[/dim] [cyan]{escape(st.module_name):<12}[/cyan] -> "
            f"KL={st.patched_kl:.3e} ([green]{red}[/green])  {escape(st.decision)}"
        )
    if res.culprit_aten_ops:
        con.print(
            f"\n  [dim]ATen ops traced in {escape(res.culprit_modules[0])}:[/dim] "
            f"{escape(', '.join(res.culprit_aten_ops[:8]))}"
        )
    if res.reproducer_path:
        con.print(
            f"  [green]Standalone Torch-only reproducer written ->[/green] {escape(res.reproducer_path)}"
        )


def render_bench_summary(summary: BenchSummary, console: Console | None = None) -> None:
    con = console or Console()
    con.print(
        Panel(
            f"[bold]GRADPROOFBENCH ({summary.total_cases} CASES)[/bold]  ·  "
            f"Recall: [bold green]{summary.recall:.1%}[/bold green] ({summary.true_positives}/{summary.bug_cases})  ·  "
            f"FPR: [bold green]{summary.false_positive_rate:.1%}[/bold green] ({summary.false_positives}/{summary.clean_cases})  ·  "
            f"Exact Root-Cause Set Accuracy: [bold cyan]{summary.exact_root_cause_accuracy:.1%}[/bold cyan]  ·  "
            f"Unexpected Diagnoses: [bold]{summary.total_unexpected_diagnoses}[/bold]  ·  "
            f"{summary.total_duration_ms:.0f} ms",
            border_style="cyan",
        )
    )
    table = Table(show_header=True, header_style="bold cyan", box=None, pad_edge=False)
    table.add_column("OK", width=4)
    table.add_column("Case ID", style="bold")
    table.add_column("Expected")
    table.add_column("Detected")
    table.add_column("ms", justify="right", style="dim")

    for c in summary.cases:
        mark = "[green]✓[/green]" if c.exact_match else "[red]✗[/red]"
        exp = (
            ", ".join(r.value for r in c.expected_root_causes)
            if c.expected_bug
            else "[dim]clean[/dim]"
        )
        det = (
            ", ".join(r.value for r in c.detected_root_causes)
            if c.detected_bug
            else "[dim]clean[/dim]"
        )
        table.add_row(mark, escape(c.case_id), exp, det, f"{c.duration_ms:.0f}")
    con.print(table)
