"""Zero-CDN standalone dark-mode HTML Layer Divergence Heatmap & Verification Report."""

from __future__ import annotations

import html
from pathlib import Path

from gradproof.core.models import BisectResult, VerificationReport


def write_bisect_html_heatmap(result: BisectResult, output_path: str | Path) -> Path:
    """Write a self-contained dark-mode HTML causal layer divergence heatmap (never fabricates unmeasured data)."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    culprit_set = set(result.culprit_modules)

    rows_html = []
    max_rel = max((a.direct_output_rel_l2 for a in result.attributions), default=1e-9) or 1e-9
    for a in result.attributions:
        is_culprit = a.module_name in culprit_set
        bar_w = min(100.0, max(2.0, 100.0 * (a.direct_output_rel_l2 / max_rel)))
        color = (
            "#ef4444"
            if is_culprit
            else (
                "#eab308"
                if (a.kl_reduction_pct is not None and a.kl_reduction_pct > 20)
                else "#38bdf8"
            )
        )
        badge = '<span class="badge">CULPRIT</span>' if is_culprit else ""
        patched_kl_str = (
            "Not evaluated" if a.patched_final_kl is None else f"{a.patched_final_kl:.3e}"
        )
        red_str = (
            "Not evaluated"
            if a.kl_reduction_pct is None
            else f"<strong>-{a.kl_reduction_pct:.1f}%</strong>"
        )
        local_str = "—" if a.local_aligned_rel_l2 is None else f"{a.local_aligned_rel_l2:.3e}"
        rows_html.append(
            f"<tr>"
            f"<td><code>{html.escape(a.module_name)}</code> {badge}</td>"
            f"<td>{html.escape(a.module_type)}</td>"
            f"<td>{a.direct_output_max_abs:.3e}</td>"
            f"<td><div class='bar-bg'><div class='bar' style='width:{bar_w:.1f}%;background:{color}'></div></div> {a.direct_output_rel_l2:.3e}</td>"
            f"<td>{local_str}</td>"
            f"<td>{patched_kl_str}</td>"
            f"<td>{red_str}</td>"
            f"</tr>"
        )

    flip_str = (
        "N/A" if result.baseline_top1_flip_rate is None else f"{result.baseline_top1_flip_rate:.1%}"
    )
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>gradproof Causal Divergence Heatmap</title>
<style>
  body {{ margin:0; background:#090d16; color:#e2e8f0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,monospace; padding:24px; }}
  .wrap {{ max-width:1160px; margin:0 auto; }}
  .card {{ background:#111827; border:1px solid #1f2937; border-radius:10px; padding:18px; margin-bottom:16px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ text-align:left; padding:10px 8px; border-bottom:1px solid #1f2937; }}
  th {{ color:#38bdf8; text-transform:uppercase; font-size:11px; }}
  .bar-bg {{ display:inline-block; width:110px; height:8px; background:#1f2937; border-radius:4px; vertical-align:middle; margin-right:8px; }}
  .bar {{ height:8px; border-radius:4px; }}
  .badge {{ background:#ef4444; color:#fff; font-size:10px; padding:2px 6px; border-radius:4px; margin-left:6px; font-weight:700; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <h1 style="margin:0 0 8px;font-size:20px">gradproof — Causal Layer Divergence Heatmap</h1>
    <div>Ref: <code>{html.escape(result.reference_label)}</code> vs Target: <code>{html.escape(result.target_label)}</code></div>
    <div style="margin-top:6px;color:#94a3b8">
      Strategy: <strong>{html.escape(result.strategy_used)}</strong> ({result.passes_executed} total forwards) ·
      Baseline KL: <strong>{result.baseline_kl:.4e}</strong> ·
      Top-1 Flip Rate: <strong>{flip_str}</strong> ·
      Culprit(s): <strong style="color:#ef4444">{html.escape(", ".join(result.culprit_modules) or "unresolved")}</strong>
    </div>
  </div>
  <div class="card">
    <table>
      <thead>
        <tr><th>Module</th><th>Type</th><th>Direct max_abs</th><th>Direct rel_L2</th><th>Local Aligned rel_L2</th><th>Patched Final KL</th><th>KL Drop</th></tr>
      </thead>
      <tbody>{"".join(rows_html)}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""
    dest.write_text(doc, encoding="utf-8")
    return dest


def write_verification_html_report(report: VerificationReport, output_path: str | Path) -> Path:
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in report.findings:
        color = "#22c55e" if f.passed else "#ef4444"
        rows.append(
            f"<tr><td style='color:{color};font-weight:700'>{html.escape(f.status.value.upper())}</td>"
            f"<td><code>{html.escape(f.probe_id)}</code></td>"
            f"<td>{html.escape(f.root_cause.value)}</td>"
            f"<td>{html.escape(f.summary)}</td></tr>"
        )
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>gradproof — {html.escape(report.subject_name)}</title>
<style>body{{background:#090d16;color:#e2e8f0;font-family:monospace;padding:24px;}} table{{width:100%;border-collapse:collapse;}} th,td{{padding:10px;border-bottom:1px solid #1f2937;text-align:left;}}</style>
</head>
<body>
<h1>gradproof Report — {html.escape(report.subject_name)} ({"PASS" if report.passed else "FAIL"})</h1>
<p>{report.passed_count} passed · {report.failed_count} failed · {report.skipped_count} skipped · {report.total_duration_ms:.1f} ms ({html.escape(report.device)} / {html.escape(report.dtype)})</p>
<table><thead><tr><th>Status</th><th>Probe</th><th>Root Cause</th><th>Summary</th></tr></thead><tbody>{"".join(rows)}</tbody></table>
</body></html>
"""
    dest.write_text(doc, encoding="utf-8")
    return dest
