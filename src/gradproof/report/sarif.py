"""SARIF 2.1.0 emitter for GitHub Code Scanning & CI annotations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from gradproof import __version__
from gradproof.core.models import Severity, VerificationReport

_SARIF_LEVEL = {
    Severity.CRITICAL: "error",
    Severity.HIGH: "error",
    Severity.MEDIUM: "warning",
    Severity.INFO: "note",
}


def build_sarif_dict(report: VerificationReport) -> dict[str, Any]:
    rules: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []

    for f in report.findings:
        rules.append(
            {
                "id": f.probe_id,
                "name": f.title,
                "shortDescription": {"text": f.title},
            }
        )
        if not f.passed:
            results.append(
                {
                    "ruleId": f.probe_id,
                    "level": _SARIF_LEVEL.get(f.severity, "error"),
                    "message": {
                        "text": f"[{f.root_cause.value}] {f.summary}"
                        + (f" Remediation: {f.remediation}" if f.remediation else "")
                    },
                    "locations": [
                        {
                            "physicalLocation": {
                                "artifactLocation": {"uri": report.subject_name},
                                "region": {"startLine": 1},
                            }
                        }
                    ],
                }
            )

    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "gradproof",
                        "version": __version__,
                        "informationUri": "https://github.com/krishna-bairagi/gradproof",
                        "rules": rules,
                    }
                },
                "results": results,
            }
        ],
    }


def write_sarif_report(report: VerificationReport, output_path: str | Path) -> Path:
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(build_sarif_dict(report), indent=2), encoding="utf-8")
    return dest
