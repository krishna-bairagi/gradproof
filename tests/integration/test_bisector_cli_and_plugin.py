"""Integration tests for causal bisector, local-aligned fallback, standalone reproducer, CLI, SARIF, HTML, and pytest plugin."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from gradproof import (
    CausalLMSubject,
    TinyLlamaConfig,
    TinyLlamaLM,
    TrainingLoopPolicy,
    assert_gradproof_clean,
    run_bisect_case,
    write_standalone_reproducer,
)
from gradproof.cli import app
from gradproof.demo import run_demo
from gradproof.probes.base import VerificationRunner

runner = CliRunner()


def test_causal_bisector_single_fault_o_log_l_bf16_and_multi_fault_local_aligned(
    tmp_path: Path,
) -> None:
    # 1. Single fault hidden in layer 5 of an 8-layer Transformer -> O(log L) binary search
    res1 = run_bisect_case("layer5_attn_scale", seed=42)
    assert res1.diverged is True
    assert res1.strategy_used == "binary_search"
    assert res1.culprit_modules == ["layers.5"]
    assert res1.pass_breakdown["binary_search"] <= 6
    assert len(res1.culprit_aten_ops) > 0

    # Standalone Torch-only reproducer script runs cleanly without gradproof!
    repro_path = write_standalone_reproducer(res1, tmp_path, case_hint="layer5_attn_scale", seed=42)
    assert repro_path.exists()
    proc = subprocess.run(
        [sys.executable, str(repro_path)], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr

    # 2. Genuine BF16 unscaled attention fault at layers.2
    res2 = run_bisect_case("layer2_bf16_attn", seed=42)
    assert res2.diverged is True
    assert "layers.2" in res2.culprit_modules

    # 3. Dual simultaneous faults in layers.1 AND layers.6 -> Local Input-Aligned fallback!
    res3 = run_bisect_case("multi_fault_layers_1_and_6", seed=42)
    assert res3.diverged is True
    assert res3.strategy_used == "local_aligned_fallback"
    assert set(res3.culprit_modules) == {"layers.1", "layers.6"}


def test_cli_demo_check_bisect_sarif_and_html_heatmap(tmp_path: Path) -> None:
    broken_rep, clean_rep, bisect_res = run_demo()
    assert broken_rep.passed is False
    assert broken_rep.failed_count == 2
    assert clean_rep.passed is True
    assert bisect_res.culprit_modules == ["layers.5"]

    sarif_file = tmp_path / "gradproof.sarif"
    html_file = tmp_path / "check.html"
    res_fail = runner.invoke(
        app,
        [
            "check",
            "bug_hf_varlen_grad_accum",
            "--sarif",
            str(sarif_file),
            "--html",
            str(html_file),
            "--json",
        ],
    )
    assert res_fail.exit_code == 1
    sarif = json.loads(sarif_file.read_text(encoding="utf-8"))
    assert sarif["version"] == "2.1.0"
    assert len(sarif["runs"][0]["results"]) == 1
    assert html_file.exists()

    res_pass = runner.invoke(app, ["check", "clean_tinyllama_fp32", "--json"])
    assert res_pass.exit_code == 0
    parsed = json.loads(res_pass.stdout)
    assert parsed["passed"] is True

    heatmap_file = tmp_path / "heatmap.html"
    res_bis = runner.invoke(
        app,
        [
            "bisect",
            "layer5_attn_scale",
            "--html",
            str(heatmap_file),
            "--repro-dir",
            str(tmp_path),
            "--json",
        ],
    )
    assert res_bis.exit_code == 0
    assert heatmap_file.exists()
    html_text = heatmap_file.read_text(encoding="utf-8")
    assert "layers.5" in html_text
    assert "Not evaluated" in html_text


def test_pytest_plugin_fixture_and_assert_helper(gradproof_runner: VerificationRunner) -> None:
    clean = CausalLMSubject(
        name="clean_fixture_test",
        model_factory=lambda: TinyLlamaLM(TinyLlamaConfig()),
    )
    rep = assert_gradproof_clean(clean)
    assert rep.passed is True
    assert gradproof_runner.run(clean).passed is True

    buggy = CausalLMSubject(
        name="buggy_fixture_test",
        model_factory=lambda: TinyLlamaLM(TinyLlamaConfig()),
        policy=TrainingLoopPolicy(grad_accum_mode="naive_mean"),
    )
    with pytest.raises(AssertionError, match="grad_accum_token_weighting"):
        assert_gradproof_clean(buggy)
