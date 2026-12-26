# gradproof

**Differential metamorphic correctness & causal divergence localization engine for PyTorch ML training pipelines.**

*Your training loss went down smoothly. Your `pytest` suite passed. Your model was still mathematically wrong.*

[![CI](https://github.com/krishna-bairagi/gradproof/actions/workflows/ci.yml/badge.svg)](https://github.com/krishna-bairagi/gradproof/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)
[![Typed: mypy strict](https://img.shields.io/badge/typing-mypy%20strict-purple.svg)](pyproject.toml)

---

## Why `gradproof` Exists

The most expensive bugs in ML training and LLM post-training **never raise an exception and never produce NaNs**. Instead, loss curves decrease smoothly for hours while optimizing the wrong objective:

- **Variable-length gradient accumulation drift** (e.g. the October 2024 Hugging Face / TRL mean-of-means token-weighting bug where short microbatches get over-weighted vs full-batch training).
- **Sequence packing cross-document leakage** (missing block-diagonal attention mask, unmasked cross-document boundary labels, or non-reset `position_ids`).
- **Padding & label-shift corruption** (left/right padding leaking into attention or cross-entropy loss, or off-by-one causal label shifting).
- **Checkpoint save/resume divergence** (silently dropping AdamW `exp_avg`/`exp_avg_sq` moments, persistent buffers, LR scheduler state, or dropout RNG streams on restart).
- **Autograd & optimizer hygiene bugs** (disconnected `requires_grad=True` parameters, uniform weight decay shrinking 1D RMSNorm/LayerNorm/bias parameters, or KV-cache RoPE offset drift).
- **Precision & kernel divergence** (a subtle BF16/FP16/custom-kernel bug buried in Layer 5 of a deep Transformer).

`gradproof` lets you verify full Transformer architectures on micro-configs (`d_model=32, n_layers=4..8`) **on free CPU CI or Apple Silicon MPS in `< 1 second`** before committing $50k to a GPU cluster.

---

## 30-Second Demo

```bash
pip install gradproof        # or: uv tool install gradproof
gradproof demo
```

Real measured output (CPU, zero API keys, zero GPUs required):

```text
━━━ Act 1: Training loss looks completely healthy on W&B / TensorBoard ━━━
  5-step SFT loss curve: 5.0295 → 4.8338 → 4.6412 → 4.4547 → 4.2764  (smoothly decreasing!)

╭──────────────────────────────────────────────────────────────────────────────╮
│ GRADPROOF VERDICT   FAIL — SILENT TRAINING BUG DETECTED                      │
│ Subject: broken_sft_pipeline  ·  Device: cpu  ·  Dtype: float32  ·  4 passed │
│ / 2 failed  ·  179.3 ms                                                      │
╰──────────────────────────────────────────────────────────────────────────────╯
Status    Probe                      Tolerance      Root Cause
FAIL      packing_isolation          structural     cross_doc_attention_mask
FAIL      grad_accum_equivalence     reassociation  grad_accum_token_weighting
PASS      padding_shift_permutation  structural     none
PASS      autograd_and_optimizer     structural     none
PASS      kv_cache_parity            reassociation  none
PASS      checkpoint_resume_parity   structural     none

━━━ Act 3: O(log L) Causal Bisector on an 8-layer Transformer ━━━
  step 1 (binary_search) layers.4 -> KL=8.143e-05 (-0.0%)   -> culprit strictly after 'layers.4'
  step 2 (binary_search) layers.7 -> KL=2.210e-15 (-100.0%) -> culprit at or before 'layers.7'
  step 3 (binary_search) layers.6 -> KL=2.911e-15 (-100.0%) -> culprit at or before 'layers.6'
  step 4 (binary_search) layers.5 -> KL=3.488e-15 (-100.0%) -> culprit at or before 'layers.5'
  Isolated Culprit Module(s): layers.5
```

---

## Measured Benchmark (`GradProofBench` — 24 Cases)

Measured directly via `uv run gradproof bench` on Apple Silicon (Python 3.12, PyTorch 2.16, CPU + native MPS) across **16 real silent training bug classes** and **8 clean unmodified reference pipelines** (including LoRA frozen-base adapters, dropout + RNG checkpointing, 8-layer stacks, and native Apple Silicon MPS):

| Metric | Measured Result |
|---|---:|
| **Detection Recall** | **100.0%** (16 / 16 silent bugs caught) |
| **False Positive Rate** | **0.0%** (0 / 8 clean pipelines flagged, including LoRA & MPS) |
| **Exact Root-Cause Set Accuracy** | **100.0%** (16 / 16 exact set match) |
| **Unexpected / Spurious Diagnoses** | **0** across all 24 cases |
| **Total Runtime (24 pipelines × 6 probes)** | **8.51 s** (~354 ms/pipeline) |

Reproduce locally:

```bash
uv run gradproof bench
```

---

## Architecture

```mermaid
flowchart LR
    SUBJ["PyTorch Training Subject<br/>(CausalLMSubject / Custom nn.Module / HF ModelOutput)"] --> PROBES["6 Metamorphic Correctness Probes<br/>Packing · GradAccum · Padding/Shift · Hygiene · KVCache · Checkpoint"]
    PROBES --> TOL["Dual-Precision FP64 Discriminator<br/>Per-Param Worst rel_L2 · Strict Primary Budget · Structural Zero"]
    SUBJ --> BISECT["CausalBisector<br/>O(log L) Activation Patching + Local Input-Aligned Fallback"]
    BISECT --> ATEN["TorchDispatchMode ATen Op Tracer<br/>+ Standalone Torch-Only Reproducer Codegen"]
    TOL --> OUT["Rich CLI · pytest11 Plugin · SARIF 2.1.0 · HTML Heatmap"]
    ATEN --> OUT
```

### Key Engineering Design Choices

1. **Dual-Precision FP64 Algebraic Discriminator (Zero Magic Epsilons):**
   - Structural relations (cross-document autograd VJP sensitivity $\|\partial (v \cdot \text{logits}_B)/\partial e_A\|_F$, RNG snapshot equality, checkpoint buffer/optimizer equality) require exact structural invariants.
   - Floating-point reassociation relations (variable-length accumulation, batch permutation, KV cache) evaluate BOTH primary precision (strictly enforcing caller budgets with per-parameter worst `rel_L2`, so a large layer never hides a small corrupted layer) AND a genuine IEEE-754 `float64` CPU reference twin (`RMSNorm` preserves full FP64 without `.float()` downcasting).
2. **Independent Oracles (Zero Common-Mode Blind Spots):**
   - `GradAccumEquivalenceProbe` compares the subject's accumulation loop against an **independent** full-batch oracle (checking scalar loss, named gradients, mathematically clipped gradients, observed scheduler step count `== 1`, and post-update parameters).
   - `PaddingAndShiftProbe` tests both right-padding AND left-padding attention/loss isolation, and verifies causal next-token loss directly against an independent shifted `cross_entropy(logits[:, :-1], labels[:, 1:])` oracle.
3. **Causal Counterfactual Patching + Local Input-Aligned Fallback:**
   - Single-fault monotone divergences are localized in $O(\log L)$ passes by splicing Reference activations into Target forward hooks.
   - Multi-fault or residual non-monotone divergences automatically fall back to **Local Input-Aligned Attribution** ($\Delta_i = d(f_i^{\text{ref}}(x_{\text{ref}}), f_i^{\text{tgt}}(x_{\text{ref}}))$), proving true local fault ownership without downstream error propagation — and never fabricating measurements for untested modules (`None` / `Not evaluated`).
4. **Truly Standalone Torch-Only Reproducers:**
   - `gradproof bisect ... --repro-dir ./repros` emits a self-contained pure-PyTorch script with **zero `gradproof` imports** so you can paste it straight into a PyTorch/vLLM/TRL GitHub issue.

---

## Quickstart

### 1. CLI Verification, Causal Bisection & CI Reports

```bash
# Run all 6 metamorphic probes on a built-in case or your own `pkg.module:factory`
gradproof check clean_tinyllama_fp32
gradproof check my_project.train_harness:build_subject --sarif gradproof.sarif --html report.html

# Localize a silent divergence across an 8-layer Transformer + emit HTML heatmap & Torch-only reproducer
gradproof bisect layer5_attn_scale --html heatmap.html --repro-dir ./repros
gradproof bisect layer2_bf16_attn --html bf16_heatmap.html
gradproof bisect multi_fault_layers_1_and_6 --html dual_heatmap.html

# Run the full 24-case ground-truth benchmark
gradproof bench
```

### 2. Pytest Plugin & Python API

`gradproof` registers a first-class `pytest11` plugin (`gradproof_runner` fixture + `--gradproof-seed`):

```python
from gradproof import CausalLMSubject, assert_gradproof_clean

def test_my_transformer_training_math() -> None:
    subject = CausalLMSubject(
        name="my_causal_lm",
        model_factory=lambda: build_my_micro_model(),  # Works with Tensor, tuple, or HF .logits!
        vocab_size=256,
    )
    assert_gradproof_clean(subject)
```

---

## Honest Scope & Limitations

1. **Single-device CPU / Apple Silicon MPS verified in v0.1:** Multi-node distributed collectives (`FSDP2`/`TP`/`EP`) and custom CUDA/Triton kernel benchmarks are explicitly out of v0.1 scope until validated on multi-GPU hardware.
2. **Micro-config proxy verification:** `gradproof` is designed to verify your *training math, masking, packing, accumulation, checkpointing, and layer modules* on fast micro-configs (`d_model=32..128`) in CI — not to profile throughput on 70B models.
3. **Standalone reproducer codegen:** Currently supports emitting zero-dependency Torch-only scripts for built-in Transformer architectures; arbitrary user `nn.Module` graphs run full localization and HTML/JSON reporting directly in-process.

---

## Development

```bash
uv sync --all-extras
uv run ruff format --check src tests
uv run ruff check src tests
uv run mypy src
uv run pytest -v
uv run gradproof bench
```

See [docs/DESIGN.md](docs/DESIGN.md) for the mathematical contracts and [CONTRIBUTING.md](CONTRIBUTING.md) to contribute new probes or training-framework adapters.

## License

Apache-2.0 — see [LICENSE](LICENSE).
