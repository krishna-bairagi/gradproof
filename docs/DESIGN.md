# `gradproof` — Architecture & Formal Mathematical Contracts

## 1. Core Thesis

Modern ML training bugs rarely crash with NaNs or exceptions. Instead, **loss decreases smoothly while the training loop optimizes the wrong mathematical objective**:

- **Variable-length gradient accumulation drift** (e.g., the Oct 2024 Hugging Face / TRL mean-of-means token weighting bug): averaging per-microbatch `CrossEntropyLoss(reduction="mean")` gives short sequences disproportionate weight compared to full-batch training.
- **Sequence packing cross-document leakage**: packing independent documents into one sequence without a block-diagonal causal mask, per-document RoPE `position_ids` reset, or cross-boundary label masking (`-100`) leaks gradient & context from Document A into Document B.
- **Padding & label-shift contamination**: pad tokens leaking into loss/attention, or off-by-one causal label shifting.
- **Checkpoint save/resume divergence**: silently dropping AdamW moment buffers (`exp_avg`, `exp_avg_sq`, `step`), LR scheduler state, or RNG state across restarts.
- **Autograd & optimizer hygiene failures**: disconnected `requires_grad=True` parameters (distinct from intentional LoRA frozen weights), weight decay applied to 1D RMSNorm/LayerNorm/bias parameters, or train/eval & KV-cache drift.
- **Precision & kernel divergence**: BF16/FP16/MPS numerical cliffs inside a specific `nn.Module` (e.g., RMSNorm epsilon underflow or unstable softmax).

## 2. Three-Tier Tolerance Model (Zero Magic Epsilons)

`gradproof` never falsely claims `0.00e0` on floating-point reassociation:

1. **`STRUCTURAL` (Exact Zero):** Relations that MUST be mathematically zero in IEEE-754 regardless of order — e.g., cross-document Jacobian sensitivity $\|\partial \text{logits}_B / \partial e_A\|_F = 0$ and pad-token gradient sensitivity $\|\partial \mathcal{L} / \partial e_{\text{pad}}\|_F = 0$.
2. **`REASSOCIATION` (Dual-Precision FP64 Algebraic Discriminator):** Floating-point reassociation (batch splitting, permutation, accumulation) introduces small `1e-5..1e-4` drift in FP32. When FP32 exceeds tight bounds, `gradproof` lifts the micro-probe to a **`float64` CPU twin**:
   - If the error collapses by $\ge 10^4\times$ to $\le 10^{-10}$ in `float64`, the discrepancy is **benign IEEE-754 reassociation** (PASS — zero false positives!).
   - If the error **persists in `float64`** (e.g., `rel_l2 = 0.14` in both FP32 and FP64), it is proven to be a genuine **`ALGEBRAIC_BUG`** (FAIL!).
3. **`STATISTICAL` / Precision-Bounded:** For cross-precision checks (`CPU FP64` vs `BF16` / `MPS`) where dtype rounding is expected up to a derived ULP/relative threshold.

## 3. Causal Counterfactual Activation-Patching Bisector + Delta-Debugging Fallback

Naive layer-by-layer L2 activation diffing drowns engineers in false alarms because benign rounding noise grows monotonically across depth.

Instead, `CausalBisector` executes a **Reference** model (e.g. `FP64` CPU or clean baseline) and a **Target** model (`BF16`, `MPS`, or buggy implementation) on identical inputs:
1. Measures baseline output KL divergence & max abs diff on final logits.
2. **Phase 1 — Counterfactual Activation Patching ($O(\log L)$ when monotone):** At midpoint module $m$, splices Reference's output tensor directly into Target's forward hook and measures the resulting final output divergence.
   - If patching $m$ eliminates $>80\%$ of final divergence, the culprit lies at or before $m$.
   - Otherwise, the culprit lies strictly after $m$.
3. **Phase 2 — Automatic Delta-Debugging (`ddmin`) Fallback:** When residual connections or multiple simultaneous faults break binary-search monotonicity, `CausalBisector` evaluates single-module counterfactual patches (replacing only module $i$'s computation with Reference's input→output) to compute exact per-module causal attribution and isolate every contributing culprit!
4. **Phase 3 — ATen Sub-Op Trace & Standalone Reproducer Codegen:** Runs a `TorchDispatchMode` trace inside the isolated module and emits a self-contained runnable Python reproducer script (`repro_<module>.py`).
