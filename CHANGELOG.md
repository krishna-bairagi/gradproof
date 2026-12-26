# Changelog

All notable changes to `gradproof` are documented here.

## [0.1.0] - 2026-12-26

### Added
- **6 Metamorphic Correctness Probes** (`PackingLeakageProbe` with autograd cross-doc VJP, `GradAccumEquivalenceProbe` with independent full-batch oracle, `PaddingAndShiftProbe` with left/right padding & independent shifted-CE oracle, `AutogradHygieneProbe` with LoRA-safe disconnect & module-owned norm/bias weight-decay audit, `KvCacheParityProbe`, and `CheckpointParityProbe` verifying weights, buffers, optimizer state, scheduler state, and RNG snapshots).
- **Dual-Precision FP64 Discriminator** (`gradproof.core.tolerances`) with strict shape checks, per-parameter worst `rel_L2`, and genuine IEEE-754 double-precision `RMSNorm`.
- **Causal Counterfactual Activation-Patching Bisector** (`gradproof.bisect.localizer`) with $O(\log L)$ binary search, automatic **Local Input-Aligned Attribution** fallback for multi-fault/residual graphs, `TorchDispatchMode` ATen op tracing, honest nullable attribution for unmeasured stages, and **zero-`gradproof` standalone Torch-only reproducer codegen**.
- **24-Case `GradProofBench` Ground-Truth Corpus** (16 real silent training bugs + 8 clean controls including LoRA, dropout+checkpoint, 8-layer, and Apple Silicon MPS) achieving **100.0% recall, 0.0% FPR, and 100.0% exact root-cause set accuracy**.
- **Zero-Pytest-Dependency Core Package + First-Class `pytest11` Plugin**, Rich CLI (`gradproof` / `gp`), SARIF 2.1.0 emitter, and dark-mode zero-CDN HTML Causal Divergence Heatmap.
