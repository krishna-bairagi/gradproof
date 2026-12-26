# Contributing to `gradproof`

Thank you for contributing to `gradproof`!

## Local Setup

```bash
git clone https://github.com/krishna-bairagi/gradproof.git
cd gradproof
uv sync --all-extras
```

## Quality Gates

```bash
uv run ruff format --check src tests
uv run ruff check src tests
uv run mypy src
uv run pytest -v
uv run gradproof bench
```

## High-Value Contributions

1. **Framework Adapters:** Drop-in adapters for Hugging Face `Trainer`, TRL (`SFTTrainer`, `GRPOTrainer`, `DPOTrainer`), Torchtune, and PyTorch Lightning.
2. **New Metamorphic Probes:** Gradient checkpointing (`torch.utils.checkpoint`) equivalence, mixed-precision `GradScaler` overflow recovery, and DPO/GRPO preference-loss invariants.
3. **Real Upstream Bug Cases:** Additional ground-truth broken/fixed cases for `GradProofBench` with zero false positives on clean controls.
