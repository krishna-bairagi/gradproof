"""First-class pytest11 plugin for gradproof (`gradproof_runner` fixture & `--gradproof-seed`)."""

from __future__ import annotations

import pytest

from gradproof.assertions import assert_gradproof_clean
from gradproof.bench.zoo import default_probes
from gradproof.probes.base import VerificationRunner

__all__ = ["assert_gradproof_clean", "gradproof_runner", "pytest_addoption"]


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("gradproof")
    group.addoption(
        "--gradproof-seed",
        action="store",
        type=int,
        default=42,
        help="Deterministic seed used by gradproof_runner fixture (default: 42).",
    )


@pytest.fixture
def gradproof_runner(pytestconfig: pytest.Config) -> VerificationRunner:
    """Pytest fixture providing a configured ``VerificationRunner`` honoring `--gradproof-seed`."""
    seed = int(pytestconfig.getoption("--gradproof-seed"))
    return VerificationRunner(default_probes(), default_seed=seed)
