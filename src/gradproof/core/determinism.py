"""Deterministic RNG & execution state guard for reproducible PyTorch differential probes."""

from __future__ import annotations

import random
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch


@dataclass
class RngSnapshot:
    """Complete serializable snapshot of Python, NumPy, and PyTorch CPU/CUDA/MPS RNG streams."""

    python_state: tuple[Any, ...]
    numpy_state: dict[str, Any]
    torch_cpu_state: torch.Tensor
    torch_mps_state: torch.Tensor | None = None
    torch_cuda_states: list[torch.Tensor] = field(default_factory=list)


def capture_rng_state() -> RngSnapshot:
    mps_state: torch.Tensor | None = None
    if torch.backends.mps.is_available():
        with suppress(Exception):
            mps_state = torch.mps.get_rng_state().clone()
    cuda_states: list[torch.Tensor] = []
    if torch.cuda.is_available() and torch.cuda.is_initialized():  # type: ignore[no-untyped-call]
        with suppress(Exception):
            cuda_states = [s.clone() for s in torch.cuda.get_rng_state_all()]
    return RngSnapshot(
        python_state=random.getstate(),
        numpy_state=np.random.get_state(legacy=False),
        torch_cpu_state=torch.get_rng_state().clone(),
        torch_mps_state=mps_state,
        torch_cuda_states=cuda_states,
    )


def restore_rng_state(snap: RngSnapshot) -> None:
    random.setstate(snap.python_state)
    np.random.set_state(snap.numpy_state)
    torch.set_rng_state(snap.torch_cpu_state.clone())
    if snap.torch_mps_state is not None and torch.backends.mps.is_available():
        with suppress(Exception):
            torch.mps.set_rng_state(snap.torch_mps_state.clone())
    if snap.torch_cuda_states and torch.cuda.is_available() and torch.cuda.is_initialized():  # type: ignore[no-untyped-call]
        with suppress(Exception):
            torch.cuda.set_rng_state_all([s.clone() for s in snap.torch_cuda_states])


def rng_snapshots_equal(a: RngSnapshot, b: RngSnapshot) -> bool:
    """Directly compare two RNG snapshots across Python, NumPy, Torch CPU, MPS, and CUDA."""
    if a.python_state != b.python_state:
        return False
    if not torch.equal(a.torch_cpu_state, b.torch_cpu_state):
        return False
    if a.numpy_state.get("bit_generator") != b.numpy_state.get("bit_generator"):
        return False
    sa = a.numpy_state.get("state", {})
    sb = b.numpy_state.get("state", {})
    if set(sa.keys()) != set(sb.keys()):
        return False
    for k in sa:
        va, vb = sa[k], sb[k]
        if isinstance(va, np.ndarray) or isinstance(vb, np.ndarray):
            if not np.array_equal(va, vb):
                return False
        elif va != vb:
            return False
    if (a.torch_mps_state is None) != (b.torch_mps_state is None):
        return False
    if (
        a.torch_mps_state is not None
        and b.torch_mps_state is not None
        and not torch.equal(a.torch_mps_state, b.torch_mps_state)
    ):
        return False
    if len(a.torch_cuda_states) != len(b.torch_cuda_states):
        return False
    return all(
        torch.equal(ca, cb) for ca, cb in zip(a.torch_cuda_states, b.torch_cuda_states, strict=True)
    )


def seed_everything(seed: int) -> None:
    """Lock Python, NumPy, PyTorch CPU, MPS, and CUDA RNG seeds (normalizes seed to 32-bit)."""
    norm_seed = int(seed) % (2**32)
    random.seed(norm_seed)
    np.random.seed(norm_seed)
    torch.manual_seed(norm_seed)
    if torch.backends.mps.is_available():
        with suppress(Exception):
            torch.mps.manual_seed(norm_seed)


@contextmanager
def deterministic_context(seed: int = 42, *, warn_only: bool = True) -> Iterator[None]:
    """Run a probe block under locked RNG seeds, restoring caller RNG & deterministic flags on exit."""
    prior_rng = capture_rng_state()
    prior_det = torch.are_deterministic_algorithms_enabled()
    prior_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        seed_everything(seed)
        with suppress(Exception):
            torch.use_deterministic_algorithms(True, warn_only=warn_only)
        yield
    finally:
        with suppress(Exception):
            torch.use_deterministic_algorithms(prior_det, warn_only=prior_warn_only)
        restore_rng_state(prior_rng)
