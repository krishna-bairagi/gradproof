"""Zero-rewrite Subject protocol & dynamic `module:factory` loader for gradproof."""

from __future__ import annotations

import copy
import importlib
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import torch
import torch.nn as nn


@dataclass
class BatchSpec:
    """Normalized training batch passed into a ``TrainingSubject``."""

    input_ids: torch.Tensor
    labels: torch.Tensor
    attention_mask: torch.Tensor | None = None
    position_ids: torch.Tensor | None = None
    doc_ids: torch.Tensor | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to(self, device: torch.device | str) -> BatchSpec:
        return BatchSpec(
            input_ids=self.input_ids.to(device),
            labels=self.labels.to(device),
            attention_mask=self.attention_mask.to(device)
            if self.attention_mask is not None
            else None,
            position_ids=self.position_ids.to(device) if self.position_ids is not None else None,
            doc_ids=self.doc_ids.to(device) if self.doc_ids is not None else None,
            extra={
                k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in self.extra.items()
            },
        )


@dataclass
class PackedSample:
    """Two independent sequences before and after packing into one contiguous sequence."""

    seq_a_ids: torch.Tensor  # [1, Ta]
    seq_a_labels: torch.Tensor  # [1, Ta]
    seq_b_ids: torch.Tensor  # [1, Tb]
    seq_b_labels: torch.Tensor  # [1, Tb]
    packed_batch: BatchSpec  # [1, Ta + Tb] with doc_ids / position_ids / attention_mask


@runtime_checkable
class TrainingSubject(Protocol):
    """Protocol implemented by any PyTorch training pipeline verified by gradproof."""

    name: str
    device: torch.device
    dtype: torch.dtype
    vocab_size: int
    pad_token_id: int
    ignore_index: int
    supports_packing: bool
    supports_kv_cache: bool

    def build_model(
        self, *, dtype: torch.dtype | None = None, device: torch.device | None = None
    ) -> nn.Module:
        """Instantiate a fresh model initialized from the exact same canonical initial weights."""
        ...

    def forward_logits(self, model: nn.Module, batch: BatchSpec) -> torch.Tensor:
        """Run forward pass and return logits tensor ``[B, T, V]``."""
        ...

    def compute_loss(
        self,
        model: nn.Module,
        batch: BatchSpec,
        *,
        reduction: str = "mean",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(loss, logits)`` for ``batch``."""
        ...

    def run_grad_accum_step(
        self,
        model: nn.Module,
        microbatches: list[BatchSpec],
        *,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        max_grad_norm: float | None = None,
    ) -> tuple[float, dict[str, torch.Tensor], int]:
        """Run gradient accumulation over ``microbatches``.

        Returns ``(total_loss, named_grads, scheduler_steps_taken)``.
        """
        ...

    def build_optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        """Build the training pipeline's optimizer (with its parameter-group weight decay config)."""
        ...

    def build_scheduler(self, optimizer: torch.optim.Optimizer) -> Any | None:
        """Build optional LR scheduler."""
        ...

    def make_packed_sample(self, *, seed: int = 42, len_a: int = 6, len_b: int = 6) -> PackedSample:
        """Build a packed 2-document sample using this pipeline's packing logic."""
        ...

    def make_variable_length_microbatches(self, *, seed: int = 42) -> list[BatchSpec]:
        """Build heterogeneous-length microbatches (e.g., 4 valid tokens vs 24 valid tokens)."""
        ...

    def make_padded_batches(self, *, seed: int = 42) -> tuple[BatchSpec, BatchSpec]:
        """Build a base batch and an identical batch with extra right-padding columns."""
        ...

    def save_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any | None,
    ) -> dict[str, Any]:
        """Serialize checkpoint state dict using this pipeline's checkpointing code."""
        ...

    def load_checkpoint(
        self,
        ckpt: dict[str, Any],
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any | None,
    ) -> None:
        """Restore checkpoint state dict into fresh model/optimizer/scheduler."""
        ...

    def forward_kv_cache(self, model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
        """Optional token-by-token KV-cache forward returning ``[B, T, V]`` logits."""
        ...


def clone_state_dict_cpu(model: nn.Module) -> dict[str, Any]:
    """Deep-copy model state dict onto CPU (safely handling non-tensor extra_state entries)."""
    out: dict[str, Any] = {}
    for k, v in model.state_dict().items():
        if isinstance(v, torch.Tensor):
            out[k] = v.detach().cpu().clone()
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_subject_from_spec(target_spec: str) -> TrainingSubject:
    """Dynamically load a ``TrainingSubject`` from ``module.path:factory_or_object``."""
    if ":" not in target_spec:
        raise ValueError(
            f"Invalid target '{target_spec}'. Use a built-in case name or 'pkg.module:factory'."
        )
    mod_name, attr_name = target_spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    obj: Any = getattr(mod, attr_name)
    subject = obj() if callable(obj) and not isinstance(obj, TrainingSubject) else obj
    if not isinstance(subject, TrainingSubject):
        raise TypeError(
            f"Loaded object '{target_spec}' ({type(subject).__name__}) does not implement TrainingSubject."
        )
    return subject


def deep_copy_batch(batch: BatchSpec) -> BatchSpec:
    return BatchSpec(
        input_ids=batch.input_ids.clone(),
        labels=batch.labels.clone(),
        attention_mask=batch.attention_mask.clone() if batch.attention_mask is not None else None,
        position_ids=batch.position_ids.clone() if batch.position_ids is not None else None,
        doc_ids=batch.doc_ids.clone() if batch.doc_ids is not None else None,
        extra=copy.deepcopy(batch.extra),
    )


CustomLossFn = Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]
