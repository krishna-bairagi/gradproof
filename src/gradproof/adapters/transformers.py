"""Modern Llama-style reference Transformer (RMSNorm, RoPE, SwiGLU, KV-cache) + CausalLMSubject adapter.

Supports clean verification of BOTH:
  - Any user-supplied PyTorch ``nn.Module`` causal LM wrapped via ``CausalLMSubject``
  - Controlled fault-injection toggles for ``GradProofBench`` (24-case ground-truth bug zoo)
"""

from __future__ import annotations

import copy
import inspect
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from gradproof.adapters.base import BatchSpec, PackedSample, clone_state_dict_cpu
from gradproof.core.determinism import capture_rng_state, deterministic_context, restore_rng_state


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Llama/Qwen/Gemma style)."""

    def __init__(self, dim: int, eps: float = 1e-6, *, buggy_low_prec_eps: bool = False) -> None:
        super().__init__()
        self.eps = eps
        self.buggy_low_prec_eps = buggy_low_prec_eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.buggy_low_prec_eps:
            # Simulates a low-precision norm bug: computing variance without FP32 upcast
            var = (x * x).mean(dim=-1, keepdim=True)
            inv = torch.rsqrt(var + self.eps)
            return x * inv * self.weight
        # Preserve genuine FP64 precision when x.dtype == float64; upcast only half/bf16 to float32!
        compute_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        x_f = x.to(dtype=compute_dtype)
        var = (x_f * x_f).mean(dim=-1, keepdim=True)
        normed = x_f * torch.rsqrt(var + self.eps)
        return normed.to(x.dtype) * self.weight


def _apply_rope(
    x: torch.Tensor, position_ids: torch.Tensor, theta: float = 10000.0
) -> torch.Tensor:
    """Apply Rotary Positional Embeddings to ``x`` of shape ``[B, H, T, D]``."""
    head_dim = x.shape[-1]
    half = head_dim // 2
    # Apple Silicon MPS does not support float64; compute freqs in float32 on MPS, float64 on CPU/CUDA.
    freq_dtype = torch.float32 if x.device.type == "mps" else torch.float64
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, half, device=x.device, dtype=freq_dtype) / float(half))
    )
    # position_ids: [B, T] -> freqs: [B, 1, T, half]
    pos = position_ids.to(dtype=freq_dtype).unsqueeze(1).unsqueeze(-1)
    freqs = pos * inv_freq.view(1, 1, 1, half)
    cos = freqs.cos().to(dtype=x.dtype)
    sin = freqs.sin().to(dtype=x.dtype)
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE, block-diagonal doc packing, and KV cache."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        buggy_scale: float | None = None,
    ) -> None:
        super().__init__()
        if d_model <= 0 or n_heads <= 0 or d_model % n_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be positive and divisible by n_heads ({n_heads})."
            )
        head_dim = d_model // n_heads
        if head_dim % 2 != 0:
            raise ValueError(
                f"RoPE requires even head_dim, got {head_dim} (d_model={d_model}, n_heads={n_heads})."
            )
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.buggy_scale = buggy_scale
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        *,
        position_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, seqlen, _ = x.shape
        q = self.q_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, position_ids)
        k = _apply_rope(k, position_ids)

        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        new_cache = (k, v)

        scale = (
            self.buggy_scale
            if self.buggy_scale is not None
            else (1.0 / math.sqrt(float(self.head_dim)))
        )
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        scores = scores.masked_fill(~attn_mask, float("-inf"))
        # Safe softmax: handle fully-masked pad query rows without producing NaN
        all_masked = (~attn_mask).all(dim=-1, keepdim=True)
        scores = scores.masked_fill(all_masked, 0.0)
        weights = torch.softmax(scores, dim=-1)
        weights = weights.masked_fill(all_masked, 0.0)
        out = torch.matmul(weights, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, self.d_model)
        return self.o_proj(out), new_cache


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network."""

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_up = nn.Linear(d_model, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
        return out


class TransformerBlock(nn.Module):
    """Pre-norm Llama-style Transformer block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        hidden_dim: int,
        *,
        buggy_attn_scale: float | None = None,
        buggy_rmsnorm_eps: bool = False,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model, buggy_low_prec_eps=buggy_rmsnorm_eps)
        self.attn = CausalSelfAttention(d_model, n_heads, buggy_scale=buggy_attn_scale)
        self.norm2 = RMSNorm(d_model, buggy_low_prec_eps=buggy_rmsnorm_eps)
        self.mlp = SwiGLU(d_model, hidden_dim)
        self.dropout = nn.Dropout(p=dropout_p) if dropout_p > 0.0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        *,
        position_ids: torch.Tensor,
        attn_mask: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        attn_out, new_cache = self.attn(
            self.norm1(x), position_ids=position_ids, attn_mask=attn_mask, kv_cache=kv_cache
        )
        h = x + self.dropout(attn_out)
        h = h + self.dropout(self.mlp(self.norm2(h)))
        return h, new_cache


@dataclass
class TinyLlamaConfig:
    vocab_size: int = 128
    d_model: int = 32
    n_heads: int = 4
    n_layers: int = 4
    hidden_dim: int = 64
    pad_token_id: int = 0
    dropout_p: float = 0.0
    # Optional controlled fault-injection switches for GradProofBench & demo
    ignore_doc_mask: bool = False
    ignore_pad_mask: bool = False
    ignore_position_ids: bool = False
    add_disconnected_param: bool = False
    lora_freeze_base: bool = False
    buggy_layer_idx: int | None = None
    buggy_layer_scale: float | None = None
    buggy_rmsnorm_layer_idx: int | None = None
    buggy_kv_cache_pos_offset: int = 0


class TinyLlamaLM(nn.Module):
    """Real decoder-only Transformer (RMSNorm + RoPE + SwiGLU + Packing + KV Cache)."""

    def __init__(self, cfg: TinyLlamaConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    cfg.d_model,
                    cfg.n_heads,
                    cfg.hidden_dim,
                    buggy_attn_scale=(cfg.buggy_layer_scale if cfg.buggy_layer_idx == i else None),
                    buggy_rmsnorm_eps=(cfg.buggy_rmsnorm_layer_idx == i),
                    dropout_p=cfg.dropout_p,
                )
                for i in range(cfg.n_layers)
            ]
        )
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        if cfg.add_disconnected_param:
            # Classic silent bug: trainable parameter registered on module but never used in forward!
            self.unused_aux_proj = nn.Parameter(torch.randn(cfg.d_model, cfg.d_model) * 0.02)

        if cfg.lora_freeze_base:
            for p in self.parameters():
                p.requires_grad = False
            self.lora_a = nn.Parameter(torch.randn(cfg.d_model, 4) * 0.02)
            self.lora_b = nn.Parameter(torch.zeros(4, cfg.vocab_size))

    def _build_attention_mask(
        self,
        bsz: int,
        q_len: int,
        k_len: int,
        device: torch.device,
        attention_mask: torch.Tensor | None,
        doc_ids: torch.Tensor | None,
        past_len: int = 0,
    ) -> torch.Tensor:
        # Standard causal mask [1, 1, q_len, k_len]
        q_pos = torch.arange(past_len, past_len + q_len, device=device).unsqueeze(1)
        k_pos = torch.arange(0, k_len, device=device).unsqueeze(0)
        mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0).expand(bsz, 1, q_len, k_len).clone()

        if doc_ids is not None and not self.cfg.ignore_doc_mask:
            # Block-diagonal document isolation supporting both full-seq [B, T] and cached [B, Q] vs [B, K]
            q_doc = doc_ids[:, -q_len:]
            same_doc = q_doc.unsqueeze(2) == doc_ids.unsqueeze(1)  # [B, q_len, k_len]
            mask = mask & same_doc.unsqueeze(1)

        if attention_mask is not None and not self.cfg.ignore_pad_mask:
            key_valid = attention_mask.to(torch.bool).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, k_len]
            mask = mask & key_valid
        return mask

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        *,
        inputs_embeds: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        if inputs_embeds is not None:
            h = inputs_embeds
            bsz, seqlen, _ = h.shape
            device = h.device
        elif input_ids is not None:
            h = self.embed(input_ids)
            bsz, seqlen = input_ids.shape
            device = input_ids.device
        else:
            raise ValueError("Provide either input_ids or inputs_embeds.")

        past_len = past_key_values[0][0].shape[2] if past_key_values is not None else 0
        if position_ids is None or self.cfg.ignore_position_ids:
            pos = (
                torch.arange(past_len, past_len + seqlen, device=device)
                .unsqueeze(0)
                .expand(bsz, seqlen)
            )
        else:
            pos = position_ids

        attn_mask = self._build_attention_mask(
            bsz, seqlen, past_len + seqlen, device, attention_mask, doc_ids, past_len=past_len
        )

        next_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers):
            layer_past = past_key_values[idx] if past_key_values is not None else None
            h, new_kv = layer(h, position_ids=pos, attn_mask=attn_mask, kv_cache=layer_past)
            next_kvs.append(new_kv)

        h = self.final_norm(h)
        logits: torch.Tensor = self.lm_head(h)
        if self.cfg.lora_freeze_base:
            logits = logits + (h @ self.lora_a) @ self.lora_b

        if use_cache:
            return logits, next_kvs
        return logits


@dataclass
class TrainingLoopPolicy:
    """Training loop knobs (clean defaults; flip individual flags to reproduce real-world bugs)."""

    # Gradient accumulation policies
    grad_accum_mode: str = (
        "token_weighted"  # "token_weighted" (correct) | "naive_mean" (HF Oct 2024 bug!)
    )
    clip_per_microbatch: bool = False  # Bug if True when max_grad_norm is set
    step_scheduler_per_microbatch: bool = False  # Bug if True!
    # Packing policies
    reset_packed_position_ids: bool = True
    mask_cross_doc_labels: bool = True
    # Loss policies
    shift_causal_labels: bool = True
    mask_pad_in_loss: bool = True
    # Optimizer policies
    weight_decay: float = 0.01
    exclude_norm_and_bias_from_wd: bool = True
    lr: float = 1e-3
    # Checkpoint policies
    save_optimizer_state: bool = True
    save_scheduler_state: bool = True
    save_rng_state: bool = True
    # Evaluation / numerical policies
    inject_nan_grad: bool = False


class CausalLMSubject:
    """Zero-rewrite ``TrainingSubject`` adapter for causal language models (including TinyLlamaLM)."""

    def __init__(
        self,
        name: str,
        model_factory: Callable[[], nn.Module],
        *,
        vocab_size: int = 128,
        pad_token_id: int = 0,
        ignore_index: int = -100,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        policy: TrainingLoopPolicy | None = None,
        seed: int = 42,
        supports_packing: bool = True,
        supports_kv_cache: bool = True,
    ) -> None:
        self.name = name
        self._model_factory = model_factory
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id
        self.ignore_index = ignore_index
        self.device = torch.device(device)
        self.dtype = dtype
        self.policy = policy or TrainingLoopPolicy()
        self.seed = seed
        self.supports_packing = supports_packing
        self.supports_kv_cache = supports_kv_cache

        with deterministic_context(seed):
            proto = self._model_factory()
            self._init_state_cpu = clone_state_dict_cpu(proto)

    def build_model(
        self, *, dtype: torch.dtype | None = None, device: torch.device | None = None
    ) -> nn.Module:
        with deterministic_context(self.seed):
            model = self._model_factory()
        model.load_state_dict(copy.deepcopy(self._init_state_cpu), strict=True)
        target_dev = device or self.device
        target_dt = dtype or self.dtype
        return model.to(device=target_dev, dtype=target_dt)

    def forward_logits(self, model: nn.Module, batch: BatchSpec) -> torch.Tensor:
        sig = inspect.signature(model.forward)
        params = sig.parameters
        accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

        call_kwargs: dict[str, Any] = {}
        if "input_ids" in params or accepts_kwargs:
            call_kwargs["input_ids"] = batch.input_ids
        if ("attention_mask" in params or accepts_kwargs) and batch.attention_mask is not None:
            call_kwargs["attention_mask"] = batch.attention_mask
        if ("position_ids" in params or accepts_kwargs) and batch.position_ids is not None:
            call_kwargs["position_ids"] = batch.position_ids
        if ("doc_ids" in params or accepts_kwargs) and batch.doc_ids is not None:
            call_kwargs["doc_ids"] = batch.doc_ids

        out = model(**call_kwargs) if call_kwargs else model(batch.input_ids)
        if hasattr(out, "logits") and isinstance(out.logits, torch.Tensor):
            return out.logits
        if isinstance(out, tuple):
            out = out[0]
        if not isinstance(out, torch.Tensor):
            raise TypeError(f"Expected Tensor or ModelOutput.logits, got {type(out).__name__}")
        return out

    def compute_loss(
        self,
        model: nn.Module,
        batch: BatchSpec,
        *,
        reduction: str = "mean",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.forward_logits(model, batch)
        labels = batch.labels.clone()
        if not self.policy.mask_pad_in_loss:
            # Simulates forgetting to mask pad tokens with ignore_index=-100
            labels = torch.where(
                batch.input_ids == self.pad_token_id,
                torch.full_like(labels, self.pad_token_id),
                labels,
            )
        if self.policy.shift_causal_labels:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
        else:
            # Classic off-by-one bug: computing causal CE without shifting labels by 1!
            shift_logits = logits.contiguous()
            shift_labels = labels.contiguous()

        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.shape[-1]),
            shift_labels.view(-1),
            ignore_index=self.ignore_index,
            reduction=reduction,
        )
        return loss, logits

    def _valid_token_count(self, batch: BatchSpec) -> int:
        labels = batch.labels
        if not self.policy.mask_pad_in_loss:
            labels = torch.where(
                batch.input_ids == self.pad_token_id,
                torch.full_like(labels, self.pad_token_id),
                labels,
            )
        target = labels[..., 1:] if self.policy.shift_causal_labels else labels
        return int((target != self.ignore_index).sum().item())

    def run_grad_accum_step(
        self,
        model: nn.Module,
        microbatches: list[BatchSpec],
        *,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        max_grad_norm: float | None = None,
    ) -> tuple[float, dict[str, torch.Tensor], int]:
        model.zero_grad(set_to_none=True)
        total_valid_tokens = sum(self._valid_token_count(mb) for mb in microbatches)
        if total_valid_tokens == 0:
            raise ValueError("Microbatches contain zero non-ignored target tokens.")

        total_loss_val = 0.0
        sched_steps = 0
        k = len(microbatches)

        for mb in microbatches:
            if self.policy.grad_accum_mode == "token_weighted":
                loss_sum, _ = self.compute_loss(model, mb, reduction="sum")
                scaled = loss_sum / float(total_valid_tokens)
            elif self.policy.grad_accum_mode == "naive_mean":
                # Famous Oct 2024 HF/TRL bug: averaging per-microbatch mean losses!
                loss_mean, _ = self.compute_loss(model, mb, reduction="mean")
                scaled = loss_mean / float(k)
            else:
                raise ValueError(f"Unknown grad_accum_mode: {self.policy.grad_accum_mode}")

            scaled.backward()  # type: ignore[no-untyped-call]
            total_loss_val += float(scaled.detach().item())

            if self.policy.clip_per_microbatch and max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_grad_norm
                )
            if self.policy.step_scheduler_per_microbatch and scheduler is not None:
                scheduler.step()
                sched_steps += 1

        if self.policy.inject_nan_grad:
            for p in model.parameters():
                if p.requires_grad and p.grad is not None:
                    p.grad.data.view(-1)[0] = float("nan")
                    break

        if not self.policy.clip_per_microbatch and max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_grad_norm
            )

        named_grads = {
            name: p.grad.detach().clone()
            for name, p in model.named_parameters()
            if p.requires_grad and p.grad is not None
        }

        if optimizer is not None:
            optimizer.step()
            if scheduler is not None and not self.policy.step_scheduler_per_microbatch:
                scheduler.step()
                sched_steps += 1

        return total_loss_val, named_grads, sched_steps

    def build_optimizer(self, model: nn.Module) -> torch.optim.Optimizer:
        if not self.policy.exclude_norm_and_bias_from_wd:
            # Classic bug: applying weight decay uniformly to LayerNorm/RMSNorm weights & biases!
            return torch.optim.AdamW(
                [p for p in model.parameters() if p.requires_grad],
                lr=self.policy.lr,
                weight_decay=self.policy.weight_decay,
            )

        decay_params: list[nn.Parameter] = []
        no_decay_params: list[nn.Parameter] = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim < 2 or "bias" in name.lower() or "norm" in name.lower():
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        groups: list[dict[str, Any]] = []
        if decay_params:
            groups.append({"params": decay_params, "weight_decay": self.policy.weight_decay})
        if no_decay_params:
            groups.append({"params": no_decay_params, "weight_decay": 0.0})
        return torch.optim.AdamW(groups, lr=self.policy.lr)

    def build_scheduler(self, optimizer: torch.optim.Optimizer) -> Any | None:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10, eta_min=1e-5)

    def make_packed_sample(self, *, seed: int = 42, len_a: int = 6, len_b: int = 6) -> PackedSample:
        g = torch.Generator(device="cpu").manual_seed(seed)
        seq_a = torch.randint(2, self.vocab_size, (1, len_a), generator=g)
        seq_b = torch.randint(2, self.vocab_size, (1, len_b), generator=g)
        packed_ids = torch.cat([seq_a, seq_b], dim=1)
        packed_labels = packed_ids.clone()
        if self.policy.mask_cross_doc_labels:
            # Token at boundary `len_a` is the first token of Doc B; Doc A's last token MUST NOT predict it!
            packed_labels[:, len_a] = self.ignore_index

        doc_ids = torch.cat(
            [torch.zeros((1, len_a), dtype=torch.long), torch.ones((1, len_b), dtype=torch.long)],
            dim=1,
        )
        if self.policy.reset_packed_position_ids:
            pos_ids = torch.cat(
                [torch.arange(len_a).unsqueeze(0), torch.arange(len_b).unsqueeze(0)], dim=1
            )
        else:
            pos_ids = torch.arange(len_a + len_b).unsqueeze(0)

        packed = BatchSpec(
            input_ids=packed_ids,
            labels=packed_labels,
            attention_mask=torch.ones_like(packed_ids),
            position_ids=pos_ids,
            doc_ids=doc_ids,
        )
        return PackedSample(
            seq_a_ids=seq_a,
            seq_a_labels=seq_a.clone(),
            seq_b_ids=seq_b,
            seq_b_labels=seq_b.clone(),
            packed_batch=packed,
        )

    def make_variable_length_microbatches(self, *, seed: int = 42) -> list[BatchSpec]:
        """Build 2 heterogeneous microbatches: MB0 has 4 real tokens, MB1 has 16 real tokens (4:1 ratio)."""
        g = torch.Generator(device="cpu").manual_seed(seed)
        max_len = 16
        # Microbatch 0: 1 short sequence of length 4 padded to 16 (3 valid shifted labels)
        ids0 = torch.full((1, max_len), self.pad_token_id, dtype=torch.long)
        ids0[:, :4] = torch.randint(2, self.vocab_size, (1, 4), generator=g)
        mask0 = torch.zeros((1, max_len), dtype=torch.long)
        mask0[:, :4] = 1
        lbl0 = ids0.clone()
        lbl0[mask0 == 0] = self.ignore_index

        # Microbatch 1: 1 full sequence of length 16 (15 valid shifted labels)
        ids1 = torch.randint(2, self.vocab_size, (1, max_len), generator=g)
        mask1 = torch.ones((1, max_len), dtype=torch.long)
        lbl1 = ids1.clone()

        return [
            BatchSpec(input_ids=ids0, labels=lbl0, attention_mask=mask0),
            BatchSpec(input_ids=ids1, labels=lbl1, attention_mask=mask1),
        ]

    def make_padded_batches(self, *, seed: int = 42) -> tuple[BatchSpec, BatchSpec]:
        g = torch.Generator(device="cpu").manual_seed(seed)
        ids_base = torch.randint(2, self.vocab_size, (2, 8), generator=g)
        mask_base = torch.ones_like(ids_base)
        lbl_base = ids_base.clone()
        base = BatchSpec(input_ids=ids_base, labels=lbl_base, attention_mask=mask_base)

        # Extend with 4 right-padding columns (tests pad loss masking) AND left-padding support
        pad_cols = torch.full((2, 4), self.pad_token_id, dtype=torch.long)
        ids_pad = torch.cat([ids_base, pad_cols], dim=1)
        mask_pad = torch.cat([mask_base, torch.zeros((2, 4), dtype=torch.long)], dim=1)
        lbl_pad = torch.cat(
            [lbl_base, torch.full((2, 4), self.ignore_index, dtype=torch.long)], dim=1
        )
        padded = BatchSpec(input_ids=ids_pad, labels=lbl_pad, attention_mask=mask_pad)
        return base, padded

    def save_checkpoint(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any | None,
    ) -> dict[str, Any]:
        ckpt: dict[str, Any] = {"model": copy.deepcopy(model.state_dict())}
        if self.policy.save_optimizer_state:
            ckpt["optimizer"] = copy.deepcopy(optimizer.state_dict())
        if self.policy.save_scheduler_state and scheduler is not None:
            ckpt["scheduler"] = copy.deepcopy(scheduler.state_dict())
        if self.policy.save_rng_state:
            ckpt["rng"] = capture_rng_state()
        return ckpt

    def load_checkpoint(
        self,
        ckpt: dict[str, Any],
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any | None,
    ) -> None:
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt and scheduler is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        if "rng" in ckpt:
            restore_rng_state(ckpt["rng"])

    def forward_kv_cache(self, model: nn.Module, input_ids: torch.Tensor) -> torch.Tensor:
        """Token-by-token autoregressive KV-cache decode returning full ``[B, T, V]`` logits."""
        if not isinstance(model, TinyLlamaLM):
            raise NotImplementedError("KV-cache parity probe requires a cache-capable model.")
        bsz, seqlen = input_ids.shape
        device = input_ids.device
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        step_logits: list[torch.Tensor] = []
        pos_offset = model.cfg.buggy_kv_cache_pos_offset
        for t in range(seqlen):
            tok = input_ids[:, t : t + 1]
            pos = torch.full(
                (bsz, 1), t + (pos_offset if t > 0 else 0), device=device, dtype=torch.long
            )
            out = model(input_ids=tok, position_ids=pos, past_key_values=past_kvs, use_cache=True)
            assert isinstance(out, tuple)
            lg, past_kvs = out
            step_logits.append(lg)
        return torch.cat(step_logits, dim=1)
