"""Truly standalone, zero-gradproof-dependency PyTorch reproducer generator.

Emitted scripts import ONLY standard library + PyTorch (``torch``), reproduce the exact
seed/dtype/fault configuration without requiring ``gradproof`` to be installed, and use
explicit ``sys.exit(1)`` checks (so ``python -O`` never strips assertions).
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from gradproof.core.models import BisectResult

_SUPPORTED_CASES: dict[str, dict[str, object]] = {
    "layer5_attn_scale": {
        "target_dtype": "torch.float32",
        "fault_layers": {5: 0.125},
        "rmsnorm_layers": [],
    },
    "layer2_bf16_attn": {
        "target_dtype": "torch.bfloat16",
        "fault_layers": {2: 1.0},
        "rmsnorm_layers": [],
    },
    "multi_fault_layers_1_and_6": {
        "target_dtype": "torch.float32",
        "fault_layers": {1: 0.05, 6: 0.05},
        "rmsnorm_layers": [],
    },
}


def _safe_filename(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_]+", "_", name).strip("_") or "module"


def write_standalone_reproducer(
    result: BisectResult,
    output_dir: str | Path,
    *,
    case_hint: str,
    seed: int = 42,
) -> Path:
    """Emit a 100% standalone Torch-only Python script reproducing a built-in bisection case."""
    if case_hint not in _SUPPORTED_CASES:
        raise ValueError(
            f"Standalone Torch-only reproducer generation is supported for built-in cases "
            f"{sorted(_SUPPORTED_CASES)}, got {case_hint!r}."
        )

    cfg = _SUPPORTED_CASES[case_hint]
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    primary = result.culprit_modules[0] if result.culprit_modules else "unknown"
    tag = hashlib.sha256(f"{case_hint}:{seed}:{primary}".encode()).hexdigest()[:8]
    dest = out_dir / f"repro_{_safe_filename(primary)}_{tag}.py"

    meta = {
        "case": case_hint,
        "seed": seed,
        "reference": result.reference_label,
        "target": result.target_label,
        "culprits": result.culprit_modules,
        "strategy": result.strategy_used,
        "baseline_kl": result.baseline_kl,
        "baseline_max_abs": result.baseline_max_abs,
    }

    script = f'''"""Standalone Torch-only numerical divergence reproducer (zero gradproof dependency)."""

from __future__ import annotations

import math
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

METADATA = {meta!r}
FAULT_LAYERS: dict[int, float] = {cfg["fault_layers"]!r}
TARGET_DTYPE = {cfg["target_dtype"]}
SEED = {int(seed)!r}


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        compute_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        xf = x.to(dtype=compute_dtype)
        return (xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


def apply_rope(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=torch.float64) / float(half)))
    freqs = pos.to(dtype=torch.float64).unsqueeze(1).unsqueeze(-1) * inv_freq.view(1, 1, 1, half)
    cos, sin = freqs.cos().to(x.dtype), freqs.sin().to(x.dtype)
    return torch.cat([x[..., :half] * cos - x[..., half:] * sin, x[..., :half] * sin + x[..., half:] * cos], dim=-1)


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, hidden: int, scale: float | None = None) -> None:
        super().__init__()
        self.n_heads, self.head_dim, self.scale = n_heads, d_model // n_heads, scale
        self.norm1, self.norm2 = RMSNorm(d_model), RMSNorm(d_model)
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.o = nn.Linear(d_model, d_model, bias=False)
        self.wg, self.wu, self.wd = nn.Linear(d_model, hidden, bias=False), nn.Linear(d_model, hidden, bias=False), nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor, pos: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.norm1(x)
        q = apply_rope(self.q(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2), pos)
        k = apply_rope(self.k(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2), pos)
        v = self.v(h).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        sc = self.scale if self.scale is not None else (1.0 / math.sqrt(float(self.head_dim)))
        w = torch.softmax((q @ k.transpose(-2, -1) * sc).masked_fill(~mask, float("-inf")), dim=-1)
        x = x + self.o((w @ v).transpose(1, 2).contiguous().view(b, t, d))
        h2 = self.norm2(x)
        return x + self.wd(F.silu(self.wg(h2)) * self.wu(h2))


class TinyLM(nn.Module):
    def __init__(self, fault_layers: dict[int, float]) -> None:
        super().__init__()
        self.embed = nn.Embedding(128, 32)
        self.layers = nn.ModuleList([Block(32, 4, 64, scale=fault_layers.get(i)) for i in range(8)])
        self.norm = RMSNorm(32)
        self.head = nn.Linear(32, 128, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        b, t = ids.shape
        pos = torch.arange(t, device=ids.device).unsqueeze(0).expand(b, t)
        mask = torch.tril(torch.ones((t, t), dtype=torch.bool, device=ids.device)).view(1, 1, t, t)
        h = self.embed(ids)
        for layer in self.layers:
            h = layer(h, pos, mask)
        return self.head(self.norm(h))


def main() -> None:
    torch.manual_seed(SEED)
    ref = TinyLM({{}}).to(dtype=torch.float64).eval()
    tgt = TinyLM(FAULT_LAYERS).to(dtype=TARGET_DTYPE).eval()
    tgt.load_state_dict({{k: v.to(dtype=TARGET_DTYPE) for k, v in ref.state_dict().items()}})
    g = torch.Generator().manual_seed(SEED + 7)
    ids = torch.randint(2, 128, (2, 12), generator=g)
    with torch.no_grad():
        r_logits = ref(ids).to(torch.float64)
        t_logits = tgt(ids).to(torch.float64)
    max_abs = float((r_logits - t_logits).abs().max().item())
    log_p, log_q = torch.log_softmax(r_logits.view(-1, 128), -1), torch.log_softmax(t_logits.view(-1, 128), -1)
    kl = float((log_p.exp() * (log_p - log_q)).sum(-1).clamp(min=0.0).mean().item())
    print(f"Standalone Torch-only reproducer ({{METADATA['case']}}, seed={{SEED}}): KL={{kl:.6e}}, max_abs={{max_abs:.6e}}")
    if not (kl > 1e-5 or max_abs > 1e-3):
        print("ERROR: Expected numerical divergence did not reproduce!", file=sys.stderr)
        sys.exit(1)
    print("Divergence reproduced cleanly with zero gradproof imports!")


if __name__ == "__main__":
    main()
'''
    compile(script, str(dest), "exec")
    dest.write_text(script, encoding="utf-8")
    return dest
