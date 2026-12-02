"""Stateless counter-based Philox-style deterministic dropout.

Guarantees bit-identical dropout masks between forward and reversible backward
recomputation under torch.compile(fullgraph=True) without reading or mutating
PyTorch's global RNG state.
"""

from typing import Union

import torch


def _philox_round(c0: torch.Tensor, c1: torch.Tensor, k0: Union[int, torch.Tensor], k1: Union[int, torch.Tensor]):
    """Lightweight 2x32 counter-based bijective permutation step in int64/uint32 domain."""
    m0 = 0xD2511F53
    hi = ((c0 * m0) >> 32) & 0xFFFFFFFF
    lo = (c0 * m0) & 0xFFFFFFFF
    new_c0 = hi ^ c1 ^ k0
    new_c1 = lo
    return new_c0, new_c1


def stateless_uniform_mask(
    shape: tuple[int, ...],
    p: float,
    step_idx: Union[int, torch.Tensor],
    layer_idx: Union[int, torch.Tensor],
    subblock_id: int,
    iter_idx: int,
    device: torch.device,
) -> torch.Tensor:
    """Return boolean keep mask with exact probability (1 - p), stateless & compile-safe."""
    numel = 1
    for dim in shape:
        numel *= dim

    idx = torch.arange(numel, device=device, dtype=torch.int64)
    c0 = idx & 0xFFFFFFFF
    step_t = step_idx.to(device=device, dtype=torch.int64) if isinstance(step_idx, torch.Tensor) else torch.tensor(step_idx, device=device, dtype=torch.int64)
    layer_t = layer_idx.to(device=device, dtype=torch.int64) if isinstance(layer_idx, torch.Tensor) else torch.tensor(layer_idx, device=device, dtype=torch.int64)

    c1 = ((step_t & 0xFFFF) << 16) | ((layer_t & 0xFF) << 8) | ((subblock_id & 0xF) << 4) | (iter_idx & 0xF)
    c1_t = c1.expand_as(c0).contiguous()

    k0 = 0x9E3779B9 ^ (step_t * 0x85EBCA6B)
    k1 = 0xBB67AE85 ^ ((layer_t * 31 + subblock_id * 7 + iter_idx) * 0xC2B2AE35)

    for r in range(4):
        c0, c1_t = _philox_round(c0, c1_t, (k0 + r * 0x9E3779B9) & 0xFFFFFFFF, (k1 + r * 0xBB67AE85) & 0xFFFFFFFF)

    u01 = ((c0 ^ c1_t) & 0xFFFFFF).to(torch.float32) / float(1 << 24)
    return (u01 >= p).view(shape)


def philox_dropout(
    x: torch.Tensor,
    p: float,
    training: bool,
    step_idx: Union[int, torch.Tensor],
    layer_idx: Union[int, torch.Tensor],
    subblock_id: int,
    iter_idx: int = 0,
) -> torch.Tensor:
    """Deterministic counter-seeded inverted dropout safe inside reversible recompute."""
    if not training or p <= 0.0:
        return x
    if p >= 1.0:
        return torch.zeros_like(x)
    keep = stateless_uniform_mask(
        x.shape, p, step_idx, layer_idx, subblock_id, iter_idx, x.device
    )
    scale = 1.0 / (1.0 - p)
    return torch.where(keep, x * scale, torch.zeros_like(x))
