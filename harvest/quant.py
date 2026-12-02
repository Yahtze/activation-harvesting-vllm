"""Fused gather + quantize for hidden-state capture (Triton).

Reads bf16 rows straight out of vLLM's paged hidden-state cache (or a packed
[T, L, H] tensor), computes one scale per group of `group` elements and writes
FP8 E4M3 or INT8 codes, all in one pass. The bf16 intermediate of a separate
gather is never materialised, so HBM traffic is read 2 B + write 1 B per element
(plus 4 B per scale) and D2H traffic is roughly halved.

Scale granularity: `group=0` means one scale per (token, layer) row of H
elements ("per-token"); `group=G` means one scale per G contiguous elements
(H must be divisible by G).

    fp8   scale = amax / 448   code = fp8_e4m3(x / scale)
    int8  scale = amax / 127   code = round_half_away(x / scale), in [-127, 127]

`quantize_reference` / `dequantize` are plain torch and define the semantics
that the kernel is tested against (dequantize is also what readers use).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

try:
    import triton as _triton
    import triton.language as _tl
except ImportError:  # CPU-only dev machine: reference path still works
    _triton = None
    _tl = None
triton: Any = _triton
tl: Any = _tl

FORMATS = ("fp8", "int8")
FP8_MAX = 448.0
INT8_MAX = 127.0
_EPS = 1e-12  # amax floor so all-zero groups get a finite, nonzero scale


@dataclass
class Quantized:
    q: torch.Tensor  # [T, L, H] float8_e4m3fn or int8
    scales: torch.Tensor  # [T, L, H // group] float32
    fmt: str
    group: int  # elements per scale (== H for per-token)


def _resolve_group(hidden: int, group: int) -> int:
    g = hidden if group in (0, None) else group
    if hidden % g:
        raise ValueError(f"hidden size {hidden} not divisible by group {g}")
    return g


def out_dtype(fmt: str) -> torch.dtype:
    if fmt == "fp8":
        return torch.float8_e4m3fn
    if fmt == "int8":
        return torch.int8
    raise ValueError(f"fmt must be one of {FORMATS}, got {fmt!r}")


# ---------------------------------------------------------------- reference


def quantize_reference(x: torch.Tensor, fmt: str, group: int = 0) -> Quantized:
    """Pure-torch semantics for x of shape [T, L, H]."""
    T, L, H = x.shape
    g = _resolve_group(H, group)
    xf = x.float().reshape(T, L, H // g, g)
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(_EPS)
    if fmt == "fp8":
        scale = amax / FP8_MAX
        q = (xf / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    elif fmt == "int8":
        scale = amax / INT8_MAX
        y = xf / scale
        q = torch.where(y >= 0, y + 0.5, y - 0.5).trunc().clamp(-INT8_MAX, INT8_MAX).to(torch.int8)
    else:
        raise ValueError(f"fmt must be one of {FORMATS}, got {fmt!r}")
    return Quantized(q.reshape(T, L, H), scale.squeeze(-1).contiguous(), fmt, g)


def dequantize(
    q: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    T, L, H = q.shape
    ng = scales.shape[-1]
    x = q.float().reshape(T, L, ng, H // ng) * scales.float().unsqueeze(-1)
    return x.reshape(T, L, H).to(dtype)


# ------------------------------------------------------------------- kernel

if triton is not None:

    @triton.jit
    def _quant_kernel(
        src_ptr,
        slots_ptr,
        q_ptr,
        s_ptr,
        n_srows,
        L,
        NG,
        H,
        block_size,
        stride_b,
        stride_l,
        stride_t,
        GATHER: tl.constexpr,
        FMT_FP8: tl.constexpr,
        G: tl.constexpr,
        BLOCK_G: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        # One "scale row" = one group of G elements. A program handles ROWS of them.
        pid = tl.program_id(0).to(tl.int64)
        j = pid * ROWS + tl.arange(0, ROWS).to(tl.int64)
        rmask = j < n_srows
        row = j // NG  # (token, layer) row index
        g = j - row * NG  # group within the row
        t = row // L
        l = row - t * L

        lane = tl.arange(0, BLOCK_G)
        cols = g[:, None] * G + lane[None, :]
        mask = rmask[:, None] & (lane[None, :] < G)

        if GATHER:
            slot = tl.load(slots_ptr + t, mask=rmask, other=0).to(tl.int64)
            blk = slot // block_size
            off = slot - blk * block_size
            base = blk * stride_b + l * stride_l + off * stride_t
        else:
            base = row * H
        x = tl.load(src_ptr + base[:, None] + cols, mask=mask, other=0.0).to(tl.float32)

        amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1e-12)
        if FMT_FP8:
            scale = amax / 448.0
            y = tl.minimum(tl.maximum(x / scale[:, None], -448.0), 448.0)
            code = y.to(tl.float8e4nv)
        else:
            scale = amax / 127.0
            y = x / scale[:, None]
            y = tl.where(y >= 0, y + 0.5, y - 0.5)
            y = tl.minimum(tl.maximum(y, -127.0), 127.0)
            code = y.to(tl.int32).to(tl.int8)

        tl.store(q_ptr + (row * H)[:, None] + cols, code, mask=mask)
        tl.store(s_ptr + j, scale, mask=rmask)


def default_launch(group: int) -> tuple[int, int]:
    """(rows per program, num_warps): ~4K elements per program."""
    block_g = triton.next_power_of_2(group)
    rows = max(1, 4096 // block_g)
    return rows, 4


def quantize(
    src: torch.Tensor,
    fmt: str,
    group: int = 0,
    *,
    slots: torch.Tensor | None = None,
    rows: int | None = None,
    num_warps: int | None = None,
) -> Quantized:
    """Quantize on the GPU.

    src:   paged cache [num_blocks, L, block_size, H] (with `slots`, int64 global
           token slots, so token t is src[slot // bs, :, slot % bs]) or a packed
           [T, L, H] tensor (slots=None). Only the last dim must be contiguous.
    """
    if triton is None:
        raise RuntimeError("triton is not installed")
    out_t = out_dtype(fmt)
    if slots is None:
        assert src.dim() == 3 and src.is_contiguous(), "packed source must be contiguous [T, L, H]"
        T, L, H = src.shape
        bs, sb, sl, st = 1, 0, 0, 0
    else:
        assert src.dim() == 4 and src.stride(-1) == 1, (
            "cache must be [B, L, bs, H] with unit last stride"
        )
        assert slots.dtype == torch.int64 and slots.is_cuda
        _, L, bs, H = src.shape
        sb, sl, st = src.stride(0), src.stride(1), src.stride(2)
        T = slots.numel()
    g = _resolve_group(H, group)
    ng = H // g
    q = torch.empty((T, L, H), dtype=out_t, device=src.device)
    scales = torch.empty((T, L, ng), dtype=torch.float32, device=src.device)
    n_srows = T * L * ng
    if n_srows:
        r, w = default_launch(g)
        r = rows or r
        _quant_kernel[(triton.cdiv(n_srows, r),)](
            src,
            slots if slots is not None else src,
            q,
            scales,
            n_srows,
            L,
            ng,
            H,
            bs,
            sb,
            sl,
            st,
            GATHER=slots is not None,
            FMT_FP8=(fmt == "fp8"),
            G=g,
            BLOCK_G=triton.next_power_of_2(g),
            ROWS=r,
            num_warps=num_warps or w,
        )
    return Quantized(q, scales, fmt, g)
