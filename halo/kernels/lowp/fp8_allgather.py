"""MXFP8 cast of a flat bf16 buffer for the FP8 weight all-gather: e4m3 codes with one e8m0 scale per 32 contiguous
values, the inverse back to bf16. Bit for bit :func:`halo.kernels.lowp.quantization.quantize_mxfp8`'s cast."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

MX_BLOCK = 32
ROWS = 64  # MX blocks per program


@triton.jit
def _quantize_kernel(src, codes, scales, n, ROWS: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, 32)
    offs = rows[:, None].to(tl.int64) * 32 + cols[None, :]
    mask = offs < n
    x = tl.load(src + offs, mask=mask, other=0.0).to(tl.float32)
    nan_row = tl.sum((x != x).to(tl.int32), axis=1) > 0
    amax = tl.max(tl.abs(tl.where(x != x, 0.0, x)), axis=1)
    scale_exp = tl.minimum(
        tl.maximum(tl.ceil(tl.log2(tl.maximum(amax, 1.1754943508222875e-38) / 448.0)), -127.0), 127.0
    )
    inf_row = scale_exp == 127.0
    factor = tl.where(inf_row, 0.5, 1.0) * tl.exp2(tl.where(inf_row, 1.0, 0.0) - scale_exp)
    q = tl.minimum(tl.maximum(x * factor[:, None], -448.0), 448.0)
    q = tl.where(x != x, x, q)
    tl.store(codes + offs, q.to(tl.float8e4nv).to(tl.uint8, bitcast=True), mask=mask)
    biased = tl.where(nan_row, 255, (scale_exp + 127.0).to(tl.int32))
    tl.store(scales + rows, biased.to(tl.uint8), mask=rows * 32 < n)


@triton.jit
def _dequantize_kernel(codes, scales, dst, n, ROWS: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, 32)
    offs = rows[:, None].to(tl.int64) * 32 + cols[None, :]
    mask = offs < n
    q = tl.load(codes + offs, mask=mask, other=0).to(tl.float8e4nv, bitcast=True).to(tl.float32)
    s = tl.load(scales + rows, mask=rows * 32 < n, other=127).to(tl.int32)
    scale = tl.where(s == 255, float("nan"), tl.exp2(s.to(tl.float32) - 127.0))
    tl.store(dst + offs, (q * scale[:, None]).to(tl.bfloat16), mask=mask)


def quantize(src: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor) -> None:
    """Flat bf16 ``src`` into uint8 e4m3 ``codes`` (same length) and e8m0 ``scales`` (one per 32, the tail padded)."""
    n = src.numel()
    _quantize_kernel[(triton.cdiv(triton.cdiv(n, MX_BLOCK), ROWS),)](src, codes, scales, n, ROWS=ROWS, num_warps=4)


def dequantize(codes: torch.Tensor, scales: torch.Tensor, dst: torch.Tensor) -> None:
    n = dst.numel()
    _dequantize_kernel[(triton.cdiv(triton.cdiv(n, MX_BLOCK), ROWS),)](codes, scales, dst, n, ROWS=ROWS, num_warps=4)
