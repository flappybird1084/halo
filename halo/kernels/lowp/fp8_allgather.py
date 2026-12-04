"""Opt-in MXFP8 all-gather of FSDP2 decoder-layer weights (``HALO_FP8_WEIGHT_ALLGATHER=1``), for PCIe-only nodes where
the bf16 gather is the step's critical path. Each rank casts its bf16 shard to e4m3 with one e8m0 scale per 32
contiguous values, the ranks gather codes and scales (about half the bytes), and each rank dequantizes the gathered
copy to bf16 for compute. Masters, gradients and optimizer state stay bf16; only the gathered weights the forward and
the input gradient read are MXFP8-rounded, so a run's loss moves within quantization error, not bit for bit.

The cast is :func:`halo.kernels.lowp.quantization.quantize_mxfp8`'s, blocked along the flat shard."""

from __future__ import annotations

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from torch.distributed.fsdp._fully_shard._fsdp_api import AllGather

from halo.env import env_flag
from halo.hardware import is_consumer_blackwell_gpu

FP8_WEIGHT_ALLGATHER_ENV = "HALO_FP8_WEIGHT_ALLGATHER"
MX_BLOCK = 32
# NCCL moves a MiB-aligned buffer up to 10% faster than FSDP's unaligned shard sizes on PCIe.
SEGMENT_ALIGN = 1 << 20
# Shards below this gather as bf16: the cast launches outweigh the bytes saved.
MIN_ELEMENTS = 1 << 20
ROWS = 64  # MX blocks per program


def fp8_weight_all_gather_enabled() -> bool:
    """On by default on SM12x (RTX PRO 6000), whose GPUs share only PCIe; elsewhere NVLink makes the bf16 gather cheap."""
    return env_flag(FP8_WEIGHT_ALLGATHER_ENV, is_consumer_blackwell_gpu())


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


def _segment(n: int) -> tuple[int, int]:
    """(segment bytes, scales offset): the codes, then one scale per 32 values, padded to :data:`SEGMENT_ALIGN`."""
    scales_off = n
    used = scales_off + triton.cdiv(n, MX_BLOCK)
    return triton.cdiv(used, SEGMENT_ALIGN) * SEGMENT_ALIGN, scales_off


class MXFP8WeightAllGather(AllGather):
    """FSDP2's all-gather of a decoder-layer unit's bf16 shard as MXFP8 codes and scales; other dtypes and small shards
    gather as they are."""

    def allocate(self, size, *, dtype, device):
        return torch.empty(*size, dtype=dtype, device=device)

    def __call__(self, output_tensor, input_tensor, group, async_op=False):
        n = input_tensor.numel()
        if input_tensor.dtype != torch.bfloat16 or n < MIN_ELEMENTS:
            return dist.all_gather_into_tensor(output_tensor, input_tensor, group=group, async_op=async_op)
        world = group.size()
        seg, scales_off = _segment(n)
        send = torch.empty(seg, dtype=torch.uint8, device=input_tensor.device)
        quantize(input_tensor.reshape(-1), send[:n], send[scales_off:])
        recv = torch.empty(world * seg, dtype=torch.uint8, device=input_tensor.device)
        dist.all_gather_into_tensor(recv, send, group=group)
        out = output_tensor.view(world, n)
        for rank in range(world):
            base = rank * seg
            dequantize(recv[base : base + n], recv[base + scales_off : base + seg], out[rank])
        return None
