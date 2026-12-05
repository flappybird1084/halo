"""FSDP2's MXFP8 all-gather of decoder-layer weights (``HALO_FP8_WEIGHT_ALLGATHER``) for PCIe-only nodes: each rank
gathers e4m3 codes and e8m0 scales of its bf16 shard, about half the bytes, and dequantizes the copy to bf16. Masters,
gradients and optimizer state stay bf16, so only the gathered weights are MXFP8-rounded."""

from __future__ import annotations

import torch
import torch.distributed as dist
import triton
from torch.distributed.fsdp._fully_shard._fsdp_api import AllGather

from halo.env import env_flag
from halo.hardware import is_consumer_blackwell_gpu
from halo.kernels.lowp.fp8_allgather import MX_BLOCK, dequantize, quantize

FP8_WEIGHT_ALLGATHER_ENV = "HALO_FP8_WEIGHT_ALLGATHER"
# NCCL moves a MiB-aligned buffer up to 10% faster than FSDP's unaligned shard sizes on PCIe.
SEGMENT_ALIGN = 1 << 20
# Shards below this gather as bf16: the cast launches outweigh the bytes saved.
MIN_ELEMENTS = 1 << 20


def fp8_weight_all_gather_enabled() -> bool:
    """On by default on SM12x (RTX PRO 6000), whose GPUs share only PCIe; elsewhere NVLink makes the bf16 gather cheap."""
    return env_flag(FP8_WEIGHT_ALLGATHER_ENV, is_consumer_blackwell_gpu())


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
