#!/usr/bin/env python
"""The opt-in MXFP8 weight all-gather: its Triton cast against Halo's ``quantize_mxfp8`` + ``dequantize`` bit for bit
(Gaussian, heavy-tailed, ragged with zeros, inf / NaN / subnormal), and the FSDP2 ``AllGather`` on a one-rank group:
a large bf16 shard comes back MXFP8-rounded, a small one or a non-bf16 one exactly."""

import os

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from halo.kernels.lowp import fp8_allgather as fa
from halo.kernels.lowp.quantization import dequantize, quantize_mxfp8

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton kernels need CUDA")


def _halo_round_trip(x):
    pad = (-x.numel()) % fa.MX_BLOCK
    padded = F.pad(x, (0, pad)) if pad else x
    return dequantize(quantize_mxfp8(padded.view(-1, fa.MX_BLOCK), axis=-1)).view(-1)[: x.numel()]


def _round_trip(x):
    codes = torch.empty(x.numel(), dtype=torch.uint8, device="cuda")
    scales = torch.empty(-(-x.numel() // fa.MX_BLOCK), dtype=torch.uint8, device="cuda")
    fa.quantize(x, codes, scales)
    out = torch.empty_like(x)
    fa.dequantize(codes, scales, out)
    return out


def _same_bits(a, b):
    return torch.equal(torch.isnan(a), torch.isnan(b)) and torch.equal(
        torch.nan_to_num(a).view(torch.int16), torch.nan_to_num(b).view(torch.int16)
    )


def _cases():
    g = torch.Generator(device="cuda").manual_seed(0)
    n = 1 << 20
    return {
        "gaussian": torch.randn(n, device="cuda", generator=g).bfloat16(),
        "heavy tail": (
            torch.randn(n, device="cuda", generator=g) * torch.exp(4 * torch.randn(n, device="cuda", generator=g))
        ).bfloat16(),
        "ragged with zeros": torch.cat([torch.zeros(37, device="cuda"), torch.randn(1000, device="cuda", generator=g)]).bfloat16(),
        "inf nan subnormal": torch.tensor(
            [float("inf"), -float("inf"), float("nan"), 1e-38, 1e-40, 3e38] + [0.5] * 26, device="cuda"
        ).bfloat16(),
    }


@pytest.mark.parametrize("name", list(_cases()))
def test_cast_matches_halo_mxfp8(name):
    x = _cases()[name]
    assert _same_bits(_round_trip(x), _halo_round_trip(x))


@pytest.fixture(scope="module")
def one_rank_group():
    if dist.is_initialized():
        yield dist.group.WORLD
        return
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29517")
    dist.init_process_group("nccl", rank=0, world_size=1, device_id=torch.device("cuda", 0))
    yield dist.group.WORLD
    dist.destroy_process_group()


def test_all_gather_large_bf16_is_mxfp8(one_rank_group):
    x = (torch.randn(fa.MIN_ELEMENTS + 4099, device="cuda") * 0.02).bfloat16()
    out = torch.empty_like(x)
    fa.MXFP8WeightAllGather()(out, x, one_rank_group)
    assert _same_bits(out, _halo_round_trip(x))
    assert not torch.equal(out, x)


@pytest.mark.parametrize("dtype,n", [(torch.bfloat16, 4096), (torch.float32, fa.MIN_ELEMENTS + 1)])
def test_all_gather_falls_back_exactly(one_rank_group, dtype, n):
    x = torch.randn(n, device="cuda", dtype=dtype)
    out = torch.empty_like(x)
    fa.MXFP8WeightAllGather()(out, x, one_rank_group)
    assert torch.equal(out, x)
