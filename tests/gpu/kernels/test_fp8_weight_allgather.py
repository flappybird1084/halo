#!/usr/bin/env python
"""The MXFP8 weight all-gather: its Triton cast against Halo's ``quantize_mxfp8`` + ``dequantize`` bit for bit
(Gaussian, heavy-tailed, ragged with zeros, inf / NaN / subnormal), and the FSDP2 ``AllGather`` on a one-rank group:
a large bf16 shard comes back MXFP8-rounded, a small one or a non-bf16 one exactly."""

import torch
import torch.distributed as dist
import torch.nn.functional as F

from halo.distributed.fp8_weight_allgather import MIN_ELEMENTS, MXFP8WeightAllGather
from halo.kernels.lowp import fp8_allgather as fa
from halo.kernels.lowp.quantization import dequantize, quantize_mxfp8
from tests.common.harness import gpu_test_main, record_check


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
        "ragged with zeros": torch.cat(
            [torch.zeros(37, device="cuda"), torch.randn(1000, device="cuda", generator=g)]
        ).bfloat16(),
        "inf nan subnormal": torch.tensor(
            [float("inf"), -float("inf"), float("nan"), 1e-38, 1e-40, 3e38] + [0.5] * 26, device="cuda"
        ).bfloat16(),
    }


def test_cast_matches_halo_mxfp8():
    for name, x in _cases().items():
        assert _same_bits(_round_trip(x), _halo_round_trip(x)), name


def test_all_gather_large_bf16_is_mxfp8():
    x = (torch.randn(MIN_ELEMENTS + 4099, device="cuda") * 0.02).bfloat16()
    out = torch.empty_like(x)
    MXFP8WeightAllGather()(out, x, dist.group.WORLD)
    assert _same_bits(out, _halo_round_trip(x))
    assert not torch.equal(out, x)


def test_all_gather_falls_back_exactly():
    for dtype, n in ((torch.bfloat16, 4096), (torch.float32, MIN_ELEMENTS + 1)):
        x = torch.randn(n, device="cuda", dtype=dtype)
        out = torch.empty_like(x)
        MXFP8WeightAllGather()(out, x, dist.group.WORLD)
        assert torch.equal(out, x), (dtype, n)


@gpu_test_main(exact_world_size=1, prefix="fp8_weight_allgather", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "cast_matches_halo_mxfp8", test_cast_matches_halo_mxfp8)
    record_check(checks, "all_gather_large_bf16_is_mxfp8", test_all_gather_large_bf16_is_mxfp8)
    record_check(checks, "all_gather_falls_back_exactly", test_all_gather_falls_back_exactly)
    return {"checks": checks}


if __name__ == "__main__":
    run()
