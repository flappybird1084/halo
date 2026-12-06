#!/usr/bin/env python
"""The changed-weights bitmap kernels against their torch path bit for bit (bf16 and fp32, ragged lengths, signed
zeros, NaN payloads, nothing or everything changed), and their time on a gpt-oss expert-sized buffer."""

import time

import torch

from halo.kernels import bitmask_delta as bd
from tests.common.harness import gpu_test_main, log, record_check


def _pair(n: int, dtype: torch.dtype, fraction: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    old = (torch.randn(n, device="cuda", generator=g) * 0.02).to(dtype)
    new = old.clone()
    picked = torch.rand(n, device="cuda", generator=g) < fraction
    new[picked] = (new[picked].float() + 1e-3).to(dtype)
    if n > 8:
        old[:4] = torch.tensor([0.0, -0.0, float("nan"), 1.0], dtype=dtype)
        new[:4] = torch.tensor([-0.0, -0.0, float("nan"), 1.0], dtype=dtype)
    return old, new


def _codec(old: torch.Tensor, new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bits = torch.empty(bd.bitmap_bytes(new.numel()), dtype=torch.uint8, device=new.device)
    counts = bd.changed_bits(old, new, bits)
    values = torch.zeros(new.numel() + 7, dtype=new.dtype, device=new.device)
    bd.pack_changed(new, bits, bd.block_offsets(counts) + 7, values)
    out = torch.empty_like(old)
    bd.apply_changed(old, bits, bd.block_offsets(counts) + 7, values, out)
    return bits, counts, values, out


def test_kernels_match_torch_path():
    for dtype in (torch.bfloat16, torch.float32):
        for n in (1, 1000, 1024, 1025, 1 << 20, (1 << 20) + 333):
            for fraction in (0.0, 0.2, 1.0):
                old, new = _pair(n, dtype, fraction, n)
                bits, counts, values, out = _codec(old, new)
                cpu = _codec(old.cpu(), new.cpu())
                assert torch.equal(bits.cpu(), cpu[0]), (dtype, n, fraction, "bits")
                assert torch.equal(counts.cpu(), cpu[1]), (dtype, n, fraction, "counts")
                used = 7 + int(counts.sum())
                assert torch.equal(values[:used].cpu().view(torch.uint8), cpu[2][:used].view(torch.uint8))
                assert torch.equal(out.view(torch.uint8), new.view(torch.uint8)), (dtype, n, fraction, "round trip")


def test_time_on_an_expert_bank():
    n = 32 * 2880 * 5760 // 8  # one rank's shard of a gpt-oss gate_up_proj
    old, new = _pair(n, torch.bfloat16, 0.2, 1)
    for _ in range(2):
        _codec(old, new)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(5):
        _codec(old, new)
    torch.cuda.synchronize()
    log(
        f"  bitmap encode + pack + apply, {n / 1e6:.0f}M bf16, 20% changed: {(time.perf_counter() - start) / 5e-3:.2f} ms"
    )


@gpu_test_main(exact_world_size=1, prefix="bitmask_delta", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "kernels_match_torch_path", test_kernels_match_torch_path)
    record_check(checks, "time_on_an_expert_bank", test_time_on_an_expert_bank)
    return {"checks": checks}


if __name__ == "__main__":
    run()
