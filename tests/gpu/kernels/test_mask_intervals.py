#!/usr/bin/env python
"""The one-pass mask reduction gives the key intervals the chunked torch reduction gives, on sliding, packed, padded
and non-contiguous masks at lengths off every tile, strided views included, and the 16k reduction stays a few
milliseconds."""

import time

import torch

from halo.models.attention.sdpa_flex_sliding import key_intervals
from tests.common.harness import gpu_test_main, record_check


def _sliding(q_len: int, window: int, kv_len: int | None = None) -> torch.Tensor:
    kv_len = q_len if kv_len is None else kv_len
    q = torch.arange(q_len)[:, None] + (kv_len - q_len)
    k = torch.arange(kv_len)[None, :]
    return (k <= q) & (q - k < window)


def _packed(lengths: list[int], window: int) -> torch.Tensor:
    blocks = [_sliding(n, window) for n in lengths]
    return torch.block_diag(*blocks).bool()


def _padded(q_len: int, real: int, window: int) -> torch.Tensor:
    mask = _sliding(q_len, window)
    mask[real:] = False
    mask[:, real:] = False
    return mask


def _cases() -> list[tuple[str, torch.Tensor]]:
    cases = [
        ("one token", _sliding(1, 128)),
        ("77 tokens", _sliding(77, 128)),
        ("2049 tokens", _sliding(2049, 128)),
        ("4097 tokens, window 4096", _sliding(4097, 4096)),
        ("causal, kv longer than q", _sliding(300, 10_000, kv_len=1000)),
        ("packed documents", _packed([100, 7, 45, 2000, 1], 128)),
        ("padded tail rows", _padded(777, 500, 128)),
    ]
    holed = _sliding(513, 64)
    holed[300, holed[300].nonzero()[3]] = False  # a gap inside one row's run
    cases.append(("a row with a hole", holed))
    return cases


def test_kernel_matches_the_chunked_reduction():
    for name, mask in _cases():
        want = key_intervals(mask)
        got = key_intervals(mask.cuda())
        if want is None:
            assert got is None, name
            continue
        assert got is not None, name
        for g, w in zip(got, want, strict=True):
            assert g.dtype == torch.int32 and torch.equal(g.cpu(), w), name
        # A strided view of the same mask (every second row of a taller one) reduces alike.
        tall = mask.repeat_interleave(2, dim=0).cuda()[::2]
        for g, w in zip(key_intervals(tall), want, strict=True):
            assert torch.equal(g.cpu(), w), f"{name}, strided"
    print(f"  PASSED: {len(_cases())} masks, intervals equal to the chunked reduction's")


def test_a_16k_mask_reduces_in_milliseconds():
    mask = _sliding(16384, 128).cuda()
    key_intervals(mask)
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(5):
        key_intervals(mask)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - start) / 5 * 1e3
    assert ms < 3.0, f"{ms:.2f} ms"
    print(f"  PASSED: 16384 x 16384 mask reduced in {ms:.2f} ms")


@gpu_test_main(exact_world_size=1, prefix="mask_intervals", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "kernel_matches_the_chunked_reduction", test_kernel_matches_the_chunked_reduction)
    record_check(checks, "a_16k_mask_reduces_in_milliseconds", test_a_16k_mask_reduces_in_milliseconds)
    return {"checks": checks}


if __name__ == "__main__":
    run()
