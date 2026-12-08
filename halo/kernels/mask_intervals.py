"""Per query row of a boolean ``[Q, K]`` attention mask, its first allowed key, its count of allowed keys and its count
of allowed runs, in one pass over the mask: the reduction a dense sliding or packed mask goes through before it becomes
a FlexAttention block mask, which as chunked torch ops costs ~40x the mask's read at 16k tokens."""

import torch
import triton
import triton.language as tl

# Keys a program reduces per step of its loop over one row.
_BLOCK = 2048


# Lengths and strides change with every batch shape; specialized, a new class of them would compile mid-run.
@triton.jit(do_not_specialize=["kv_len", "stride_q", "stride_k"])
def _key_interval_kernel(mask_ptr, first_ptr, count_ptr, runs_ptr, kv_len, stride_q, stride_k, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    base = mask_ptr + row.to(tl.int64) * stride_q
    first = kv_len
    count = 0
    runs = 0
    for start in range(0, kv_len, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        inside = offs < kv_len
        allowed = tl.load(base + offs.to(tl.int64) * stride_k, mask=inside, other=0) != 0
        before = tl.load(base + (offs - 1).to(tl.int64) * stride_k, mask=inside & (offs > 0), other=0) != 0
        first = tl.minimum(first, tl.min(tl.where(allowed, offs, kv_len), axis=0))
        count += tl.sum(allowed.to(tl.int32), axis=0)
        runs += tl.sum((allowed & ~before).to(tl.int32), axis=0)
    tl.store(first_ptr + row, first)
    tl.store(count_ptr + row, count)
    tl.store(runs_ptr + row, runs)


def key_counts(allowed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(first, count, runs)``, int32 ``[Q]`` each, of a CUDA boolean ``[Q, K]`` mask: the first allowed key (``K``
    for an empty row), how many keys are allowed and in how many contiguous runs."""
    q_len, kv_len = allowed.shape
    first, count, runs = (torch.empty(q_len, dtype=torch.int32, device=allowed.device) for _ in range(3))
    if q_len:
        mask = allowed.view(torch.uint8)
        _key_interval_kernel[(q_len,)](
            mask, first, count, runs, kv_len, mask.stride(0), mask.stride(1), BLOCK=_BLOCK, num_warps=4
        )
    return first, count, runs
