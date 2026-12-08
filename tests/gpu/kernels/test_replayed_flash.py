#!/usr/bin/env python
"""A checkpointed causal attention layer whose recompute replays the first pass's flash output trains exactly as the
same layer through SDPA's flash path: outputs, input and weight gradients, at GQA widths, batch 1 and 3, lengths off
any tile, one flash forward per layer and pass fewer; outside a checkpoint and in eval nothing is replayed. Compared
under deterministic algorithms: flash's default backward sums dQ with atomics, so SDPA itself differs run to run."""

import os

# Before any cuBLAS handle exists, for deterministic algorithms.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn as nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from halo.models.attention import replayed_flash
from halo.models.attention.replayed_flash import replayed_flash_attention, replays
from halo.models.gradient_checkpointing import scoped_checkpoint_func
from tests.common.harness import gpu_test_main, record_check

HEADS, KV_HEADS, HEAD_DIM, HIDDEN = 8, 2, 64, 256
LENGTHS = (2, 77, 1000, 4097)


class _Layer(nn.Module):
    def __init__(self, replay: bool):
        super().__init__()
        self.q = nn.Linear(HIDDEN, HEADS * HEAD_DIM, dtype=torch.bfloat16)
        self.kv = nn.Linear(HIDDEN, 2 * KV_HEADS * HEAD_DIM, dtype=torch.bfloat16)
        self.o = nn.Linear(HEADS * HEAD_DIM, HIDDEN, dtype=torch.bfloat16)
        self.replay = replay

    def forward(self, x):
        b, s, _ = x.shape
        q = self.q(x).view(b, s, HEADS, HEAD_DIM).transpose(1, 2)
        k, v = self.kv(x).view(b, s, 2, KV_HEADS, HEAD_DIM).permute(2, 0, 3, 1, 4)
        if self.replay:
            assert replays(q, k, v, None, 0.0, True)
            out = replayed_flash_attention(self, q, k, v, HEAD_DIM**-0.5)
        else:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                out = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            out = out.transpose(1, 2).contiguous()
        return x + self.o(out.view(b, s, -1))


def _run(replay: bool, batch: int, seq: int, layers: int = 3):
    torch.manual_seed(0)
    stack = nn.ModuleList(_Layer(replay) for _ in range(layers)).cuda()
    x = torch.randn(batch, seq, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    run = scoped_checkpoint_func(checkpoint)
    h = x
    for layer in stack:
        h = run(layer, h, use_reentrant=True)
    h.float().square().mean().backward()
    return [h.detach(), x.grad, *(p.grad for p in stack.parameters())]


def _flash_forwards(replay: bool, batch: int, seq: int) -> int:
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        _run(replay, batch, seq)
        torch.cuda.synchronize()
    return sum(1 for e in prof.events() if "flash_fwd" in e.name and e.device_type == torch.autograd.DeviceType.CUDA)


def test_replay_trains_as_sdpa_flash():
    torch.use_deterministic_algorithms(True)
    try:
        for batch in (1, 3):
            for seq in LENGTHS:
                want, got = _run(False, batch, seq), _run(True, batch, seq)
                same = [torch.equal(g, w) for g, w in zip(got, want, strict=True)]
                assert all(same), (batch, seq, same)
    finally:
        torch.use_deterministic_algorithms(False)
    print(f"  PASSED: replayed recompute bit-identical to SDPA flash at batch 1, 3 and lengths {LENGTHS}")


def test_recompute_runs_no_flash_forward():
    plain, replayed = _flash_forwards(False, 1, 1000), _flash_forwards(True, 1, 1000)
    # Three layers, each run forward and recomputed; a GPU may launch more than one forward kernel per call.
    assert plain > 0 and plain == 2 * replayed, (plain, replayed)
    print(f"  PASSED: flash forwards per step {plain} -> {replayed}")


def test_nothing_replays_outside_a_training_checkpoint():
    q = torch.randn(1, HEADS, 64, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, KV_HEADS, 64, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    assert not replays(q, k, k, None, 0.0, True), "no scope"
    seen = []

    def probe():
        seen.append(replays(q, k, k, None, 0.0, True))

    with torch.no_grad():
        scoped_checkpoint_func(lambda fn: fn())(probe)
    scoped_checkpoint_func(lambda fn: fn())(probe)
    assert seen == [False, True], f"replays under no_grad, then grad-enabled: {seen}"
    assert replayed_flash.REPLAY_ENABLED
    print("  PASSED: no replay outside a grad-enabled checkpoint scope")


@gpu_test_main(exact_world_size=1, prefix="replayed_flash", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "replay_trains_as_sdpa_flash", test_replay_trains_as_sdpa_flash)
    record_check(checks, "recompute_runs_no_flash_forward", test_recompute_runs_no_flash_forward)
    record_check(
        checks, "nothing_replays_outside_a_training_checkpoint", test_nothing_replays_outside_a_training_checkpoint
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
