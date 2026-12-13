#!/usr/bin/env python
"""The changed-weights bitmap kernels against their torch path bit for bit (bf16 and fp32, ragged lengths, signed
zeros, NaN payloads, nothing or everything changed, one-byte and escaped changes), and their time on a gpt-oss expert-sized buffer."""

import time

import torch

from halo.kernels import bitmask_delta as bd
from tests.common.harness import gpu_test_main, log, record_check


def _pair(n: int, dtype: torch.dtype, fraction: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(seed)
    old = (torch.randn(n, device="cuda", generator=g) * 0.02).to(dtype)
    new = old.clone()
    picked = torch.rand(n, device="cuda", generator=g) < fraction
    new.view(torch.int16 if dtype.itemsize == 2 else torch.int32)[picked] += 1
    far = torch.rand(n, device="cuda", generator=g) < fraction / 10
    new[far] = (new[far].float() + 1e-1).to(dtype)
    if n > 8:
        old[:4] = torch.tensor([0.0, -0.0, float("nan"), 1.0], dtype=dtype)
        new[:4] = torch.tensor([-0.0, -0.0, float("nan"), 1.0], dtype=dtype)
    return old, new


def _codec(old: torch.Tensor, new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bits = torch.empty(bd.bitmap_bytes(new.numel()), dtype=torch.uint8, device=new.device)
    slots, (changes, escapes) = bd.block_slots(bd.changed_bits(old, new, bits))
    # A 16-byte offset, as a payload placed after another parameter's.
    base = 16 + -(-int(changes) // 16) * 16
    payload = torch.zeros(base + new.element_size() * int(escapes), dtype=torch.uint8, device=new.device)
    slots[0] += 16
    slots[1] += base // new.element_size()
    bd.pack_changed(old, new, bits, slots, payload)
    out = torch.empty_like(old)
    bd.apply_changed(old, bits, slots, payload, out)
    return bits, slots, payload, out


def test_kernels_match_torch_path():
    for dtype in (torch.bfloat16, torch.float32):
        for n in (1, 1000, 1024, 1025, 1 << 20, (1 << 20) + 333):
            for fraction in (0.0, 0.2, 1.0):
                old, new = _pair(n, dtype, fraction, n)
                bits, slots, payload, out = _codec(old, new)
                cpu = _codec(old.cpu(), new.cpu())
                assert torch.equal(bits.cpu(), cpu[0]), (dtype, n, fraction, "bits")
                assert torch.equal(slots.cpu(), cpu[1]), (dtype, n, fraction, "slots")
                assert torch.equal(payload.cpu(), cpu[2]), (dtype, n, fraction, "payload")
                assert torch.equal(out.view(torch.uint8), new.view(torch.uint8)), (dtype, n, fraction, "round trip")
                in_place = old.clone()
                bd.apply_changed(in_place, bits, slots, payload, in_place)
                assert torch.equal(in_place.view(torch.uint8), new.view(torch.uint8)), (dtype, n, fraction, "in place")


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
    bits = torch.empty(bd.bitmap_bytes(n), dtype=torch.uint8, device="cuda")
    changes, escapes = (int(v) for v in bd.block_slots(bd.changed_bits(old, new, bits))[1])
    log(
        f"  bitmap encode + pack + apply, {n / 1e6:.0f}M bf16, 20% changed: {(time.perf_counter() - start) / 5e-3:.2f} ms,"
        f" payload {(bits.numel() + 16 * (n // 1024) + changes + 2 * escapes) / (2 * n):.1%} of the dense bytes"
    )


def _group_round_trip(device: str, dtype: torch.dtype, sizes: list[int], world: int) -> list[torch.Tensor]:
    """Every rank packs its shards of a group against the held copies, the blocks travel side by side, and rank 0
    rebuilds its held copies in place: they must equal every rank's new shards."""
    g = torch.Generator().manual_seed(len(sizes) * 7 + world)
    old = [(torch.randn(world * size, generator=g) * 0.02).to(dtype) for size in sizes]
    new = []
    for buf in old:
        shard = buf.clone()
        as_int = shard.view(torch.int16 if dtype.itemsize == 2 else torch.int32)
        picked = torch.rand(shard.numel(), generator=g) < 0.2
        as_int[picked] += torch.randint(-3, 4, (int(picked.sum()),), generator=g).to(as_int.dtype)
        far = torch.rand(shard.numel(), generator=g) < 0.01
        shard[far] = (shard[far].float() * 3 + 0.5).to(dtype)
        new.append(shard)
    flat = [torch.cat([shard.view(world, size)[r] for shard, size in zip(new, sizes)]) for r in range(world)]
    held = [buf.to(device) for buf in old]
    table = bd.ShardTable(held, sizes)
    itemsize = dtype.itemsize
    blocks = []
    for r in range(world):
        bits = torch.empty(table.bitmap_bytes(), dtype=torch.uint8, device=device)
        stats = bd.changed_bits_multi(table, r, flat[r].to(device), bits).to(torch.int64)
        ends = torch.cumsum(stats, 1)
        changed, escaped = (int(v) for v in ends[:, -1])
        head = bits.numel() + 16 * table.n_blocks
        base = -(-changed // 16) * 16
        send = torch.zeros(head + base + itemsize * escaped, dtype=torch.uint8, device=device)
        send[: bits.numel()] = bits
        slots = send[bits.numel() : head].view(torch.int64).view(2, -1)
        slots.copy_(ends - stats)
        slots[1] += base // itemsize
        bd.pack_changed_multi(table, r, flat[r].to(device), bits, slots, send[head:])
        blocks.append(send)
    send_bytes = -(-max(b.numel() for b in blocks) // 16) * 16
    recv = torch.zeros(world * send_bytes, dtype=torch.uint8, device=device)
    for r, b in enumerate(blocks):
        recv[r * send_bytes : r * send_bytes + b.numel()] = b
    bd.apply_changed_multi(table, 0, world, flat[0].to(device), recv, send_bytes, bits.numel() + 16 * table.n_blocks)
    for buf, shard in zip(held, new):
        assert torch.equal(buf.cpu().view(torch.uint8), shard.view(torch.uint8)), (dtype, sizes, world)
    return held


def test_group_codec_rebuilds_every_shard():
    for dtype in (torch.bfloat16, torch.float32):
        for sizes, world in (([1000, 1024, 5], 3), ([2880 * 33, 7, 4096 + 1], 8), ([1], 2)):
            cuda = _group_round_trip("cuda", dtype, sizes, world)
            cpu = _group_round_trip("cpu", dtype, sizes, world)
            assert all(torch.equal(a.cpu(), b) for a, b in zip(cuda, cpu))


@gpu_test_main(exact_world_size=1, prefix="bitmask_delta", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "kernels_match_torch_path", test_kernels_match_torch_path)
    record_check(checks, "group_codec_rebuilds_every_shard", test_group_codec_rebuilds_every_shard)
    record_check(checks, "time_on_an_expert_bank", test_time_on_an_expert_bank)
    return {"checks": checks}


if __name__ == "__main__":
    run()
