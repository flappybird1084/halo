"""Changed-element bitmaps between two flat buffers of one 2- or 4-byte dtype: one bit per element (bit ``i % 8`` of
byte ``i // 8``), the changed values packed in order, and the inverse that writes them over an old copy. Triton on
CUDA, the same layout in torch elsewhere."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

BLOCK = 1024  # elements per program and per bitmap block of BLOCK // 8 bytes
_INT_VIEW = {2: torch.int16, 4: torch.int32}


def bitmap_bytes(n: int) -> int:
    """Bytes of the bitmap of ``n`` elements, whole blocks."""
    return triton.cdiv(n, BLOCK) * (BLOCK // 8)


def _as_int(t: torch.Tensor) -> torch.Tensor:
    return t.view(_INT_VIEW[t.element_size()])


@triton.jit
def _unpack_block(bits, pid, BLOCK: tl.constexpr):
    byte = tl.load(bits + pid.to(tl.int64) * (BLOCK // 8) + tl.arange(0, BLOCK // 8)).to(tl.int32)
    m = (byte[:, None] >> tl.arange(0, 8)[None, :]) & 1
    return tl.reshape(m, (BLOCK,))


@triton.jit
def _changed_bits_kernel(old, new, bits, counts, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    inb = offs < n
    a = tl.load(old + offs, mask=inb, other=0)
    b = tl.load(new + offs, mask=inb, other=0)
    m = (a != b).to(tl.int32)
    byte = tl.sum(tl.reshape(m, (BLOCK // 8, 8)) << tl.arange(0, 8)[None, :], axis=1)
    tl.store(bits + pid.to(tl.int64) * (BLOCK // 8) + tl.arange(0, BLOCK // 8), byte.to(tl.uint8))
    tl.store(counts + pid, tl.sum(m, axis=0))


@triton.jit
def _pack_kernel(new, bits, offsets, values, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = _unpack_block(bits, pid, BLOCK)
    pos = tl.load(offsets + pid) + (tl.cumsum(m, axis=0) - m).to(tl.int64)
    x = tl.load(new + offs, mask=offs < n, other=0)
    tl.store(values + pos, x, mask=(m == 1) & (offs < n))


@triton.jit
def _apply_kernel(old, bits, offsets, values, out, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    inb = offs < n
    m = _unpack_block(bits, pid, BLOCK)
    pos = tl.load(offsets + pid) + (tl.cumsum(m, axis=0) - m).to(tl.int64)
    changed = (m == 1) & inb
    v = tl.load(values + pos, mask=changed, other=0)
    a = tl.load(old + offs, mask=inb, other=0)
    tl.store(out + offs, tl.where(changed, v, a), mask=inb)


def _unpack(bits: torch.Tensor, n: int) -> torch.Tensor:
    shifts = torch.arange(8, device=bits.device, dtype=torch.uint8)
    return ((bits.view(-1, 1) >> shifts) & 1).bool().view(-1)[:n]


def changed_bits(old: torch.Tensor, new: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    """Write into ``bits`` (uint8, :func:`bitmap_bytes` long) which elements of flat ``new`` differ bitwise from
    ``old``; returns each block's changed count (int32)."""
    n = new.numel()
    if new.is_cuda:
        counts = torch.empty(triton.cdiv(n, BLOCK), dtype=torch.int32, device=new.device)
        _changed_bits_kernel[(counts.numel(),)](_as_int(old), _as_int(new), bits, counts, n, BLOCK=BLOCK)
        return counts
    changed = _as_int(old) != _as_int(new)
    padded = torch.zeros(bits.numel() * 8, dtype=torch.bool)
    padded[:n] = changed
    weights = 1 << torch.arange(8, dtype=torch.int32)
    bits.copy_((padded.view(-1, 8).to(torch.int32) * weights).sum(1).to(torch.uint8))
    return padded.view(-1, BLOCK).sum(1, dtype=torch.int32)


def block_offsets(block_counts: torch.Tensor) -> torch.Tensor:
    """Each block's first slot in the packed values (int64, exclusive prefix sum)."""
    return torch.cumsum(block_counts, 0, dtype=torch.int64) - block_counts


def pack_changed(new: torch.Tensor, bits: torch.Tensor, offsets: torch.Tensor, values: torch.Tensor) -> None:
    """Write ``new``'s elements the bitmap marks into ``values`` (same dtype), in element order."""
    n = new.numel()
    if new.is_cuda:
        _pack_kernel[(offsets.numel(),)](_as_int(new), bits, offsets, _as_int(values), n, BLOCK=BLOCK)
        return
    picked = new[_unpack(bits, n)]
    start = int(offsets[0])
    values[start : start + picked.numel()] = picked


def apply_changed(
    old: torch.Tensor, bits: torch.Tensor, offsets: torch.Tensor, values: torch.Tensor, out: torch.Tensor
) -> None:
    """``out`` = ``old`` with the elements the bitmap marks replaced by ``values`` in order; ``out`` may be ``old``."""
    n = out.numel()
    if out.is_cuda:
        _apply_kernel[(offsets.numel(),)](_as_int(old), bits, offsets, _as_int(values), _as_int(out), n, BLOCK=BLOCK)
        return
    mask = _unpack(bits, n)
    if out is not old:
        out.copy_(old)
    start = int(offsets[0])
    out[mask] = values[start : start + int(mask.sum())]
