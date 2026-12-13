"""Changed-element bitmaps between two flat buffers of one 2- or 4-byte dtype: one bit per element (bit ``i % 8`` of
byte ``i // 8``), the changes packed in order, and the inverse that writes them over an old copy. Each change is one
signed byte, its step from the old bit pattern (the difference of the integer views); a step past 127 writes the
escape byte -128 and its whole value to a second region. Both are exact. Triton on CUDA, the same layout in torch
elsewhere."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

BLOCK = 1024  # elements per program and per bitmap block of BLOCK // 8 bytes
NARROW_LIMIT = 127  # largest bit-pattern step a one-byte change carries
ESCAPE = -128  # the byte of a change whose whole value sits in the escape region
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
def _changed_bits_kernel(old, new, bits, stats, n, n_blocks, LIMIT: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    inb = offs < n
    a = tl.load(old + offs, mask=inb, other=0)
    b = tl.load(new + offs, mask=inb, other=0)
    m = (a != b).to(tl.int32)
    step = b.to(tl.int64) - a.to(tl.int64)
    far = ((m == 1) & ((step > LIMIT) | (step < -LIMIT))).to(tl.int32)
    byte = tl.sum(tl.reshape(m, (BLOCK // 8, 8)) << tl.arange(0, 8)[None, :], axis=1)
    tl.store(bits + pid.to(tl.int64) * (BLOCK // 8) + tl.arange(0, BLOCK // 8), byte.to(tl.uint8))
    tl.store(stats + pid, tl.sum(m, axis=0))
    tl.store(stats + n_blocks + pid, tl.sum(far, axis=0))


@triton.jit
def _pack_kernel(old, new, bits, slots, narrow, whole, n, n_blocks, LIMIT: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    inb = offs < n
    m = _unpack_block(bits, pid, BLOCK)
    changed = (m == 1) & inb
    a = tl.load(old + offs, mask=inb, other=0)
    b = tl.load(new + offs, mask=inb, other=0)
    step = b.to(tl.int64) - a.to(tl.int64)
    far = (changed & ((step > LIMIT) | (step < -LIMIT))).to(tl.int32)
    rank = (tl.cumsum(m, axis=0) - m).to(tl.int64)
    escape_rank = (tl.cumsum(far, axis=0) - far).to(tl.int64)
    narrow_start = tl.load(slots + pid)
    escape_start = tl.load(slots + n_blocks + pid)
    tl.store(narrow + narrow_start + rank, tl.where(far == 1, -128, step).to(tl.int8), mask=changed)
    tl.store(whole + escape_start + escape_rank, b, mask=far == 1)


@triton.jit
def _apply_kernel(old, bits, slots, narrow, whole, out, n, n_blocks, IN_PLACE: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    inb = offs < n
    m = _unpack_block(bits, pid, BLOCK)
    changed = (m == 1) & inb
    rank = (tl.cumsum(m, axis=0) - m).to(tl.int64)
    narrow_start = tl.load(slots + pid)
    escape_start = tl.load(slots + n_blocks + pid)
    step = tl.load(narrow + narrow_start + rank, mask=changed, other=0).to(tl.int32)
    far = (changed & (step == -128)).to(tl.int32)
    escape_rank = (tl.cumsum(far, axis=0) - far).to(tl.int64)
    # In place, an unchanged element is already right: only the changed ones are read and written.
    a = tl.load(old + offs, mask=changed if IN_PLACE else inb, other=0)
    escaped = tl.load(whole + escape_start + escape_rank, mask=far == 1, other=0)
    v = tl.where(far == 1, escaped, (a.to(tl.int64) + step.to(tl.int64)).to(a.dtype))
    if IN_PLACE:
        tl.store(out + offs, v, mask=changed)
    else:
        tl.store(out + offs, tl.where(changed, v, a), mask=inb)


def _unpack(bits: torch.Tensor, n: int) -> torch.Tensor:
    shifts = torch.arange(8, device=bits.device, dtype=torch.uint8)
    return ((bits.view(-1, 1) >> shifts) & 1).bool().view(-1)[:n]


def _padded(t: torch.Tensor, n_blocks: int) -> torch.Tensor:
    out = torch.zeros(n_blocks * BLOCK, dtype=t.dtype, device=t.device)
    out[: t.numel()] = t
    return out.view(n_blocks, BLOCK)


def changed_bits(old: torch.Tensor, new: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    """Write into ``bits`` (uint8, :func:`bitmap_bytes` long) which elements of flat ``new`` differ bitwise from
    ``old``; returns each block's changed count and how many of those step past one byte (int32 ``[2, blocks]``)."""
    n = new.numel()
    n_blocks = triton.cdiv(n, BLOCK)
    if new.is_cuda:
        stats = torch.empty(2, n_blocks, dtype=torch.int32, device=new.device)
        _changed_bits_kernel[(n_blocks,)](
            _as_int(old), _as_int(new), bits, stats, n, n_blocks, LIMIT=NARROW_LIMIT, BLOCK=BLOCK
        )
        return stats
    a, b = _as_int(old).long(), _as_int(new).long()
    changed = _padded(a != b, n_blocks)
    far = _padded((a != b) & ((b - a).abs() > NARROW_LIMIT), n_blocks)
    weights = 1 << torch.arange(8, dtype=torch.int32)
    bits.copy_((changed.view(-1, 8).to(torch.int32) * weights).sum(1).to(torch.uint8))
    return torch.stack((changed.sum(1, dtype=torch.int32), far.sum(1, dtype=torch.int32)))


def block_slots(stats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Each block's first change byte and first escaped value counted from the buffer's own start (int64
    ``[2, blocks]``), and the buffer's totals ``[change bytes, escaped values]`` (a view of the last scan column)."""
    counts = stats.to(torch.int64)
    ends = torch.cumsum(counts, 1)
    return ends - counts, ends[:, -1]


def _payload_views(payload: torch.Tensor, itemsize: int) -> tuple[torch.Tensor, torch.Tensor]:
    return payload.view(torch.int8), payload.view(_INT_VIEW[itemsize])


def pack_changed(
    old: torch.Tensor, new: torch.Tensor, bits: torch.Tensor, slots: torch.Tensor, payload: torch.Tensor
) -> None:
    """Write ``new``'s changes against ``old`` the bitmap marks into ``payload`` (uint8, ``itemsize``-aligned, a
    multiple of ``itemsize`` long), in element order: block ``i``'s change bytes from byte ``slots[0, i]``, its
    escaped values from element ``slots[1, i]`` of the payload read as the integer view."""
    n, itemsize = new.numel(), new.element_size()
    narrow, whole = _payload_views(payload, itemsize)
    if new.is_cuda:
        _pack_kernel[(slots.shape[1],)](
            _as_int(old), _as_int(new), bits, slots, narrow, whole, n, slots.shape[1], LIMIT=NARROW_LIMIT, BLOCK=BLOCK
        )
        return
    a, b = _as_int(old).long(), _as_int(new).long()
    mask = _unpack(bits, n)
    for block, (narrow_start, escape_start) in enumerate(zip(*slots.tolist(), strict=True)):
        lo, hi = block * BLOCK, min((block + 1) * BLOCK, n)
        picked = mask[lo:hi]
        steps = (b[lo:hi] - a[lo:hi])[picked]
        far = steps.abs() > NARROW_LIMIT
        narrow[narrow_start : narrow_start + steps.numel()] = torch.where(far, ESCAPE, steps).to(torch.int8)
        escaped = b[lo:hi][picked][far].to(whole.dtype)
        whole[escape_start : escape_start + escaped.numel()] = escaped


def apply_changed(
    old: torch.Tensor, bits: torch.Tensor, slots: torch.Tensor, payload: torch.Tensor, out: torch.Tensor
) -> None:
    """``out`` = ``old`` with the elements the bitmap marks rebuilt from ``payload``; ``out`` may be ``old``."""
    n, itemsize = out.numel(), out.element_size()
    narrow, whole = _payload_views(payload, itemsize)
    if out.is_cuda:
        _apply_kernel[(slots.shape[1],)](
            _as_int(old),
            bits,
            slots,
            narrow,
            whole,
            _as_int(out),
            n,
            slots.shape[1],
            IN_PLACE=old.data_ptr() == out.data_ptr(),
            BLOCK=BLOCK,
        )
        return
    a = _as_int(old).long()
    rebuilt = a.clone()
    mask = _unpack(bits, n)
    for block, (narrow_start, escape_start) in enumerate(zip(*slots.tolist(), strict=True)):
        lo, hi = block * BLOCK, min((block + 1) * BLOCK, n)
        picked = mask[lo:hi]
        steps = narrow[narrow_start : narrow_start + int(picked.sum())].long()
        far = steps == ESCAPE
        values = a[lo:hi][picked] + steps
        values[far] = whole[escape_start : escape_start + int(far.sum())].long()
        rebuilt[lo:hi][picked] = values
    _as_int(out).copy_(rebuilt.to(_as_int(out).dtype))
