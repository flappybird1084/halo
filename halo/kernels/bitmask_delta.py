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
_APPLY_BLOCKS_PER_PROGRAM = 4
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


class ShardTable:
    """One gather group's parameters as one block space: each parameter's whole blocks in order, so the group's
    bitmaps, block slots and payload are each parameter's laid end to end. ``held`` are the ``[world * size]`` gather
    outputs (rank ``r``'s shard at ``r * size``), ``new`` the flat gather input, the shards side by side."""

    def __init__(self, held: list[torch.Tensor], sizes: list[int]):
        device = held[0].device
        blocks = [triton.cdiv(size, BLOCK) for size in sizes]
        starts = [0]
        for count in blocks[:-1]:
            starts.append(starts[-1] + count)
        offsets = [0]
        for size in sizes[:-1]:
            offsets.append(offsets[-1] + size)
        self.held, self.sizes, self.blocks = held, sizes, blocks
        self.n_blocks = sum(blocks)
        self.key = tuple(buf.data_ptr() for buf in held)

        def table(values, dtype=torch.int64):
            return torch.tensor(values, dtype=dtype).to(device)

        self.block_param = torch.repeat_interleave(table(list(range(len(sizes))), torch.int32), table(blocks))
        self.first_block, self.size, self.in_offset = table(starts), table(sizes), table(offsets)
        self.held_addr = table(list(self.key))
        self.starts, self.offsets = starts, offsets

    def bitmap_bytes(self) -> int:
        return self.n_blocks * (BLOCK // 8)


@triton.jit
def _block_site(block_param, first_block, size, in_offset, g, BLOCK: tl.constexpr):
    p = tl.load(block_param + g)
    n = tl.load(size + p)
    loc = (g - tl.load(first_block + p)) * BLOCK + tl.arange(0, BLOCK)
    return p, n, loc, tl.load(in_offset + p)


@triton.jit
def _changed_bits_multi_kernel(
    held_addr,
    block_param,
    first_block,
    size,
    in_offset,
    new,
    bits,
    stats,
    n_blocks,
    rank,
    LIMIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    g = tl.program_id(0).to(tl.int64)
    p, n, loc, in_off = _block_site(block_param, first_block, size, in_offset, g, BLOCK)
    inb = loc < n
    old = tl.load(held_addr + p).to(tl.pointer_type(new.dtype.element_ty)) + rank * n
    a = tl.load(old + loc, mask=inb, other=0)
    b = tl.load(new + in_off + loc, mask=inb, other=0)
    m = (a != b).to(tl.int32)
    step = b.to(tl.int64) - a.to(tl.int64)
    far = ((m == 1) & ((step > LIMIT) | (step < -LIMIT))).to(tl.int32)
    byte = tl.sum(tl.reshape(m, (BLOCK // 8, 8)) << tl.arange(0, 8)[None, :], axis=1)
    tl.store(bits + g * (BLOCK // 8) + tl.arange(0, BLOCK // 8), byte.to(tl.uint8))
    tl.store(stats + g, tl.sum(m, axis=0))
    tl.store(stats + n_blocks + g, tl.sum(far, axis=0))


@triton.jit
def _pack_multi_kernel(
    held_addr,
    block_param,
    first_block,
    size,
    in_offset,
    new,
    bits,
    slots,
    narrow,
    whole,
    n_blocks,
    rank,
    LIMIT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    g = tl.program_id(0).to(tl.int64)
    p, n, loc, in_off = _block_site(block_param, first_block, size, in_offset, g, BLOCK)
    inb = loc < n
    m = _unpack_block(bits, g, BLOCK)
    changed = (m == 1) & inb
    old = tl.load(held_addr + p).to(tl.pointer_type(new.dtype.element_ty)) + rank * n
    a = tl.load(old + loc, mask=changed, other=0)
    b = tl.load(new + in_off + loc, mask=changed, other=0)
    step = b.to(tl.int64) - a.to(tl.int64)
    far = (changed & ((step > LIMIT) | (step < -LIMIT))).to(tl.int32)
    rank_in = (tl.cumsum(m, axis=0) - m).to(tl.int64)
    escape_rank = (tl.cumsum(far, axis=0) - far).to(tl.int64)
    narrow_start = tl.load(slots + g)
    escape_start = tl.load(slots + n_blocks + g)
    tl.store(narrow + narrow_start + rank_in, tl.where(far == 1, -128, step).to(tl.int8), mask=changed)
    tl.store(whole + escape_start + escape_rank, b, mask=far == 1)


@triton.jit
def _apply_multi_kernel(
    held_addr,
    block_param,
    first_block,
    size,
    in_offset,
    new,
    recv,
    recv_i8,
    recv_i64,
    recv_elem,
    n_blocks,
    rank,
    send_bytes,
    bits_bytes,
    head,
    BLOCK: tl.constexpr,
    PER: tl.constexpr,
):
    # PER blocks per program: more loads in flight per program, measured 16% faster than one block on SM120.
    source = tl.program_id(1).to(tl.int64)
    for i in tl.static_range(PER):
        g = tl.program_id(0).to(tl.int64) * PER + i
        if g < n_blocks:
            p, n, loc, in_off = _block_site(block_param, first_block, size, in_offset, g, BLOCK)
            inb = loc < n
            out = tl.load(held_addr + p).to(tl.pointer_type(new.dtype.element_ty)) + source * n
            if source == rank:
                tl.store(out + loc, tl.load(new + in_off + loc, mask=inb, other=0), mask=inb)
            else:
                base = source * send_bytes
                m = _unpack_block(recv + base, g, BLOCK)
                changed = (m == 1) & inb
                rank_in = (tl.cumsum(m, axis=0) - m).to(tl.int64)
                slot = (base + bits_bytes) // 8
                narrow_start = tl.load(recv_i64 + slot + g)
                escape_start = tl.load(recv_i64 + slot + n_blocks + g)
                step = tl.load(recv_i8 + base + head + narrow_start + rank_in, mask=changed, other=0).to(tl.int32)
                far = (changed & (step == -128)).to(tl.int32)
                escape_rank = (tl.cumsum(far, axis=0) - far).to(tl.int64)
                itemsize = recv_elem.dtype.element_ty.primitive_bitwidth // 8
                escaped = tl.load(
                    recv_elem + (base + head) // itemsize + escape_start + escape_rank, mask=far == 1, other=0
                )
                a = tl.load(out + loc, mask=changed, other=0)
                v = tl.where(far == 1, escaped, (a.to(tl.int64) + step.to(tl.int64)).to(a.dtype))
                tl.store(out + loc, v, mask=changed)


def _param_slots(table: ShardTable, slots: torch.Tensor, index: int) -> torch.Tensor:
    start = table.starts[index]
    return slots[:, start : start + table.blocks[index]]


def changed_bits_multi(table: ShardTable, rank: int, new: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    """:func:`changed_bits` of every parameter's rank-``rank`` shard against ``new``, in one launch on CUDA: int32
    ``[2, blocks]`` over the table's block space."""
    if new.is_cuda:
        stats = torch.empty(2, table.n_blocks, dtype=torch.int32, device=new.device)
        _changed_bits_multi_kernel[(table.n_blocks,)](
            table.held_addr,
            table.block_param,
            table.first_block,
            table.size,
            table.in_offset,
            _as_int(new),
            bits,
            stats,
            table.n_blocks,
            rank,
            LIMIT=NARROW_LIMIT,
            BLOCK=BLOCK,
        )
        return stats
    parts = []
    for buf, size, offset, start, count in zip(
        table.held, table.sizes, table.offsets, table.starts, table.blocks, strict=True
    ):
        segment = bits[start * (BLOCK // 8) : (start + count) * (BLOCK // 8)]
        parts.append(changed_bits(buf.view(-1, size)[rank], new[offset : offset + size], segment))
    return torch.cat(parts, dim=1)


def pack_changed_multi(
    table: ShardTable, rank: int, new: torch.Tensor, bits: torch.Tensor, slots: torch.Tensor, payload: torch.Tensor
) -> None:
    """:func:`pack_changed` of every parameter, ``slots`` int64 ``[2, blocks]`` over the table's block space."""
    narrow, whole = _payload_views(payload, new.element_size())
    if new.is_cuda:
        _pack_multi_kernel[(table.n_blocks,)](
            table.held_addr,
            table.block_param,
            table.first_block,
            table.size,
            table.in_offset,
            _as_int(new),
            bits,
            slots,
            narrow,
            whole,
            table.n_blocks,
            rank,
            LIMIT=NARROW_LIMIT,
            BLOCK=BLOCK,
        )
        return
    for index, (buf, size, offset, start, count) in enumerate(
        zip(table.held, table.sizes, table.offsets, table.starts, table.blocks, strict=True)
    ):
        segment = bits[start * (BLOCK // 8) : (start + count) * (BLOCK // 8)]
        pack_changed(
            buf.view(-1, size)[rank], new[offset : offset + size], segment, _param_slots(table, slots, index), payload
        )


def apply_changed_multi(
    table: ShardTable, rank: int, world: int, new: torch.Tensor, recv: torch.Tensor, send_bytes: int, head: int
) -> None:
    """Every held gather output rebuilt in place: rank ``rank``'s shard copied from ``new``, every other rank's
    changes applied from its ``send_bytes`` block of ``recv`` (bitmaps, then ``[2, blocks]`` int64 slots, then from
    ``head`` the change bytes and escaped values)."""
    bits_bytes = table.bitmap_bytes()
    if new.is_cuda:
        _apply_multi_kernel[(triton.cdiv(table.n_blocks, _APPLY_BLOCKS_PER_PROGRAM), world)](
            table.held_addr,
            table.block_param,
            table.first_block,
            table.size,
            table.in_offset,
            _as_int(new),
            recv,
            recv.view(torch.int8),
            recv.view(torch.int64),
            recv.view(_INT_VIEW[new.element_size()]),
            table.n_blocks,
            rank,
            send_bytes,
            bits_bytes,
            head,
            BLOCK=BLOCK,
            PER=_APPLY_BLOCKS_PER_PROGRAM,
            num_warps=4,
        )
        return
    for source in range(world):
        block = recv[source * send_bytes : (source + 1) * send_bytes]
        slots = block[bits_bytes:head].view(torch.int64).view(2, -1)
        for index, (buf, size, offset, start, count) in enumerate(
            zip(table.held, table.sizes, table.offsets, table.starts, table.blocks, strict=True)
        ):
            row = buf.view(world, size)[source]
            if source == rank:
                row.copy_(new[offset : offset + size])
                continue
            segment = block[start * (BLOCK // 8) : (start + count) * (BLOCK // 8)]
            apply_changed(row, segment, _param_slots(table, slots, index), block[head:], row)
