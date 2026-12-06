"""FSDP2 all-gather that sends only the weights that changed since the last gather (``HALO_DELTA_WEIGHT_ALLGATHER``).

Every rank keeps its last gathered copy of a ZeRO-2 group (the storage FSDP2 frees at reshard), so the next gather
needs from each rank only the elements of its shard that differ bitwise from that copy: a bitmap and the changed
values. Each rank rebuilds the others' shards from its own copy, so the gathered weights are bit for bit what a dense
gather gives. A bf16 AdamW step with stochastic rounding changes about a sixth to a quarter of the weights at lr 1e-5.
A group with no held copy (the first gather), or whose changes would cost about as much, gathers dense."""

from __future__ import annotations

import logging

import torch
import torch.distributed as dist
from torch.distributed.fsdp._fully_shard._fsdp_api import AllGather

from halo.env import env_flag
from halo.hardware import is_consumer_blackwell_gpu
from halo.kernels.bitmask_delta import (
    apply_changed,
    bitmap_bytes,
    block_offsets,
    changed_bits,
    pack_changed,
)
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

DELTA_WEIGHT_ALLGATHER_ENV = "HALO_DELTA_WEIGHT_ALLGATHER"
# A delta gather whose bytes reach this fraction of the dense gather's runs dense instead.
DENSE_FRACTION = 0.9
_LOGGED_GATHERS = {1, 2, 3, 5, 10, 20, 50, 100}


def delta_weight_all_gather_enabled() -> bool:
    """On by default on SM12x (RTX PRO 6000), whose GPUs share only PCIe; elsewhere NVLink makes the dense gather
    cheaper than the bitmap passes."""
    return env_flag(DELTA_WEIGHT_ALLGATHER_ENV, is_consumer_blackwell_gpu())


def supports_delta_weight_all_gather(fsdp_params: list) -> bool:
    """Whether a group's gather input is each parameter's own shard, rows on dim 0, so the gathered buffer is the
    ranks' shards side by side: a 2- or 4-byte dtype, no mixed-precision cast, tensor-subclass hook, TP or offload."""
    return bool(fsdp_params) and all(
        fsdp_param.fsdp_placement.dim == 0
        and not fsdp_param.is_dtensor
        and not fsdp_param.offload_to_cpu
        and fsdp_param.param_dtype in (None, fsdp_param.orig_dtype)
        and fsdp_param.orig_dtype.itemsize in (2, 4)
        and not hasattr(fsdp_param._sharded_local_tensor, "fsdp_pre_all_gather")
        for fsdp_param in fsdp_params
    )


def _keep_gathered_storage(fsdp_param) -> None:
    """Reshard re-registers the sharded parameter but keeps the gathered buffer, which the next gather diffs against;
    ZeRO-2 holds it through every forward and backward anyway."""
    fsdp_param.free_unsharded_param = lambda: None


class DeltaWeightAllGather(AllGather):
    """One ZeRO-2 group's all-gather: dense the first time, then each rank's changed elements against the held copy."""

    def __init__(self, fsdp_params: list, name: str):
        self.fsdp_params = fsdp_params
        self.name = name
        self.armed = False
        self.supported: bool | None = None  # resolved at the first gather, once FSDP2 has set the dtypes
        self.stats = {"dense": 0, "delta": 0, "changed": 0, "elements": 0}

    def allocate(self, size, *, dtype, device):
        return torch.empty(*size, dtype=dtype, device=device)

    def __call__(self, output_tensor, input_tensor, group, async_op=False):
        if self.supported is None:
            self.supported = supports_delta_weight_all_gather(self.fsdp_params)
            if self.supported:
                for fsdp_param in self.fsdp_params:
                    _keep_gathered_storage(fsdp_param)
        if not self.supported:
            return self._dense(output_tensor, input_tensor, group)
        world, rank = group.size(), group.rank()
        sizes = [fsdp_param.padded_sharded_param_size.numel() for fsdp_param in self.fsdp_params]
        if not self.armed:
            self.armed = True
            return self._dense(output_tensor, input_tensor, group)
        # Whether a rank still holds its copy is rank-local, so it rides on the count exchange as a -1: every rank
        # then takes the same path.
        held = self._held(world, sizes, input_tensor)
        bit_sizes = [bitmap_bytes(size) for size in sizes]
        bits = torch.empty(sum(bit_sizes), dtype=torch.uint8, device=input_tensor.device)
        offsets = []
        if held is None:
            local = torch.full((len(sizes),), -1, dtype=torch.int64, device=input_tensor.device)
        else:
            totals = []
            for buf, size, n, b in zip(held, sizes, input_tensor.split(sizes), bits.split(bit_sizes), strict=True):
                counts = changed_bits(buf.view(world, size)[rank], n, b)
                offsets.append(block_offsets(counts))
                totals.append(counts.sum(dtype=torch.int64))
            local = torch.stack(totals)
        every = torch.empty(world * len(sizes), dtype=torch.int64, device=local.device)
        dist.all_gather_into_tensor(every, local, group=group)
        counts = every.view(world, len(sizes)).tolist()
        if any(count < 0 for row in counts for count in row):
            return self._dense(output_tensor, input_tensor, group)
        itemsize = input_tensor.element_size()
        most = max(sum(row) for row in counts)
        # Payload: the bitmaps, each block's first slot in the values (so a receiver needs no scan), the values.
        blocks = sum(offs.numel() for offs in offsets)
        head = bits.numel() + 8 * blocks
        send_bytes = -(-(head + most * itemsize) // 16) * 16  # each rank's block starts aligned for its int64 slots
        if send_bytes >= DENSE_FRACTION * input_tensor.numel() * itemsize:
            return self._dense(output_tensor, input_tensor, group)
        self._record(sum(map(sum, counts)), world * input_tensor.numel())
        send = torch.empty(send_bytes, dtype=torch.uint8, device=input_tensor.device)
        send[: bits.numel()] = bits
        slots = send[bits.numel() : head].view(torch.int64)
        values = send[head:].view(input_tensor.dtype)
        block_sizes = [offs.numel() for offs in offsets]
        start = 0
        for n, b, offs, slot, count in zip(
            input_tensor.split(sizes),
            bits.split(bit_sizes),
            offsets,
            slots.split(block_sizes),
            counts[rank],
            strict=True,
        ):
            torch.add(offs, start, out=slot)
            pack_changed(n, b, slot, values)
            start += count
        recv = torch.empty(world * send_bytes, dtype=torch.uint8, device=input_tensor.device)
        dist.all_gather_into_tensor(recv, send, group=group)
        out = output_tensor.view(world, -1)
        for source in range(world):
            if source == rank:
                out[source].copy_(input_tensor)
                continue
            block = recv[source * send_bytes : (source + 1) * send_bytes]
            src_slots = block[bits.numel() : head].view(torch.int64).split(block_sizes)
            src_values = block[head:].view(input_tensor.dtype)
            for buf, size, b, slot, dst in zip(
                held, sizes, block[: bits.numel()].split(bit_sizes), src_slots, out[source].split(sizes), strict=True
            ):
                apply_changed(buf.view(world, size)[source], b, slot, src_values, dst)
        return None

    def _held(self, world: int, sizes: list[int], input_tensor: torch.Tensor) -> list[torch.Tensor] | None:
        """The buffers the last gather filled, or None when this rank has none to diff against: a parameter re-created
        since, or a freed buffer."""
        if sum(sizes) != input_tensor.numel():
            return None
        held = []
        for fsdp_param, size in zip(self.fsdp_params, sizes, strict=True):
            outputs = getattr(fsdp_param, "all_gather_outputs", [])
            if len(outputs) != 1:
                return None
            buf = outputs[0]
            if (
                buf.numel() != world * size
                or buf.dtype != input_tensor.dtype
                or buf.untyped_storage().nbytes() < buf.numel() * buf.element_size()
            ):
                return None
            held.append(buf)
        return held

    def _dense(self, output_tensor, input_tensor, group):
        self.stats["dense"] += 1
        dist.all_gather_into_tensor(output_tensor, input_tensor, group=group)
        return None

    def _record(self, changed: int, elements: int) -> None:
        stats = self.stats
        stats["delta"] += 1
        stats["changed"] += changed
        stats["elements"] += elements
        if stats["delta"] in _LOGGED_GATHERS and is_global_main_process():
            logger.info(
                f"Delta weight all-gather {self.name}: gather {stats['delta']}, {changed / elements:.1%} of weights "
                f"changed ({stats['changed'] / stats['elements']:.1%} over all delta gathers)"
            )
