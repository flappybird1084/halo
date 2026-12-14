"""FSDP2 all-gather that sends only the weights that changed since the last gather (``HALO_DELTA_WEIGHT_ALLGATHER``).

Every rank keeps its last gathered copy of a ZeRO-2 group (the storage FSDP2 frees at reshard), so the next gather
needs from each rank only the elements of its shard that differ bitwise from that copy: a bitmap and the changes,
one byte each (the step of the bit pattern), with a whole value for a step past one byte. Each rank rebuilds the others' shards from its own copy, so the gathered weights are bit for bit what a dense
gather gives. A bf16 AdamW step with stochastic rounding changes about a sixth to a quarter of the weights at lr 1e-5.
A group with no held copy (the first gather), or whose changes would cost about as much, gathers dense. Keeping copies
past the backward is held to a memory budget (:class:`HeldCopyBudget`), so a run never outgrows the dense one where the
GPU is nearly full."""

from __future__ import annotations

import logging

import torch
import torch.distributed as dist
from torch.distributed.fsdp._fully_shard import _fsdp_param_group
from torch.distributed.fsdp._fully_shard._fsdp_api import AllGather

from halo.env import env_flag, env_float
from halo.hardware import is_consumer_blackwell_gpu
from halo.kernels.bitmask_delta import ShardTable, apply_changed_multi, changed_bits_multi, pack_changed_multi
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

DELTA_WEIGHT_ALLGATHER_ENV = "HALO_DELTA_WEIGHT_ALLGATHER"
# A delta gather whose bytes reach this fraction of the dense gather's runs dense instead.
DENSE_FRACTION = 0.9
_LOGGED_GATHERS = {1, 2, 3, 5, 10, 20, 50, 100}
DELTA_WEIGHT_ALLGATHER_RESERVE_ENV = "HALO_DELTA_WEIGHT_ALLGATHER_RESERVE_GIB"
_FSDP_COPY_OUT = _fsdp_param_group.foreach_all_gather_copy_out

# Each delta gather by its group's first parameter, which FSDP2's copy-out is handed.
DELTA_WEIGHT_ALLGATHER_PREFETCH_ENV = "HALO_DELTA_WEIGHT_ALLGATHER_PREFETCH"
_in_place_groups: dict[int, DeltaWeightAllGather] = {}


def delta_weight_all_gather_enabled() -> bool:
    """On by default on SM12x (RTX PRO 6000), whose GPUs share only PCIe; elsewhere NVLink makes the dense gather
    cheaper than the bitmap passes."""
    return env_flag(DELTA_WEIGHT_ALLGATHER_ENV, is_consumer_blackwell_gpu())


def delta_weight_all_gather_prefetch_enabled() -> bool:
    """On by default: a unit whose held copy is gone gathers dense, which at long rows outlasts a unit's compute, so
    its gather starts two units early. Units that gather deltas keep FSDP2's order: an early delta gather's count
    exchange would stall the host behind the previous unit's payload."""
    return env_flag(DELTA_WEIGHT_ALLGATHER_PREFETCH_ENV, True)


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


def delta_weight_all_gather_reserve_gib() -> float:
    """GiB of the GPU held copies never eat into, for the caching allocator's slack."""
    return env_float(DELTA_WEIGHT_ALLGATHER_RESERVE_ENV, 8.0)


class HeldCopyBudget:
    """Which groups keep their gathered copy at their post-backward reshard. A kept copy costs its bytes over a dense
    run until the next gather, and the rest of the backward still allocates the remaining groups' gradient shards and
    one group's unsharded gradient twice over (``coming``). A group keeps its copy when either test holds:

    - dense level: allocated memory plus ``coming`` stays within the allocation when the step's first group decided,
      before any copy was kept, so the run allocates no more than the dense one would from there on;
    - free room: the caching allocator's reserved memory plus ``coming`` stays within the GPU's capacity less
      ``HALO_DELTA_WEIGHT_ALLGATHER_RESERVE_GIB``. Reserved memory is what can run out, fragmentation included, so a
      copy kept on this test cannot push the rank out of memory.

    Decisions are rank-local: a rank that frees a copy makes the whole group gather dense next
    (see :meth:`DeltaWeightAllGather._held`)."""

    def __init__(self, allocated=None, reserved=None, capacity: int | None = None):
        self.allocated = allocated if allocated is not None else torch.cuda.memory_allocated
        self.reserved = reserved if reserved is not None else torch.cuda.memory_reserved
        self.capacity = capacity
        self.groups: list[DeltaWeightAllGather] = []
        self.anchor: int | None = None
        self.decided: set[int] = set()

    def start_step(self) -> None:
        self.anchor = None
        self.decided.clear()

    def keep(self, comm: DeltaWeightAllGather) -> bool:
        if self.capacity is None and not torch.cuda.is_available():
            return True
        now = self.allocated()
        if self.anchor is None:
            self.anchor = now
        self.decided.add(id(comm))
        rest = [other for other in self.groups if id(other) not in self.decided]
        coming = sum(other.shard_bytes for other in rest) + 2 * max((other.held_bytes for other in rest), default=0)
        capacity = self.capacity if self.capacity is not None else torch.cuda.mem_get_info()[1]
        room = capacity - int(delta_weight_all_gather_reserve_gib() * 2**30)
        return now + coming <= self.anchor or self.reserved() + coming <= room


def _copy_out_unless_filled(all_gather_result, fsdp_params, group) -> None:
    """FSDP2's copy-out, except after a delta gather that rebuilt the gather outputs in place: then only the wait on
    the rebuild."""
    comm = _in_place_groups.get(id(fsdp_params[0])) if fsdp_params else None
    if comm is None or not comm.filled_in_place:
        _FSDP_COPY_OUT(all_gather_result, fsdp_params, group)
        return
    comm.filled_in_place = False
    # Waiting on the gather's own event left the forward reading half-rebuilt weights on 2 GPUs; an event recorded
    # right after the rebuild orders it.
    if comm.filled_event is not None:
        torch.cuda.current_stream().wait_event(comm.filled_event)
        comm.filled_event = None
    elif all_gather_result.all_gather_event is not None:
        torch.accelerator.current_stream().wait_event(all_gather_result.all_gather_event)
    if isinstance(all_gather_result.all_gather_work, dist.distributed_c10d.Work):
        all_gather_result.all_gather_work.wait()


def patch_fsdp_all_gather_copy_out() -> None:
    """Route FSDP2's all-gather copy-out through :func:`_copy_out_unless_filled`; idempotent."""
    _fsdp_param_group.foreach_all_gather_copy_out = _copy_out_unless_filled


def _escape_base(changed: int) -> int:
    """Byte where a rank's escaped values start: after its ``changed`` change bytes, 16-aligned."""
    return -(-changed // 16) * 16


class DeltaWeightAllGather(AllGather):
    """One ZeRO-2 group's all-gather: dense the first time, then each rank's changed elements against the held copy."""

    def __init__(self, fsdp_params: list, name: str, budget: HeldCopyBudget):
        self.fsdp_params = fsdp_params
        self.name = name
        self.budget = budget
        budget.groups.append(self)
        self.armed = False
        self.supported: bool | None = None  # resolved at the first gather, once FSDP2 has set the dtypes
        self.held_bytes = 0
        self.shard_bytes = 0
        self._keeping: bool | None = None  # this reshard's decision, made at its first parameter
        self._freed = 0
        self._table: ShardTable | None = None
        self.filled_in_place = False  # this gather rebuilt the held buffers, so FSDP2's copy-out must not run
        self.filled_event: torch.cuda.Event | None = None  # recorded after the in-place rebuild, on CUDA
        _in_place_groups[id(fsdp_params[0])] = self
        self.stats = {"dense": 0, "delta": 0, "sent": 0, "dense_bytes": 0, "kept": 0, "freed": 0}

    def allocate(self, size, *, dtype, device):
        return torch.empty(*size, dtype=dtype, device=device)

    def __call__(self, output_tensor, input_tensor, group, async_op=False):
        if self.filled_in_place:
            raise RuntimeError(
                f"Delta weight all-gather {self.name}: the last in-place gather was never waited on through FSDP2's "
                "copy-out, so the held weights may have been overwritten from the gather buffer. Call "
                "patch_fsdp_all_gather_copy_out before the first unshard, or unset HALO_DELTA_WEIGHT_ALLGATHER."
            )
        self.budget.start_step()
        if self.supported is None:
            self.supported = supports_delta_weight_all_gather(self.fsdp_params)
            if self.supported:
                world, itemsize = group.size(), input_tensor.element_size()
                self.shard_bytes = input_tensor.numel() * itemsize
                self.held_bytes = world * self.shard_bytes
                for fsdp_param in self.fsdp_params:
                    self._hold_at_reshard(fsdp_param)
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
        if held is None:
            local = torch.full((2,), -1, dtype=torch.int64, device=input_tensor.device)
        else:
            table = self._shard_table(held, sizes)
            bits = torch.empty(table.bitmap_bytes(), dtype=torch.uint8, device=input_tensor.device)
            stats = changed_bits_multi(table, rank, input_tensor, bits).to(torch.int64)
            ends = torch.cumsum(stats, 1)
            local = ends[:, -1].contiguous()
        every = torch.empty(world * 2, dtype=torch.int64, device=local.device)
        dist.all_gather_into_tensor(every, local, group=group)
        counts = every.view(world, 2).tolist()
        if any(count < 0 for pair in counts for count in pair):
            return self._dense(output_tensor, input_tensor, group)
        itemsize = input_tensor.element_size()
        # Payload: the bitmaps, each block's first change byte and first escaped value (so a receiver needs no scan),
        # every change byte, then the escaped values.
        head = bits.numel() + 16 * table.n_blocks
        most = max(_escape_base(changed) + itemsize * escaped for changed, escaped in counts)
        send_bytes = -(-(head + most) // 16) * 16  # each rank's block starts aligned for its int64 slots
        if send_bytes >= DENSE_FRACTION * input_tensor.numel() * itemsize:
            return self._dense(output_tensor, input_tensor, group)
        self._record(world * send_bytes, world * input_tensor.numel() * itemsize)
        send = torch.empty(send_bytes, dtype=torch.uint8, device=input_tensor.device)
        send[: bits.numel()] = bits
        slots = send[bits.numel() : head].view(torch.int64).view(2, -1)
        torch.sub(ends[0], stats[0], out=slots[0])
        torch.sub(ends[1], stats[1], out=slots[1])
        slots[1] += _escape_base(counts[rank][0]) // itemsize
        pack_changed_multi(table, rank, input_tensor, bits, slots, send[head:])
        recv = torch.empty(world * send_bytes, dtype=torch.uint8, device=input_tensor.device)
        dist.all_gather_into_tensor(recv, send, group=group)
        # The held buffers are the parameters' gather outputs: rebuilt in place, they need no copy-out.
        with torch.autograd._unsafe_preserve_version_counter(tuple(held)):
            apply_changed_multi(table, rank, world, input_tensor, recv, send_bytes, head)
        if input_tensor.is_cuda:
            self.filled_event = torch.cuda.Event()
            self.filled_event.record()
        self.filled_in_place = True
        return None

    def holds_copy(self) -> bool:
        """Whether this rank's next gather can send deltas: armed, supported and still holding every gathered buffer."""
        if not (self.armed and self.supported):
            return False
        for fsdp_param in self.fsdp_params:
            outputs = getattr(fsdp_param, "all_gather_outputs", [])
            if (
                len(outputs) != 1
                or outputs[0].untyped_storage().nbytes() < outputs[0].numel() * outputs[0].element_size()
            ):
                return False
        return True

    def _hold_at_reshard(self, fsdp_param) -> None:
        """Reshard re-registers the sharded parameter and, unless the budget says no, keeps the gathered buffer."""
        free = fsdp_param.free_unsharded_param

        def free_unless_kept() -> None:
            if self._keeping is None:
                self._keeping = self.budget.keep(self)
                self.stats["kept" if self._keeping else "freed"] += 1
            if not self._keeping:
                free()
            self._freed += 1
            if self._freed == len(self.fsdp_params):
                self._keeping, self._freed = None, 0

        fsdp_param.free_unsharded_param = free_unless_kept

    def _shard_table(self, held: list[torch.Tensor], sizes: list[int]) -> ShardTable:
        """The group's block table, rebuilt only when a held buffer moved."""
        key = tuple(buf.data_ptr() for buf in held)
        if self._table is None or self._table.key != key:
            self._table = ShardTable(held, sizes)
        return self._table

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

    def _record(self, sent: int, dense: int) -> None:
        stats = self.stats
        stats["delta"] += 1
        stats["sent"] += sent
        stats["dense_bytes"] += dense
        if stats["delta"] in _LOGGED_GATHERS and is_global_main_process():
            logger.info(
                f"Delta weight all-gather {self.name}: gather {stats['delta']} moved {sent / dense:.1%} of the dense "
                f"bytes ({stats['sent'] / stats['dense_bytes']:.1%} over all delta gathers)"
            )
