"""FSDP2 all-gather and reduce-scatter of an input embedding's used rows only (``HALO_SPARSE_EMBEDDING_COMM``).

A step looks up a few thousand of a large vocabulary's rows, so its embedding gradient is zero on every other row and
the forward reads no other row. The embedding becomes its own FSDP2 shard group, and before each forward its ranks
agree on the union of the token ids they will look up (one all-reduce of a vocabulary-sized byte mask). The group's
all-gather then moves only those rows, each owner packing its rows into one padded block, and fills the rest of the
gathered weight with zeros; its reduce-scatter sends each owner only those rows' gradients, in the owner's chunk of the
collective as the dense reduce-scatter would, and writes zeros to the shard's other rows. Rows the step uses get the
same values as the dense collectives give; every other row's gradient is zero either way. When the union fills most
of a shard, both collectives run dense."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import FSDPModule
from torch.distributed.fsdp._fully_shard._fsdp_api import AllGather, ReduceScatter

from halo.env import env_flag
from halo.hardware import is_consumer_blackwell_gpu

SPARSE_EMBEDDING_COMM_ENV = "HALO_SPARSE_EMBEDDING_COMM"
# Packed rows per owner at or above this fraction of a shard run the dense collective: the packing gains too little.
DENSE_FRACTION = 0.75


def sparse_embedding_comm_enabled() -> bool:
    """On by default on SM12x (RTX PRO 6000), whose GPUs share only PCIe; elsewhere NVLink makes the dense collectives
    of an embedding cheaper than the per-step id agreement."""
    return env_flag(SPARSE_EMBEDDING_COMM_ENV, is_consumer_blackwell_gpu())


@dataclass
class _RowPlan:
    """The step's used rows: ``rows`` (sorted global ids), their owners' packed slots, and per-owner counts."""

    rows: torch.Tensor  # [U] global row ids, sorted
    slot: torch.Tensor  # [U] position of each row in the [world * per_owner] packed buffer
    counts: list[int]  # rows per owner
    per_owner: int  # padded rows per owner


@dataclass
class SparseEmbeddingState:
    """Shared by one embedding's pre-forward hook, all-gather and reduce-scatter."""

    num_rows: int
    dim: int
    group: dist.ProcessGroup
    gathered: torch.Tensor | None = None  # [num_rows] bool: rows the current unsharded weight holds
    pending: torch.Tensor | None = None  # [num_rows] bool: rows looked up since the last reduce-scatter
    plan: _RowPlan | None = None  # plan of ``gathered`` (None: dense)
    reduce_plan: _RowPlan | None = None  # plan of ``pending``, made before backward so the reduce never syncs
    ready: torch.cuda.Event | None = None  # the plans' device work, which FSDP2's side streams must wait for
    stats: dict = field(
        default_factory=lambda: {"sparse_gathers": 0, "dense_gathers": 0, "sparse_reduces": 0, "dense_reduces": 0}
    )

    @property
    def rows_per_shard(self) -> int:
        world = self.group.size()
        return -(-self.num_rows // world)

    def plan_for(self, mask: torch.Tensor) -> _RowPlan | None:
        """The packing of ``mask``'s rows, or None when the dense collective moves about as few bytes. ``mask`` is
        identical on every rank, so every rank returns the same choice."""
        world, per_shard = self.group.size(), self.rows_per_shard
        rows = mask.nonzero().view(-1)
        owner = torch.div(rows, per_shard, rounding_mode="floor")
        counts_t = torch.bincount(owner, minlength=world)
        counts = counts_t.tolist()
        per_owner = max(max(counts), 1)
        if per_owner >= DENSE_FRACTION * per_shard:
            return None
        start = torch.cumsum(counts_t, 0) - counts_t
        slot = owner * per_owner + (torch.arange(rows.numel(), device=rows.device) - start[owner])
        return _RowPlan(rows=rows, slot=slot, counts=counts, per_owner=per_owner)


class SparseEmbeddingAllGather(AllGather):
    """Gathers only the plan's rows of a one-embedding shard group; the other rows of the output are zero."""

    def __init__(self, state: SparseEmbeddingState):
        self.state = state

    def allocate(self, size, *, dtype, device):
        return torch.empty(*size, dtype=dtype, device=device)

    def __call__(self, output_tensor, input_tensor, group, async_op=False):
        state, plan = self.state, self.state.plan
        if state.ready is not None:
            torch.cuda.current_stream().wait_event(state.ready)
        if plan is None:
            state.stats["dense_gathers"] += 1
            return dist.all_gather_into_tensor(output_tensor, input_tensor, group=group, async_op=async_op)
        state.stats["sparse_gathers"] += 1
        rank, world, per_shard = group.rank(), group.size(), state.rows_per_shard
        shard = input_tensor.view(per_shard, state.dim)
        lo = sum(plan.counts[:rank])
        mine = plan.rows[lo : lo + plan.counts[rank]] - rank * per_shard
        send = shard.new_zeros(plan.per_owner, state.dim)
        send[: mine.numel()] = shard.index_select(0, mine)
        recv = shard.new_empty(world * plan.per_owner, state.dim)
        dist.all_gather_into_tensor(recv, send, group=group)
        full = output_tensor.view(world * per_shard, state.dim)
        full.zero_()
        full.index_copy_(0, plan.rows, recv.index_select(0, plan.slot))
        return None


class SparseEmbeddingReduceScatter(ReduceScatter):
    """Reduce-scatters only the rows looked up since the last reduce; every other row of the output is zero."""

    def __init__(self, state: SparseEmbeddingState):
        self.state = state

    def allocate(self, size, *, dtype, device):
        return torch.empty(*size, dtype=dtype, device=device)

    def __call__(self, output_tensor, input_tensor, group, op, async_op=False):
        state = self.state
        plan = state.reduce_plan if state.pending is not None else None
        state.pending, state.reduce_plan = None, None
        if plan is None:
            state.stats["dense_reduces"] += 1
            return dist.reduce_scatter_tensor(output_tensor, input_tensor, op=op, group=group, async_op=async_op)
        state.stats["sparse_reduces"] += 1
        rank, world, per_shard = group.rank(), group.size(), state.rows_per_shard
        full = input_tensor.view(world * per_shard, state.dim)
        send = full.new_zeros(world * plan.per_owner, state.dim)
        send.index_copy_(0, plan.slot, full.index_select(0, plan.rows))
        recv = full.new_empty(plan.per_owner, state.dim)
        dist.reduce_scatter_tensor(recv, send, op=op, group=group)
        out = output_tensor.view(per_shard, state.dim)
        out.zero_()
        lo = sum(plan.counts[:rank])
        mine = plan.rows[lo : lo + plan.counts[rank]] - rank * per_shard
        out.index_copy_(0, mine, recv[: mine.numel()])
        return None


def _fsdp_group(module: nn.Module):
    return module._get_fsdp_state()._fsdp_param_group


def _make_pre_forward(state: SparseEmbeddingState, module: nn.Module):
    def pre_forward(_module: nn.Module, args: tuple) -> None:
        ids = args[0] if args else None
        if not isinstance(ids, torch.Tensor):
            raise TypeError(f"{SPARSE_EMBEDDING_COMM_ENV}: the embedding was called without token ids")
        # COLLECTIVE: every rank looks its embedding up at the same points of the forward.
        mask = torch.zeros(state.num_rows, dtype=torch.uint8, device=ids.device)
        mask[ids.reshape(-1)] = 1
        dist.all_reduce(mask, op=dist.ReduceOp.MAX, group=state.group)
        used = mask.bool()
        grown = False
        if torch.is_grad_enabled():
            grown = state.pending is not None and bool((used & ~state.pending).any())
            state.pending = used if state.pending is None else state.pending | used
        group = _fsdp_group(module)
        if not group.is_unsharded:
            state.gathered = used if state.pending is None else state.pending.clone()
            state.plan = state.plan_for(state.gathered)
            state.reduce_plan = state.plan
            if state.plan is None:
                state.gathered = torch.ones_like(used)
        else:
            # Already gathered (a second lookup in one forward, or a microbatch under a held unshard): rows the
            # gathered copy lacks need a fresh gather, of every row so later lookups find theirs too. Every value
            # tested here is rank-uniform.
            if state.gathered is not None and bool((used & ~state.gathered).any()):
                state.plan, state.gathered = None, torch.ones_like(used)
                group.reshard()
                group.unshard()
                group.wait_for_unshard()
            if grown:
                state.reduce_plan = state.plan_for(state.pending)
        if ids.is_cuda:
            state.ready = torch.cuda.Event()
            state.ready.record()

    return pre_forward


def install_sparse_embedding_comm(embedding: nn.Module, group: dist.ProcessGroup) -> SparseEmbeddingState:
    """Give ``embedding`` (an ``nn.Embedding`` already ``fully_shard``-ed as its own group, rows on dim 0) used-row
    collectives over ``group``, its 1-D FSDP2 mesh group."""
    if not isinstance(embedding, nn.Embedding) or not isinstance(embedding, FSDPModule):
        raise TypeError("install_sparse_embedding_comm takes an nn.Embedding that is its own FSDP2 group")
    num_rows, dim = embedding.num_embeddings, embedding.embedding_dim
    state = SparseEmbeddingState(num_rows=num_rows, dim=dim, group=group)
    embedding.set_custom_all_gather(SparseEmbeddingAllGather(state))
    embedding.set_custom_reduce_scatter(SparseEmbeddingReduceScatter(state))
    # Prepended so it runs before FSDP2's pre-forward all-gathers the group.
    embedding.register_forward_pre_hook(_make_pre_forward(state, embedding), prepend=True)
    return state
