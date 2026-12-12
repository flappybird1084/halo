"""Expert weight gradients summed on the rank that owns each expert's shard (``HALO_EXPERT_GRAD_ALL_TO_ALL``).

Under ``fsdp_shard_ep1_experts`` each rank holds whole experts of a bank (rows on dim 0), yet the dense path makes
every rank compute every expert's weight gradient from its own rows and reduce-scatters the full banks. With few rows
per rank, the rows themselves are far smaller: each rank sends the rows routed to another owner's experts, their input
and their output gradient, and the owner rebuilds the gate, up and GLU values and the GLU's gradients from its own
shard of the banks, then computes its experts' gradients over every rank's rows
in one fp32-accumulated GEMM per bank. The value equals the dense sum up to rounding order. A layer whose rows would cost more than the dense reduce-scatter keeps the dense path; the
choice is read off counts every rank gathers in the forward, so it is rank-uniform and costs no host sync."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp._fully_shard._fsdp_param import FSDPParam

from halo.env import env_flag, env_float
from halo.hardware import is_consumer_blackwell_gpu
from halo.kernels.fused_glu import GluCombine
from halo.kernels.grouped_mm import grouped_mm_grads
from halo.kernels.grouped_mm_sm120 import grouped_rows_mm

logger = logging.getLogger(__name__)

EXPERT_GRAD_ALL_TO_ALL_ENV = "HALO_EXPERT_GRAD_ALL_TO_ALL"
# A layer whose busiest rank would move more than this fraction of the dense reduce-scatter's bytes reduces densely.
EXPERT_GRAD_ALL_TO_ALL_MAX_FRACTION_ENV = "HALO_EXPERT_GRAD_ALL_TO_ALL_MAX_FRACTION"
# Values per routed row: the expert input and the expert output gradient.
ROW_OPERANDS = 2
_LOGGED_STEPS = {1, 2, 3, 10, 100}
# Debug: check each layer's counts against its sort and its owner gradients against a dense all-reduce (slow).
_CHECK = env_flag("HALO_EXPERT_GRAD_CHECK")


def expert_grad_all_to_all_max_fraction() -> float:
    """Largest busiest-rank row bytes, as a fraction of the dense reduce-scatter, that still routes a layer."""
    return env_float(EXPERT_GRAD_ALL_TO_ALL_MAX_FRACTION_ENV, 0.5)


def expert_grad_all_to_all_enabled() -> bool:
    """On by default on SM12x (RTX PRO 6000), whose GPUs share only PCIe."""
    return env_flag(EXPERT_GRAD_ALL_TO_ALL_ENV, is_consumer_blackwell_gpu())


@dataclass
class ExpertGradOwners:
    """One MoE layer's sharded gate, up and down banks and the group their owners exchange rows over."""

    params: tuple[FSDPParam, FSDPParam, FSDPParam]  # gate [E, H, I], up [E, H, I], down [E, I, H]
    biases: tuple[FSDPParam, FSDPParam]  # gate [E, I], up [E, I]
    group: dist.ProcessGroup
    stream: torch.cuda.Stream
    stats: dict = field(default_factory=lambda: {"routed": 0, "dense": 0})

    @property
    def world(self) -> int:
        return self.group.size()

    @property
    def rank(self) -> int:
        return self.group.rank()

    @property
    def experts(self) -> int:
        return self.params[0].sharded_param.shape[0]

    @property
    def experts_per_owner(self) -> int:
        return self.experts // self.world

    def gather_counts(self, offs: torch.Tensor) -> RoutedCounts:
        """COLLECTIVE: every rank's per-expert row counts, from its sort's int32 group ends ``offs`` ``[E]``, copied
        to the host behind an event so the backward reads them without a sync."""
        counts = torch.diff(offs.to(torch.int32), prepend=offs.new_zeros(1, dtype=torch.int32))
        gathered = counts.new_empty(self.world, counts.numel())
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            dist.all_gather_into_tensor(gathered, counts, group=self.group)
            host = torch.empty(gathered.shape, dtype=gathered.dtype, pin_memory=True)
            host.copy_(gathered, non_blocking=True)
            ready = torch.cuda.Event()
            ready.record()
        gathered.record_stream(self.stream)
        return RoutedCounts(host=host, ready=ready)


@dataclass
class RoutedCounts:
    host: torch.Tensor  # [world, E] int32, pinned
    ready: torch.cuda.Event

    def table(self) -> list[list[int]]:
        self.ready.synchronize()
        return self.host.tolist()


class ExpertGradSink:
    """Takes a layer's expert weight-gradient operands in backward and returns where the owners compute them; the
    autograd Functions call :meth:`routes` first and compute their own weight gradients when it is False."""

    def __init__(self, owners: ExpertGradOwners, counts: RoutedCounts, combine: GluCombine):
        self.owners = owners
        self.counts = counts
        self.combine = combine
        self.tokens: torch.Tensor | None = None  # the pass's expert-sorted input, set before the gate/up GEMM
        self._plan: _Plan | None = None
        self._routed: bool | None = None

    def routes(self) -> bool:
        if self._routed is None:
            table = self.counts.table()
            self._plan = _Plan.build(table, self.owners.rank, self.owners.world, self.owners.experts_per_owner)
            hidden = self.owners.params[0].sharded_param.shape[1]
            inter = self.owners.params[0].sharded_param.shape[2]
            dense_bytes = 3 * self.owners.experts * hidden * inter * (self.owners.world - 1) / self.owners.world
            row_bytes = ROW_OPERANDS * max(hidden, inter)
            busiest = max(self._plan.max_sent, self._plan.max_received) * row_bytes
            self._routed = busiest <= expert_grad_all_to_all_max_fraction() * dense_bytes
            self.owners.stats["routed" if self._routed else "dense"] += 1
        return self._routed

    def take_down(self, gated: torch.Tensor, grad_expert: torch.Tensor, offs: torch.Tensor) -> None:
        """All three banks' gradients from the pass's input rows and ``grad_expert`` ``[R, H]``, the down projection's
        output gradient, rows sorted by expert; ``gated`` only feeds the debug check."""
        tokens_in, grad_in = self._exchange((self.tokens, grad_expert))
        self._owner_grads(tokens_in, grad_in)
        if _CHECK:
            self._check(2, gated, grad_expert, offs)

    def take_gate_up(
        self, tokens: torch.Tensor, grad_gate: torch.Tensor, grad_up: torch.Tensor, offs: torch.Tensor
    ) -> None:
        """Nothing to send: :meth:`take_down` already gave the owners these banks' gradients."""
        if _CHECK:
            self._check(0, tokens, grad_gate, offs)
            self._check(1, tokens, grad_up, offs)

    def _check(self, bank: int, rows: torch.Tensor, grad_rows: torch.Tensor, offs: torch.Tensor) -> None:
        owners = self.owners
        torch.cuda.current_stream().wait_stream(owners.stream)
        counts = torch.diff(offs.to(torch.int64), prepend=offs.new_zeros(1, dtype=torch.int64)).tolist()
        planned = self.counts.table()[owners.rank]
        fsdp_param = owners.params[bank]
        _, full = grouped_mm_grads(rows, rows.new_empty(0), grad_rows, offs.to(torch.int32), False, True)
        full = full.float()
        dist.all_reduce(full, group=owners.group)
        per = owners.experts_per_owner
        ref = full[owners.rank * per : (owners.rank + 1) * per] / owners.world
        got = fsdp_param.sharded_param.grad._local_tensor.float()
        rel = ((got - ref).norm() / ref.norm().clamp_min(1e-30)).item()
        if owners.rank == 0 or counts != planned:
            logger.warning(
                f"Expert-grad check bank {bank} rank {owners.rank}: counts match {counts == planned}, rows "
                f"{rows.shape[0]} vs planned {sum(planned)}, rel err {rel:.2e}, ref norm {ref.norm().item():.3e}"
            )

    def _exchange(self, operands: tuple[torch.Tensor, ...]) -> list[torch.Tensor]:
        """COLLECTIVE: all-to-all of each operand's rows to their experts' owners, received in expert-major order."""
        plan, owners = self._plan, self.owners
        stream = owners.stream
        stream.wait_stream(torch.cuda.current_stream())
        received = []
        with torch.cuda.stream(stream):
            sent = sum(plan.send_splits)
            for operand in operands:
                # Rows past the last group end (unscored or padded slots) belong to no expert.
                operand = operand[:sent].contiguous()
                operand.record_stream(stream)
                out = operand.new_empty(plan.received, operand.shape[1])
                dist.all_to_all_single(out, operand, plan.recv_splits, plan.send_splits, group=owners.group)
                received.append(out.index_select(0, plan.order(out.device)))
        return received

    def _owner_grads(self, tokens: torch.Tensor, grad_out: torch.Tensor) -> None:
        """The owner's three bank gradients over every rank's rows, divided by the world size as FSDP2's AVG divides
        them. Gate, up and the GLU are rebuilt from this rank's shard, which holds exactly its experts."""
        owners, plan = self.owners, self._plan
        gate_w, up_w, down_w = (param.sharded_param._local_tensor for param in owners.params)
        gate_b, up_b = (param.sharded_param._local_tensor.to(tokens.dtype) for param in owners.biases)
        main = torch.cuda.current_stream(tokens.device)
        with torch.cuda.stream(owners.stream):
            offs = plan.offsets(tokens.device)
            gate = grouped_rows_mm(tokens, gate_w, offs, bias=gate_b)
            up = grouped_rows_mm(tokens, up_w, offs, bias=up_b)
            gated = self.combine.forward_rows(gate, up)
            _, grad_down = grouped_mm_grads(gated, down_w, grad_out, offs, False, True)
            del gated
            grad_gated = grouped_rows_mm(grad_out, down_w.transpose(-2, -1), offs)
            grad_gate, grad_up = self.combine.backward_rows(gate, up, grad_gated)
            del gate, up, grad_gated
            _, grad_gate_w = grouped_mm_grads(tokens, gate_w, grad_gate, offs, False, True)
            _, grad_up_w = grouped_mm_grads(tokens, up_w, grad_up, offs, False, True)
            for fsdp_param, grad in zip(owners.params, (grad_gate_w, grad_up_w, grad_down), strict=True):
                grad.mul_(1.0 / owners.world)
                sharded = fsdp_param.sharded_param
                if sharded.grad is None:
                    grad.record_stream(main)
                    sharded.grad = fsdp_param.to_sharded_dtensor(grad)
                else:
                    sharded.grad._local_tensor.add_(grad)
        _queue_stream_join(owners.stream)


_joins_queued: set[int] = set()


def _queue_stream_join(stream: torch.cuda.Stream) -> None:
    """Once per backward: make the default stream wait for ``stream`` before anything reads a gradient. Outside a
    backward the caller joins the stream itself."""
    key = id(stream)
    if key in _joins_queued or torch._C._current_graph_task_id() == -1:
        return
    _joins_queued.add(key)

    def join() -> None:
        _joins_queued.discard(key)
        torch.cuda.current_stream().wait_stream(stream)

    torch.autograd.Variable._execution_engine.queue_callback(join)


@dataclass
class _Plan:
    """This rank's all-to-all splits and the expert-major order of what it receives."""

    send_splits: list[int]
    recv_splits: list[int]
    received: int
    max_sent: int
    max_received: int
    order_index: list[int]
    expert_rows: list[int]
    _order: torch.Tensor | None = None
    _offsets: torch.Tensor | None = None

    @classmethod
    def build(cls, table: list[list[int]], rank: int, world: int, per_owner: int) -> _Plan:
        def owner_rows(src: int, dst: int) -> list[int]:
            return table[src][dst * per_owner : (dst + 1) * per_owner]

        sent = [[sum(owner_rows(src, dst)) for dst in range(world)] for src in range(world)]
        send_splits = sent[rank]
        recv_splits = [sent[src][rank] for src in range(world)]
        # Received rows arrive source-major, each source's in expert order; the GEMM wants them expert-major.
        starts, start = [], 0
        for src in range(world):
            starts.append(start)
            start += recv_splits[src]
        order: list[int] = []
        expert_rows = []
        for local in range(per_owner):
            total = 0
            for src in range(world):
                rows = owner_rows(src, rank)
                begin = starts[src] + sum(rows[:local])
                order.extend(range(begin, begin + rows[local]))
                total += rows[local]
            expert_rows.append(total)
        return cls(
            send_splits=send_splits,
            recv_splits=recv_splits,
            received=sum(recv_splits),
            max_sent=max(sum(row) - row[src] for src, row in enumerate(sent)),
            max_received=max(sum(sent[src][dst] for src in range(world) if src != dst) for dst in range(world)),
            order_index=order,
            expert_rows=expert_rows,
        )

    def order(self, device: torch.device) -> torch.Tensor:
        if self._order is None:
            self._order = torch.tensor(self.order_index, dtype=torch.long).to(device, non_blocking=True)
        return self._order

    def offsets(self, device: torch.device) -> torch.Tensor:
        if self._offsets is None:
            ends = torch.tensor(self.expert_rows, dtype=torch.int32).cumsum(0, dtype=torch.int32)
            self._offsets = ends.to(device, non_blocking=True)
        return self._offsets


def _refusal(attrs: tuple[str, ...] | None, params: dict[str, FSDPParam], world: int) -> str | None:
    """Why a layer's banks cannot take the owner path, or None."""
    if attrs is None:
        return "layer declares no plain bf16 grouped banks"
    missing = [attr for attr in attrs if attr not in params]
    if missing:
        return f"banks not FSDP2-managed: {missing} (managed: {sorted(params)})"
    banks = [params[attr] for attr in attrs]
    experts = banks[0].sharded_param.shape[0]  # the DTensor's global shape (biases share dim 0)
    for bank in banks:
        if bank.fsdp_placement.dim != 0 or bank.is_dtensor:
            return f"{bank._module_info.param_name}: placement {bank.fsdp_placement}, dtensor {bank.is_dtensor}"
        if bank.sharded_param.shape[0] != experts or experts % world:
            return f"{bank._module_info.param_name}: {experts} experts over {world} ranks"
        if bank.padded_sharded_param_size[0] * world != experts:
            return f"{bank._module_info.param_name}: padded shard {tuple(bank.padded_sharded_param_size)}"
        if bank.sharded_param.dtype != torch.bfloat16 and bank.sharded_param.ndim == 3:
            return f"{bank._module_info.param_name}: dtype {bank.sharded_param.dtype}"
    return None


def install_expert_grad_all_to_all(groups: list, ranks: list[int]) -> int:
    """COLLECTIVE (creates one process group): give every MoE layer that declares ``expert_grad_bank_attrs`` and
    whose banks FSDP2 shards whole experts per rank its :class:`ExpertGradOwners`; returns how many layers took it."""
    by_module: dict[int, dict[str, FSDPParam]] = {}
    modules: dict[int, nn.Module] = {}
    for group in groups:
        for fsdp_param in group.fsdp_params:
            info = fsdp_param._module_info
            if getattr(info.module, "expert_grad_bank_attrs", None) is None:
                continue
            by_module.setdefault(id(info.module), {})[info.param_name] = fsdp_param
            modules[id(info.module)] = info.module
    if not modules:
        if dist.get_rank() == 0:
            logger.warning("Expert-grad all-to-all: no MoE layer declares its banks")
        return 0
    group = dist.new_group(ranks)
    stream = torch.cuda.Stream()
    installed = 0
    world = len(ranks)
    skipped: dict[str, int] = {}
    for key, module in modules.items():
        params = by_module[key]
        attrs = module.expert_grad_bank_attrs()
        reason = _refusal(attrs, params, world)
        if reason is not None:
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        banks = tuple(params[attr] for attr in attrs[:3])
        biases = tuple(params[attr] for attr in attrs[3:])
        module.expert_grad_owners = ExpertGradOwners(params=banks, biases=biases, group=group, stream=stream)
        installed += 1
    if dist.get_rank() == 0:
        logger.warning(
            f"Expert-grad all-to-all: {installed} MoE layer(s) sum expert gradients on their owners; skipped {skipped}"
        )
    return installed
