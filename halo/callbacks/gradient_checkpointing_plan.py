"""``gradient_checkpointing_plan: auto``: measure one fully checkpointed step, agree a lighter policy across the world,
apply it from the next step, and record it in ``output_dir``, whose unfinished plan floors the next run's."""

from __future__ import annotations

import functools
import json
import logging
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

import torch
import torch.utils.checkpoint
import transformers
from transformers import TrainerCallback

from halo.checkpoint.atomic import staged_file
from halo.checkpoint.format import RUN_PLAN_FILE
from halo.distributed.delta_weight_allgather import delta_weight_all_gather_enabled
from halo.distributed.parallelism_config import ParallelismConfig
from halo.hardware import detect_gpu_model
from halo.kernels import expert_ffn_sm120
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import (
    CHECKPOINTING_OFF,
    PLAN_OFF_REMEDY,
    RUN_PLAN_VERSION,
    GradientCheckpointingPlan,
    PlanContext,
    StepMemory,
    apply_checkpointing_policy,
    candidate_policies,
    fingerprint_mismatches,
    plan_budget_bytes,
    plan_budget_fraction,
    plan_layers,
    predict_peak,
    recompute_floor_index,
    reject_unplannable_run,
    resolve_policy,
)
from halo.models.introspection.loops import is_looped
from halo.runtime.consensus import (
    DeferredRankFailure,
    barrier_on_exit,
    rank_max,
    rank_min,
    reject_across_ranks,
    reject_divergent_settings,
)
from halo.runtime.filesystem import is_fs_save_rank
from halo.runtime.ranks import get_global_world_size, is_global_main_process

logger = logging.getLogger(__name__)

# The process step measured: the first allocates optimizer moments lazily and runs every JIT warm-up, so the second is
# the first at the steady-state footprint (a resume counts from its own start).
MEASURE_STEP = 2
# Fixed-point scale of a rank's reserved-to-allocated ratio in the int64 world reduction.
RESERVED_RATIO_SCALE = 10**6
# The probe's phases beside a layer's index: the forward with the head's backward, and the optimizer step.
HEAD_PHASE, OPTIMIZER_PHASE = -1, -2


@dataclass(frozen=True)
class MemoryReader:
    """The probe's readings: host-side allocator stats on CUDA (no device sync), and once per plan the device
    bytes outside the allocator."""

    allocated: Callable[[], int]
    peak: Callable[[], int]
    reserved_peak: Callable[[], int]
    reset_peak: Callable[[], None]
    non_torch: Callable[[], int]


def _cuda_non_torch_bytes() -> int:
    free, total = torch.cuda.mem_get_info()
    return (total - free) - torch.cuda.memory_reserved()


CUDA_MEMORY = MemoryReader(
    torch.cuda.memory_allocated,
    torch.cuda.max_memory_allocated,
    torch.cuda.max_memory_reserved,
    torch.cuda.reset_peak_memory_stats,
    _cuda_non_torch_bytes,
)


class StepMemoryProbe:
    """One step's :class:`~halo.models.gradient_checkpointing_plan.StepMemory`, from a wrapper on every plan layer's
    checkpoint function, inside the recompute scope it installs: the peak of each phase (the allocator's peak is
    reset where a layer's recompute or the optimizer step begins), each recompute's allocation delta and a checkpoint's
    input size. transformers checkpoints a layer's ``forward``, inside its module hooks, so only the checkpointed function runs again
    in the recompute. Early stop is off for the step, so a non-reentrant recompute runs to its layer's end."""

    def __init__(self, model, reader: MemoryReader):
        self._reader = reader
        self._phase = HEAD_PHASE
        self._phase_peaks: dict[int, int] = {}
        self._recompute: list[int] = []
        self._layer_input = 0
        self._checkpoint_funcs = {layer: layer._gradient_checkpointing_func for layer in plan_layers(model)}
        for index, (layer, checkpoint) in enumerate(self._checkpoint_funcs.items()):
            layer._gradient_checkpointing_func = self._measuring(index, checkpoint)
        self._early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        self._early_stop.__enter__()
        # Measured on the full saved set, whose layers offer what the lean one would free.
        expert_ffn_sm120.plan_lean_backward(False)
        expert_ffn_sm120.take_plain_layer_saving()
        reader.reset_peak()

    def _enter(self, phase: int) -> None:
        """Bank the peak of the phase that ends here, across micro-steps."""
        self._phase_peaks[self._phase] = max(self._phase_peaks.get(self._phase, 0), self._reader.peak())
        self._phase = phase
        self._reader.reset_peak()

    def mark_backward_end(self) -> None:
        """End the lowest layer's phase before the optimizer step allocates its own."""
        self._enter(OPTIMIZER_PHASE)

    def close(self) -> StepMemory | None:
        """Restore the checkpoint functions; the step's reading, or None when no layer recomputed (nothing
        checkpointed)."""
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = checkpoint
        self._early_stop.__exit__(None, None, None)
        if not self._recompute:
            return None
        self._enter(HEAD_PHASE)
        return StepMemory(
            peak=max(self._phase_peaks.values()),
            head_phase_peak=self._phase_peaks.get(HEAD_PHASE, 0),
            layer_peaks=tuple(self._phase_peaks.get(index, 0) for index in range(len(self._checkpoint_funcs))),
            layer_recompute_bytes=max(self._recompute),
            layer_input_bytes=self._layer_input,
            reserved_peak=self._reader.reserved_peak(),
            non_torch_bytes=self._reader.non_torch(),
        )

    def _measuring(self, index: int, checkpoint: Callable) -> Callable:
        """``functools.wraps`` keeps the scoped marker and the ``__wrapped__`` chain to the installed ``partial``."""

        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            return checkpoint(functools.partial(self._measure, index, function), *args, **kwargs)

        return measuring

    def _measure(self, index: int, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            if self._phase != HEAD_PHASE:
                self._enter(HEAD_PHASE)
            if args and isinstance(args[0], torch.Tensor):
                self._layer_input = args[0].untyped_storage().nbytes()
            return function(*args, **kwargs)
        self._enter(index)
        start = self._reader.allocated()
        output = function(*args, **kwargs)
        self._recompute.append(self._reader.allocated() - start)
        return output


def step_memory_across_ranks(local: StepMemory) -> StepMemory:
    """COLLECTIVE, one all-reduce: the input takes the world MIN and the rest the MAX, since the prediction shrinks
    with the input and grows with the peaks and recompute bytes, and the budget shrinks with non-torch bytes and the
    reserved ratio. The ratio is each rank's own; the world's reserved peak is the world peak at the largest."""
    ratio = -(-local.reserved_peak * RESERVED_RATIO_SCALE // max(local.peak, 1))
    peak, head, recompute, neg_input, world_ratio, non_torch, *layer_peaks = rank_max(
        [
            local.peak,
            local.head_phase_peak,
            local.layer_recompute_bytes,
            -local.layer_input_bytes,
            ratio,
            local.non_torch_bytes,
            *local.layer_peaks,
        ]
    )
    reserved = -(-peak * world_ratio // RESERVED_RATIO_SCALE)
    return StepMemory(peak, head, tuple(layer_peaks), recompute, -neg_input, reserved, non_torch)


def agree_plan(plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: raise on every rank when any rank resolved a different plan: inputs are world-reduced, so it is a
    resolver bug, and under FSDP it would hang, as checkpointed and plain layers gather at different times."""
    reject_divergent_settings(
        asdict(plan), "The resolved gradient-checkpointing plan", f"{PLAN_OFF_REMEDY} to bypass the plan."
    )


def save_gradient_checkpointing_plan(directory: str, plan: GradientCheckpointingPlan) -> None:
    """COLLECTIVE: publish ``plan`` as ``directory/RUN_PLAN_FILE`` from the FS-aware save rank(s); a write failure
    raises on every rank."""
    with barrier_on_exit(f"Writing {RUN_PLAN_FILE} to {directory}"):
        if is_fs_save_rank():
            os.makedirs(directory, exist_ok=True)
            with staged_file(directory, RUN_PLAN_FILE) as staged:
                staged.write_text(json.dumps(asdict(plan), indent=1, sort_keys=True))


def _read_gradient_checkpointing_plan(path: str) -> GradientCheckpointingPlan | None:
    """The record at ``path``, or None when there is none or another record version wrote it (no floor)."""
    if not os.path.isfile(path):
        return None
    with open(path) as handle:
        raw = json.load(handle)
    if raw.get("version") != RUN_PLAN_VERSION:
        if is_global_main_process():
            logger.warning(
                f"{path} has record version {raw.get('version')!r}, not {RUN_PLAN_VERSION}: it sets no floor here."
            )
        return None
    return GradientCheckpointingPlan(**raw)


def restore_recompute_floor(output_dir: str, fingerprint: dict, num_layers: int) -> int:
    """COLLECTIVE: the floor index a previous run's record sets on this run's plan. Each rank reads its own node's copy
    and the world takes the highest floor; an unreadable copy raises on every rank."""
    path = os.path.join(output_dir, RUN_PLAN_FILE)
    guard = DeferredRankFailure(f"Reading {path} (delete it on every node to plan without its floor)", ValueError)
    record = guard.run(lambda: _read_gradient_checkpointing_plan(path))
    floor = guard.run(lambda: recompute_floor_index(record, fingerprint, num_layers))
    guard.reject()
    world_floor = rank_max([floor])[0]
    if is_global_main_process():
        mismatches = fingerprint_mismatches(record.fingerprint, fingerprint) if record is not None else []
        if world_floor:
            logger.warning(
                f"A run that left {path} ended before it finished training on its checkpointing plan (an OOM, a "
                f"crash or a preemption), so this run checkpoints at least one step more: every_n_layers="
                f"{candidate_policies(num_layers)[world_floor]} or tighter (0 = off, 1 = every layer, -k = all but every k-th). Delete the "
                f"file on every node to plan without that floor."
            )
        elif mismatches:
            logger.warning(f"{path} was made for other inputs ({'; '.join(mismatches)}): it sets no floor here.")
    return world_floor


def build_plan_context(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool | None,
    multimodal_rows: bool,
) -> PlanContext:
    """The refusal facts of this run, ``packed_rows`` and ``multimodal_rows`` as its collator builds them (None: the
    trainer names no rows)."""
    gc_kwargs = training_config.gradient_checkpointing_kwargs or {}
    return PlanContext(
        num_layers=len(plan_layers(model)),
        gradient_checkpointing=bool(training_config.gradient_checkpointing),
        every_n_layers_configured="every_n_layers" in gc_kwargs,
        offload=bool(gc_kwargs.get("offload", False)),
        pp_size=parallelism_config.pp_size,
        torch_compile=bool(training_config.torch_compile),
        trains_on_generated_rollouts=trainer_cls.SYNCS_TO_EXTERNAL_GENERATOR,
        auto_find_batch_size=bool(training_config.auto_find_batch_size),
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
        ep_group_size=parallelism_config.ep_group_size,
        looped_layers=is_looped(model.config),
        micro_batch_token_bound=training_config.per_device_train_batch_size
        * (getattr(training_config, "max_length", None) or 0),
    )


def build_plan_fingerprint(
    training_config, model, parallelism_config: ParallelismConfig, *, num_layers: int, total_device_bytes: int
) -> dict:
    """The run inputs an unfinished plan's record must match to floor this run's: model shape, row shape, parallel
    layout, device, attention backend, and the torch and transformers versions."""
    text_config = model.config.get_text_config()
    return {
        "model_type": text_config.model_type,
        "num_layers": num_layers,
        "hidden_size": text_config.hidden_size,
        "vocab_size": text_config.vocab_size,
        "attn_implementation": model.config._attn_implementation,
        "max_length": getattr(training_config, "max_length", None),
        "per_device_train_batch_size": training_config.per_device_train_batch_size,
        "gradient_accumulation_steps": training_config.gradient_accumulation_steps,
        "world_size": get_global_world_size(),
        "parallel_mode": parallelism_config.mode_string or "standard",
        "ep_size": parallelism_config.ep_size,
        "cp_size": parallelism_config.cp_size,
        "tp_size": parallelism_config.tp_size,
        "expert_tp_size": parallelism_config.expert_tp_size,
        "gpu_model": detect_gpu_model(),
        "total_device_bytes": total_device_bytes,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }


class GradientCheckpointingPlanCallback(TrainerCallback):
    """Measure this process's step :data:`MEASURE_STEP` fully checkpointed and checkpoint only what the budget needs
    from the next step on, never below ``floor_index``. The record is written unfinished and train end marks it
    finished, so the next run knows whether this one survived its plan. Unpacked rows vary in token count: one process
    runs a micro-batch larger than the measured one fully checkpointed and measures it for a new plan, and a world,
    where no rank can change its layers alone, relaxes only when every rank measured ``micro_batch_token_bound``."""

    def __init__(
        self,
        context: PlanContext,
        *,
        total_device_bytes: int,
        floor_index: int = 0,
        reader: MemoryReader = CUDA_MEMORY,
    ):
        self.context = context
        self.total_device_bytes = total_device_bytes
        self.floor_index = floor_index
        self.reader = reader
        self.plan: GradientCheckpointingPlan | None = None
        self._steps_begun = 0
        self._probe: StepMemoryProbe | None = None
        self._step_tokens = 0
        self._planned_tokens = 0
        self._token_watch = None

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if not self.context.packed_rows:
            self._token_watch = model.register_forward_pre_hook(self._measure_larger_micro_batch, with_kwargs=True)

    def _measure_larger_micro_batch(self, model, args, kwargs):
        """Before the forward builds its graph, so the larger micro-batch itself runs fully checkpointed."""
        input_ids = kwargs.get("input_ids")
        if input_ids is None or not torch.is_grad_enabled():
            return
        relaxed = self.plan is not None and self.plan.every_n_layers != 1 and get_global_world_size() == 1
        if relaxed and self._probe is None and input_ids.numel() > self._planned_tokens:
            apply_checkpointing_policy(model, 1)
            self._probe = StepMemoryProbe(model, self.reader)
        self._step_tokens = max(self._step_tokens, input_ids.numel())

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        self._steps_begun += 1
        self._step_tokens = 0
        if self.plan is None and self._steps_begun == MEASURE_STEP:
            if self.reader is CUDA_MEMORY:
                # What step 1's warm-ups left cached would read as this step's fragmentation.
                torch.cuda.empty_cache()
            self._probe = StepMemoryProbe(model, self.reader)

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self._probe is not None:
            self._probe.mark_backward_end()

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self._probe is None:
            return
        reading, self._probe = self._probe.close(), None
        self._planned_tokens = self._step_tokens
        # Joined before the reduce: a rank raising alone would strand its peers in it.
        reject_across_ranks(
            None if reading is not None else "no checkpointed layer recomputed in the measured step",
            "The checkpointing plan's measurement",
        )
        world = step_memory_across_ranks(reading)
        budget = plan_budget_bytes(world, self.total_device_bytes, self.context.ep_group_size)
        floor_index = self.floor_index
        if not self.context.packed_rows and get_global_world_size() > 1:
            bound = self.context.micro_batch_token_bound
            if not 0 < bound <= rank_min([self._step_tokens])[0]:
                floor_index = len(candidate_policies(self.context.num_layers)) - 1
                if is_global_main_process():
                    logger.warning(
                        f"The measured step held fewer than per_device_train_batch_size x max_length = {bound} "
                        "tokens on some rank, so a later micro-batch can be larger: the run stays fully checkpointed."
                    )
        every_n, predicted = resolve_policy(world, self.context.num_layers, budget, floor_index)
        saving = rank_min([expert_ffn_sm120.take_plain_layer_saving()])[0]
        lean_world = replace(world, layer_recompute_bytes=world.layer_recompute_bytes - saving)
        lean_every_n, lean_predicted = resolve_policy(lean_world, self.context.num_layers, budget, floor_index)
        policies = candidate_policies(self.context.num_layers)
        # A lean layer pays a gather and a combine in its backward: taken only where it frees a layer from recompute.
        lean_backward = policies.index(lean_every_n) < policies.index(every_n)
        if lean_backward:
            world, every_n, predicted = lean_world, lean_every_n, lean_predicted
        if delta_weight_all_gather_enabled() and every_n not in (CHECKPOINTING_OFF, 1):
            # A partial plan fills the room the delta gather's held copies need, so they free and the next step
            # gathers dense, which costs more than the recompute saved: all layers or none.
            every_n, predicted, lean_backward = 1, world.peak, False
        expert_ffn_sm120.plan_lean_backward(lean_backward)
        self.plan = GradientCheckpointingPlan(every_n_layers=every_n, fingerprint=self.context.fingerprint)
        agree_plan(self.plan)
        checkpointed = apply_checkpointing_policy(model, every_n)
        save_gradient_checkpointing_plan(args.output_dir, self.plan)
        if is_global_main_process():
            gib = 2**30
            floor = (
                f", floored at every_n_layers={candidate_policies(self.context.num_layers)[self.floor_index]}"
                if self.floor_index
                else ""
            )
            logger.info(
                f"Checkpointing plan at step {state.global_step}: every_n_layers={every_n} ({checkpointed} of "
                f"{self.context.num_layers} layers checkpointed; 0 = off, -k = all but every k-th{floor}), "
                f"predicted peak {predicted / gib:.2f} GiB allocated against a {budget / gib:.2f} GiB budget (fully "
                f"checkpointed: peak {world.peak / gib:.2f} GiB, of it {world.head_phase_peak / gib:.2f} GiB before "
                f"the first recompute and {max(world.layer_peaks) / gib:.2f} GiB in the layers' backward, reserved "
                f"{world.reserved_peak / gib:.2f} GiB; a layer not checkpointed"
                f"{', on the lean MoE backward state,' if lean_backward else ''} holds "
                f"{(world.layer_recompute_bytes - world.layer_input_bytes) / gib:.3f} GiB, and none checkpointed "
                f"would peak {predict_peak(world, self.context.num_layers, CHECKPOINTING_OFF) / gib:.2f} GiB)."
            )

    def on_train_end(self, args, state, control, **kwargs):
        if self._token_watch is not None:
            self._token_watch.remove()
        if self.plan is not None:
            save_gradient_checkpointing_plan(args.output_dir, replace(self.plan, finished=True))


def build_gradient_checkpointing_plan_callback(
    training_config,
    model,
    parallelism_config: ParallelismConfig,
    trainer_cls: type,
    *,
    packed_rows: bool | None,
    multimodal_rows: bool,
) -> GradientCheckpointingPlanCallback:
    """COLLECTIVE: the callback, floored by the record in ``output_dir`` and budgeted on the world's smallest device.
    Raises ``ValueError`` with every reason the run cannot take a plan, and on every rank when fingerprints differ."""
    if not torch.cuda.is_available():
        raise ValueError("gradient_checkpointing_plan: auto measures CUDA allocator readings and needs a GPU.")
    context = build_plan_context(
        training_config,
        model,
        parallelism_config,
        trainer_cls,
        packed_rows=packed_rows,
        multimodal_rows=multimodal_rows,
    )
    reject_unplannable_run(context)
    plan_budget_fraction(context.ep_group_size)  # an out-of-range fraction raises here, before training
    # The world MIN: one GPU model can report different totals (ECC mode, driver reservations).
    total_device_bytes = rank_min([torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory])[0]
    fingerprint = build_plan_fingerprint(
        training_config,
        model,
        parallelism_config,
        num_layers=context.num_layers,
        total_device_bytes=total_device_bytes,
    )
    context = replace(context, fingerprint=fingerprint)
    reject_divergent_settings(
        fingerprint,
        "The gradient-checkpointing plan's inputs",
        "gradient_checkpointing_plan: auto plans one policy for every rank; set it to off on a mixed cluster.",
    )
    floor_index = restore_recompute_floor(training_config.output_dir, fingerprint, context.num_layers)
    return GradientCheckpointingPlanCallback(context, total_device_bytes=total_device_bytes, floor_index=floor_index)
