"""Job-wide settings every rank must agree on, and the COLLECTIVE check that refuses a divergence."""

import os
from datetime import timedelta

from halo.checkpoint.writing import (
    resolve_checkpoint_write_threads,
    resolve_checkpoint_writers_per_node,
    validate_checkpoint_write_threads,
    validate_checkpoint_writers_per_node,
)
from halo.distributed.delta_weight_allgather import (
    DELTA_WEIGHT_ALLGATHER_ENV,
    DELTA_WEIGHT_ALLGATHER_PREFETCH_ENV,
    delta_weight_all_gather_enabled,
    delta_weight_all_gather_prefetch_enabled,
)
from halo.distributed.expert_grad_all_to_all import (
    EXPERT_GRAD_ALL_TO_ALL_ENV,
    EXPERT_GRAD_ALL_TO_ALL_MAX_FRACTION_ENV,
    expert_grad_all_to_all_enabled,
    expert_grad_all_to_all_max_fraction,
)
from halo.distributed.expert_parallel.deepep.capacity import GIN_MAX_TOKENS_PER_RANK
from halo.distributed.expert_parallel.deepep.settings import (
    DEEPEP_GPU_TIMEOUT_S,
    DEEPEP_NUM_QPS,
    DEEPEP_NUM_SMS,
    EP_CAPACITY_DEDUP,
)
from halo.distributed.fp8_weight_allgather import FP8_WEIGHT_ALLGATHER_ENV, fp8_weight_all_gather_enabled
from halo.distributed.grad_reduce import GRAD_BUCKET_MB
from halo.distributed.sparse_embedding_comm import SPARSE_EMBEDDING_COMM_ENV, sparse_embedding_comm_enabled
from halo.env import (
    adamw_moment_bits,
    env_float,
    fs_probe_timeout,
    nccl_timeout,
    store_timeout,
    weight_sync_gather_ahead,
)
from halo.kernels.expert_ffn_sm120 import DROP_EXPERT_OUTPUT, lean_backward_forced
from halo.model_loading.dtype import resolved_float32_matmul_precision
from halo.models.attention.sdpa_flex_sliding import flex_sliding_enabled
from halo.models.attention.selection import FLASH_ATTENTION_DETERMINISTIC_ENV, flash_attention_deterministic
from halo.models.gradient_checkpointing_plan import GRADIENT_CHECKPOINTING_PLAN_ENV, env_plans_checkpointing
from halo.runtime.consensus import reject_divergent_settings
from halo.runtime.ranks import has_process_group
from halo.weight_sync.parity_probe import resolve_parity_probe_mode

# Fixed by the launch or written identically on every rank (``full_determinism``), so one join per process is enough.
_env_uniformity_verified = False


def rank_uniform_settings() -> dict[str, object]:
    """Settings every rank of a collective path must agree on, as resolved values, so a launcher exporting a default on
    the head node only still passes. ``EP_DISABLE_GIN`` is DeepEP's raw string; unset or blank, the elastic backend
    derives it from topology identically on every rank of a group."""
    return {
        "HALO_EP_CAPACITY_DEDUP": EP_CAPACITY_DEDUP,
        "HALO_DEEPEP_GPU_TIMEOUT_SECONDS": DEEPEP_GPU_TIMEOUT_S,
        "HALO_DEEPEP_NUM_SMS": DEEPEP_NUM_SMS,
        "HALO_DEEPEP_NUM_QPS": DEEPEP_NUM_QPS,
        "HALO_DEEPEP_GIN_MAX_TOKENS_PER_RANK": GIN_MAX_TOKENS_PER_RANK,
        # In the operator's unit, so a divergence message names a value they can grep for.
        "HALO_GRAD_BUCKET_MB": GRAD_BUCKET_MB,
        "HALO_CHECKPOINT_WRITE_THREADS": resolve_checkpoint_write_threads(),
        "HALO_CHECKPOINT_WRITERS_PER_NODE": resolve_checkpoint_writers_per_node(),
        "DIST_NCCL_TIMEOUT_MINUTES": nccl_timeout() // timedelta(minutes=1),
        "DIST_STORE_TIMEOUT_HOURS": store_timeout() // timedelta(hours=1),
        "DIST_FS_PROBE_TIMEOUT_SECONDS": fs_probe_timeout() // timedelta(seconds=1),
        "EP_DISABLE_GIN": os.environ.get("EP_DISABLE_GIN", "").strip() or None,
        FLASH_ATTENTION_DETERMINISTIC_ENV: flash_attention_deterministic(),
        "HALO_FLEX_SLIDING": flex_sliding_enabled(),
        FP8_WEIGHT_ALLGATHER_ENV: fp8_weight_all_gather_enabled(),
        DELTA_WEIGHT_ALLGATHER_ENV: delta_weight_all_gather_enabled(),
        DELTA_WEIGHT_ALLGATHER_PREFETCH_ENV: delta_weight_all_gather_prefetch_enabled(),
        SPARSE_EMBEDDING_COMM_ENV: sparse_embedding_comm_enabled(),
        EXPERT_GRAD_ALL_TO_ALL_ENV: expert_grad_all_to_all_enabled(),
        EXPERT_GRAD_ALL_TO_ALL_MAX_FRACTION_ENV: expert_grad_all_to_all_max_fraction(),
        "HALO_ADAMW_MOMENT_BITS": adamw_moment_bits(),
        GRADIENT_CHECKPOINTING_PLAN_ENV: env_plans_checkpointing(),
        "HALO_GRADIENT_CHECKPOINTING_PLAN_BUDGET_FRACTION": env_float(
            "HALO_GRADIENT_CHECKPOINTING_PLAN_BUDGET_FRACTION", None
        ),
        "HALO_FP32_MATMUL_PRECISION": resolved_float32_matmul_precision(),
        "HALO_MOE_LEAN_BACKWARD": lean_backward_forced(),
        "HALO_MOE_DROP_EXPERT_OUTPUT": DROP_EXPERT_OUTPUT,
        "HALO_WEIGHT_SYNC_GATHER_AHEAD": weight_sync_gather_ahead(),
        "HALO_WEIGHT_SYNC_PARITY_PROBE": resolve_parity_probe_mode(),
    }


def agree_rank_uniform_env() -> None:
    """COLLECTIVE over the world, once per process: raise when ranks disagree on a setting, since a divergence hangs
    (with ``HALO_EP_CAPACITY_DEDUP`` off a rank runs the capacity all-reduce on every MoE layer, its peers once).
    Latches only once a process group exists. Also refuses a negative ``HALO_CHECKPOINT_WRITE_THREADS`` and a
    negative ``HALO_CHECKPOINT_WRITERS_PER_NODE``."""
    global _env_uniformity_verified
    if _env_uniformity_verified:
        return
    reject_divergent_settings(
        rank_uniform_settings(),
        "Rank-uniform toolkit environment",
        "Every rank of the job must agree on these — the check is world-wide, because "
        "HALO_EP_CAPACITY_DEDUP changes how many collectives a rank runs, HALO_GRAD_BUCKET_MB sets "
        "the chunk boundaries of the bucketed gradient reductions (EP, TP and QLoRA sweeps alike), "
        "HALO_CHECKPOINT_WRITE_THREADS whether a rank refuses a save its peers have entered, "
        "HALO_CHECKPOINT_WRITERS_PER_NODE which ranks retain which chunks of a gathered save, "
        "DIST_NCCL_TIMEOUT_MINUTES / DIST_STORE_TIMEOUT_HOURS decide which rank gives up on a join "
        "first, DIST_FS_PROBE_TIMEOUT_SECONDS how long every rank looks for the filesystem probe's file, "
        "FLASH_ATTENTION_DETERMINISTIC which attention backend a head_dim-256 model loads (FA4 or its "
        "fallback), HALO_FLEX_SLIDING which one an SDPA run of a sliding-window model loads, "
        "HALO_FP8_WEIGHT_ALLGATHER the dtype and size of every decoder-unit all-gather, "
        "HALO_DELTA_WEIGHT_ALLGATHER whether a group's all-gather starts with a count exchange and sends a bitmap, "
        "HALO_SPARSE_EMBEDDING_COMM whether a rank joins the embedding's used-row agreement and packed collectives, "
        "HALO_ADAMW_MOMENT_BITS the format each rank holds and saves AdamWBF16's moments in, "
        "HALO_GRADIENT_CHECKPOINTING_PLAN whether a rank joins the checkpointing plan's collectives, "
        "HALO_GRADIENT_CHECKPOINTING_PLAN_BUDGET_FRACTION the budget each rank resolves that plan under, "
        "HALO_FP32_MATMUL_PRECISION whether a rank's fp32 matmuls round through TF32, "
        "HALO_MOE_LEAN_BACKWARD and HALO_MOE_DROP_EXPERT_OUTPUT what a layer left unchecked holds, which the "
        "checkpointing plan prices, "
        "HALO_WEIGHT_SYNC_GATHER_AHEAD the order in which the RL weight sync issues its expert gathers, "
        "HALO_WEIGHT_SYNC_PARITY_PROBE whether a rank runs the first push's probe forward, and the rest are wire "
        "parameters shared by both ends of the all-to-all.",
    )
    # Agreed by now, so a refused count raises on every rank before a save's first gather.
    validate_checkpoint_write_threads(resolve_checkpoint_write_threads())
    validate_checkpoint_writers_per_node(resolve_checkpoint_writers_per_node())
    _env_uniformity_verified = has_process_group()
