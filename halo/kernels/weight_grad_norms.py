"""Squared L2 norms the SM120 weight-gradient kernel sums as it writes an expert bank's gradient, so the clip's norm
pass does not read the bank back (``HALO_WEIGHT_GRAD_NORMS=1``, one process). A norm stands only while its gradient is
the parameter's whole, unmodified ``.grad``: the first one written since the last clip, at version 0."""

import torch

from halo.env import env_flag

# Weight address -> (an alias of the gradient written for it, its per-tile sums); ``None`` once a second gradient
# for the weight (accumulation, a shared weight) made the first one partial.
_recorded: dict[int, tuple[torch.Tensor, torch.Tensor] | None] = {}
_armed = False


def armed() -> bool:
    return _armed


def record(weight: torch.Tensor, grad: torch.Tensor, tile_norm_sq: torch.Tensor) -> None:
    """The alias shares ``grad``'s storage and version counter without holding ``grad`` itself, which autograd would
    then copy into ``.grad`` instead of adopting."""
    key = weight.data_ptr()
    _recorded[key] = None if key in _recorded else (grad.detach(), tile_norm_sq)


def split_recorded(shards: list[torch.Tensor]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """``shards`` without those whose norm was recorded, and the per-tile sums of those."""
    by_address = {entry[0].data_ptr(): entry for entry in _recorded.values() if entry is not None}
    if not by_address:
        return shards, []
    unrecorded, tile_sums = [], []
    for shard in shards:
        alias, tile_norm_sq = by_address.get(shard.data_ptr(), (None, None))
        if alias is not None and alias.shape == shard.shape and alias._version == 0:
            tile_sums.append(tile_norm_sq.view(-1))
        else:
            unrecorded.append(shard)
    return unrecorded, tile_sums


def rearm(single_process: bool) -> None:
    """Called by the clip once its norm is taken: drops what the step recorded and records the next backward's
    gradients. Collectives that average gradients in place leave the version counter alone, hence one process."""
    global _armed
    _recorded.clear()
    _armed = single_process and env_flag("HALO_WEIGHT_GRAD_NORMS")
