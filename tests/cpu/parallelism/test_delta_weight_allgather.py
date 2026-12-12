#!/usr/bin/env python
"""The changed-weights FSDP2 all-gather (HALO_DELTA_WEIGHT_ALLGATHER) trains bit for bit like the dense gather on gloo
ranks with uneven shards: plain steps, grad-accumulation windows, a reshard between steps (eval, save) and weights
edited outside the optimizer; and its bitmap codec round-trips."""

import contextlib
import dataclasses
import datetime
import hashlib
import json
import os
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor

from halo.distributed import delta_weight_allgather, fsdp
from halo.distributed.fsdp import (
    IdentityParamSet,
    apply_fsdp2_per_layer,
    fsdp2_modules,
    mixed_precision_policy,
    reshard_fsdp2_modules,
)
from halo.kernels.bitmask_delta import (
    apply_changed,
    bitmap_bytes,
    block_slots,
    changed_bits,
    pack_changed,
)
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

WORLD = 3  # Uneven: the tiny model's row counts do not divide by 3, so shards carry padding.
PG_TIMEOUT = datetime.timedelta(seconds=120)
VOCAB = 128
STEPS = 4
MICROBATCHES = 2
LR = 1e-3


@dataclasses.dataclass(frozen=True)
class Case:
    window: bool = False  # Two microbatches per step, the reduce deferred to the last.
    reshard: bool = False  # Every module resharded between steps, as before an eval or a save.
    edit: bool = False  # One rank's shard of a weight edited outside the optimizer between steps.
    drop: bool = False  # One rank loses its held copy of the first unit once: every rank must gather it dense.
    dtype: str = "bfloat16"
    # The tiny model's changes cost more than its dense gather, so the other cases lift the dense cutoff to reach the
    # delta path; this one keeps it and gathers dense every step.
    cutoff: bool = False
    # "split": rank 1's memory budget frees every copy but the last to decide, rank 0 keeps all; "tight": every rank's does.
    budget: str = ""

    @property
    def name(self) -> str:
        changed = {key: value for key, value in dataclasses.asdict(self).items() if value != getattr(Case, key)}
        return "-".join(f"{key}={value}" for key, value in changed.items()) or "base"


CASES = [
    Case(),
    Case(window=True),
    Case(reshard=True),
    Case(edit=True),
    Case(dtype="float32"),
    Case(cutoff=True),
    Case(drop=True),
    Case(budget="split"),
    Case(budget="tight"),
]


def _digest(tensor: torch.Tensor) -> str:
    local = (tensor.to_local() if isinstance(tensor, DTensor) else tensor).detach().contiguous().reshape(-1)
    return hashlib.sha256(local.view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


def _ids(step: int, micro: int, rank: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(10_000 * step + 100 * micro + rank)
    return torch.randint(0, VOCAB, (1, 12), generator=generator)


def _train(case: Case, delta: bool, mesh) -> dict:
    os.environ[delta_weight_allgather.DELTA_WEIGHT_ALLGATHER_ENV] = "1" if delta else "0"
    dtype = getattr(torch, case.dtype)
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"], overrides={"num_hidden_layers": 4, "vocab_size": VOCAB})
    model.to(dtype).train()
    comms = []
    real = fsdp.DeltaWeightAllGather

    def build(*args, **kwargs):
        comms.append(real(*args, **kwargs))
        return comms[-1]

    tight = case.budget == "tight" or (case.budget == "split" and dist.get_rank() == 1)
    # A rank whose GPU is "full": nothing allocated beyond the anchor fits, so only the last group to decide keeps.
    budget = (
        delta_weight_allgather.HeldCopyBudget(allocated=lambda: 1, reserved=lambda: 1, capacity=0) if tight else None
    )
    policy = mixed_precision_policy(dtype, fp32_reduce=False, cast_forward_inputs=True)
    with (
        patch.object(fsdp, "DeltaWeightAllGather", build),
        patch.object(fsdp, "HeldCopyBudget", lambda: budget or delta_weight_allgather.HeldCopyBudget()),
    ):
        apply_fsdp2_per_layer(model, mesh, policy, False, IdentityParamSet())
    record = _steps(case, model, comms)
    record["stats"] = [comm.stats for comm in comms]
    return record


def _steps(case: Case, model: nn.Module, comms: list) -> dict:
    lifted = contextlib.nullcontext() if case.cutoff else patch.object(delta_weight_allgather, "DENSE_FRACTION", 1e9)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=LR, foreach=False)
    rank = dist.get_rank()
    record = {"loss": [], "weights": []}
    with lifted:
        for step in range(STEPS):
            microsteps = MICROBATCHES if case.window else 1
            total = 0.0
            for micro in range(microsteps):
                for module in fsdp2_modules(model):
                    module.set_requires_gradient_sync(micro == microsteps - 1, recurse=False)
                ids = _ids(step, micro, rank)
                logits = model(input_ids=ids).logits.float()
                loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), ids[:, 1:].reshape(-1))
                loss.backward()
                total += float(loss.detach())
            optimizer.step()
            model.zero_grad()
            if case.reshard:
                reshard_fsdp2_modules(model)
            if case.drop and comms and rank == 1 and step == 1:
                comms[0].fsdp_params[0].all_gather_outputs[0].untyped_storage().resize_(0)
            if case.edit and rank == 1:
                with torch.no_grad():
                    params[3].to_local().view(-1)[:5] += 1.0
            record["loss"].append(total)
            record["weights"].append([_digest(p) for p in params])
    return record


def _attempt(case: Case, delta: bool, mesh) -> dict:
    try:
        return _train(case, delta, mesh)
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"}


def _worker(rank: int, out: str) -> None:
    mesh = init_device_mesh("cpu", (WORLD,))
    results = {f"{case.name}|{delta}": _attempt(case, delta, mesh) for case in CASES for delta in (False, True)}
    with open(f"{out}.{rank}", "w") as fh:
        json.dump(results, fh)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("delta_gather") / "runs")
    run_gloo_ranks(_worker, WORLD, out, pg_timeout=PG_TIMEOUT)
    per_rank = []
    for rank in range(WORLD):
        with open(f"{out}.{rank}") as fh:
            per_rank.append(json.load(fh))
    return per_rank


def _ok(record: dict, name: str) -> dict:
    if "error" in record:
        pytest.fail(f"{name} raised: {record['error']}")
    return record


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_delta_gather_trains_bit_for_bit_like_dense(runs, case):
    for rank_runs in runs:
        dense = _ok(rank_runs[f"{case.name}|False"], f"{case.name} dense")
        delta = _ok(rank_runs[f"{case.name}|True"], f"{case.name} delta")
        assert dense["stats"] == [], "the switch off must install no changed-weights gather"
        for key in ("loss", "weights"):
            assert delta[key] == dense[key], f"{case.name}: {key} differs from the dense gather"


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_every_gather_with_a_held_copy_sends_changes_only(runs, case):
    stats = _ok(runs[0][f"{case.name}|True"], case.name)["stats"]
    assert len(stats) == 3, "two decoder units of two layers and the root each get the gather"
    gathers = STEPS * (MICROBATCHES if case.window else 1)
    for index, each in enumerate(stats):
        if case.cutoff:
            assert each["dense"] == gathers and each["delta"] == 0, "changes that cost the dense bytes gather dense"
            continue
        dense = 2 if case.drop and index == 0 else 1
        if case.budget:
            # The root (lm_head) reduces last, at the backward's final callback, so it alone keeps its copy on a full
            # rank; the units gather dense every step on every rank, since one rank freed them.
            dense = 1 if index == 2 else gathers
        assert each["dense"] == dense, f"group {index}: dense gathers"
        assert each["delta"] == gathers - dense
        if each["delta"]:
            assert each["sent"] > 0 and each["dense_bytes"] > 0


def test_a_full_rank_frees_while_its_peers_keep(runs):
    kept = [_ok(rank_runs["budget=split|True"], "split")["stats"] for rank_runs in runs]
    assert all(each["freed"] == 0 for each in kept[0]), "rank 0 has room for every copy"
    assert [each["freed"] > 0 for each in kept[1]] == [True, True, False], "rank 1 frees all but the last to decide"


def test_budget_counts_what_the_backward_still_allocates():
    class Group:
        def __init__(self, shard, held):
            self.shard_bytes, self.held_bytes = shard, held

    gib = 2**30
    groups = [Group(gib, 8 * gib) for _ in range(3)]

    def decide(allocated, reserved):
        allocated, reserved = iter(allocated), iter(reserved)
        budget = delta_weight_allgather.HeldCopyBudget(
            allocated=lambda: next(allocated) * gib, reserved=lambda: next(reserved) * gib, capacity=96 * gib
        )
        budget.groups = groups
        return [budget.keep(group) for group in groups]

    with patch.dict(os.environ, {delta_weight_allgather.DELTA_WEIGHT_ALLGATHER_RESERVE_ENV: "8"}):
        # Room is 96 - 8 = 88 GiB of reserved memory; coming is 18, 17, then 0 GiB.
        # Free room: reserved 60 + 18 <= 88, 61 + 17 <= 88, 62 <= 88: every copy kept.
        assert decide([55, 56, 57], [60, 61, 62]) == [True, True, True]
        # Reserved well above allocated (fragmentation): 75 + 18 and 76 + 17 pass the room; only the last copy fits.
        assert decide([55, 56, 57], [75, 76, 77]) == [False, False, True]
        # Near full, the dense level decides: the anchor is the first allocation, 80; 80 + 18 and 79 + 17 pass it,
        # 70 + 0 does not.
        assert decide([80, 79, 70], [90, 90, 90]) == [False, False, True]
        # Above the anchor and out of room: nothing kept.
        assert decide([80, 79, 81], [90, 90, 90]) == [False, False, False]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("n", [1, 1023, 1024, 5000])
def test_bitmap_codec_round_trips(dtype, n):
    generator = torch.Generator().manual_seed(n)
    old = torch.randn(n, generator=generator).to(dtype)
    new = old.clone()
    as_int = torch.int16 if dtype.itemsize == 2 else torch.int32
    # One-step changes, and a large jump at both ends that must escape to its whole value.
    picked = torch.rand(n, generator=generator) < 0.3
    new.view(as_int)[picked] += 1
    new[0] = old[0] + 1000.0
    new[-1] = old[-1] + 1000.0
    bits = torch.empty(bitmap_bytes(n), dtype=torch.uint8)
    stats = changed_bits(old, new, bits)
    changed = old.view(as_int) != new.view(as_int)
    slots, (changes, escapes) = block_slots(stats)
    assert int(changes) == int(changed.sum())
    assert int(escapes) == (1 if n == 1 else 2)
    # The escaped values start after every change byte, as the gather lays them out.
    base = -(-int(changes) // 16) * 16
    payload = torch.zeros(base + dtype.itemsize * int(escapes), dtype=torch.uint8)
    slots[:, 1] += base // dtype.itemsize
    pack_changed(old, new, bits, slots, payload)
    out = torch.empty_like(old)
    apply_changed(old, bits, slots, payload, out)
    assert torch.equal(out.view(torch.uint8), new.view(torch.uint8))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
