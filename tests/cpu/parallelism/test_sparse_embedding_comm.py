#!/usr/bin/env python
"""FSDP2 used-row embedding collectives (HALO_SPARSE_EMBEDDING_COMM) train bit for bit like the dense ones on gloo
ranks: one lookup per step, deferred reduces over microbatches, a second lookup of new rows in one forward, and the
dense fallback when the step uses most of the vocabulary."""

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

from halo.distributed import fsdp, sparse_embedding_comm
from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, fsdp2_modules, mixed_precision_policy
from tests.common.gloo import run_gloo_ranks
from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

WORLD = 2
PG_TIMEOUT = datetime.timedelta(seconds=120)
VOCAB = 512
STEPS = 2
MICROBATCHES = 2
LR = 0.05


@dataclasses.dataclass(frozen=True)
class Case:
    raf: bool = False
    window: bool = False  # Microbatches with the reduce deferred to the last one.
    second_lookup: bool = False  # The forward looks the embedding up again on rows the first lookup did not use.
    wide: bool = False  # Rows spread over the whole vocabulary: the dense fallback.
    fp32_reduce: bool = True

    @property
    def name(self) -> str:
        changed = {key: value for key, value in dataclasses.asdict(self).items() if value != getattr(Case, key)}
        return "-".join(f"{key}={value}" for key, value in changed.items()) or "base"


CASES = [
    Case(),
    Case(raf=True),
    Case(fp32_reduce=False),
    Case(window=True),
    Case(window=True, raf=True),
    Case(second_lookup=True),
    Case(wide=True),
]


def _ids(case: Case, step: int, micro: int, rank: int, salt: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(10_000 * step + 100 * micro + 10 * salt + rank)
    if case.wide:
        return torch.randint(0, VOCAB, (1, 3 * VOCAB), generator=generator)
    # A few rows in each shard half, different per rank, step and microbatch.
    pool = torch.tensor([3, 7, 11, 100, 200, 260, 300, 301, 450, 511]) + 5 * salt
    return pool[torch.randint(0, len(pool), (1, 9), generator=generator)].clamp(max=VOCAB - 1)


def _digest(tensor: torch.Tensor) -> str:
    local = (tensor.to_local() if isinstance(tensor, DTensor) else tensor).detach().contiguous().reshape(-1)
    return hashlib.sha256(local.view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


def _loss(case: Case, model: nn.Module, ids: torch.Tensor, extra: torch.Tensor | None) -> torch.Tensor:
    logits = model(input_ids=ids).logits.float()
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), ids[:, 1:].reshape(-1))
    if extra is not None:
        loss = loss + model.get_input_embeddings()(extra).float().square().mean()
    return loss


def _train(case: Case, sparse: bool, mesh) -> dict:
    os.environ[sparse_embedding_comm.SPARSE_EMBEDDING_COMM_ENV] = "1" if sparse else "0"
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"], overrides={"num_hidden_layers": 2, "vocab_size": VOCAB})
    model.train()
    states = []
    real_install = sparse_embedding_comm.install_sparse_embedding_comm

    def install(embedding, group):
        states.append(real_install(embedding, group))
        return states[-1]

    policy = mixed_precision_policy(torch.bfloat16, fp32_reduce=case.fp32_reduce, cast_forward_inputs=True)
    with patch.object(fsdp, "install_sparse_embedding_comm", install):
        apply_fsdp2_per_layer(model, mesh, policy, case.raf, IdentityParamSet())
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=LR)
    rank = dist.get_rank()
    record = {"loss": [], "grads": [], "weights": []}
    for step in range(STEPS):
        microsteps = MICROBATCHES if case.window else 1
        total = 0.0
        for micro in range(microsteps):
            for module in fsdp2_modules(model):
                module.set_requires_gradient_sync(micro == microsteps - 1, recurse=False)
            extra = _ids(case, step, micro, rank, salt=1) if case.second_lookup else None
            loss = _loss(case, model, _ids(case, step, micro, rank), extra)
            loss.backward()
            total += float(loss)
        record["loss"].append(total)
        record["grads"].append([_digest(p.grad) for p in params])
        optimizer.step()
        model.zero_grad()
        record["weights"].append([_digest(p) for p in params])
    record["stats"] = states[0].stats if states else None
    return record


def _attempt(case: Case, sparse: bool, mesh) -> dict:
    try:
        return _train(case, sparse, mesh)
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"}


def _worker(rank: int, out: str) -> None:
    mesh = init_device_mesh("cpu", (WORLD,))
    results = {f"{case.name}|{sparse}": _attempt(case, sparse, mesh) for case in CASES for sparse in (False, True)}
    with open(f"{out}.{rank}", "w") as fh:
        json.dump(results, fh)


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("sparse_embedding") / "runs")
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
def test_used_row_collectives_train_bit_for_bit_like_dense(runs, case):
    for rank_runs in runs:
        dense = _ok(rank_runs[f"{case.name}|False"], f"{case.name} dense")
        sparse = _ok(rank_runs[f"{case.name}|True"], f"{case.name} sparse")
        assert dense["stats"] is None, "the switch off must leave the embedding in the backbone's group"
        for key in ("loss", "grads", "weights"):
            assert sparse[key] == dense[key], f"{case.name}: {key} differs from the dense collectives"


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.name)
def test_each_case_takes_the_path_it_exercises(runs, case):
    stats = _ok(runs[0][f"{case.name}|True"], case.name)["stats"]
    gathers = STEPS * (MICROBATCHES if case.window and case.raf else 1)
    if case.wide:
        assert stats["sparse_gathers"] == 0 and stats["sparse_reduces"] == 0
        assert stats["dense_reduces"] == STEPS
    elif case.second_lookup:
        # The second lookup's new rows force a dense re-gather; the reduce still packs the union.
        assert stats["sparse_gathers"] == STEPS and stats["dense_gathers"] == STEPS
        assert stats["sparse_reduces"] == STEPS and stats["dense_reduces"] == 0
    else:
        assert stats["sparse_gathers"] >= gathers and stats["dense_gathers"] == 0
        assert stats["sparse_reduces"] == STEPS and stats["dense_reduces"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
