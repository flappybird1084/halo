#!/usr/bin/env python
"""The norms the SM120 weight-gradient kernel records stand in for the clip's read of a gradient only while that
gradient is the parameter's whole, unmodified ``.grad``. The kernel is Triton, so the dispatch gate is patched open and
the checks run on any CUDA device."""

import pytest
import torch

from halo.kernels import grouped_mm as dispatch
from halo.kernels import weight_grad_norms
from halo.kernels.grouped_mm import grouped_mm, grouped_mm_with_bias
from halo.trainers.parallelism.grad_clipping import local_grad_norm_sq

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the weight-gradient kernel runs on CUDA")

EXPERTS, K, N = 8, 2880, 1536
# One empty group, one under a tile, several past it.
GROUP_ROWS = (0, 17, 300, 129, 1, 455, 64, 230)
# fp32 sums of the same bf16 values in another order.
REL_TOL = 1e-6


@pytest.fixture
def armed(monkeypatch):
    monkeypatch.setattr(dispatch, "_device_is_sm120", lambda index: True)
    monkeypatch.setenv("HALO_WEIGHT_GRAD_NORMS", "1")
    weight_grad_norms.rearm(True)
    yield
    monkeypatch.delenv("HALO_WEIGHT_GRAD_NORMS")
    weight_grad_norms.rearm(True)


def _backward(weight: torch.Tensor, bias: torch.Tensor | None = None) -> None:
    generator = torch.Generator(device="cuda").manual_seed(int(weight.grad is not None))
    rows = sum(GROUP_ROWS)
    x = torch.randn(rows, K, device="cuda", dtype=torch.bfloat16, generator=generator)
    offs = torch.tensor(GROUP_ROWS, device="cuda").cumsum(0).to(torch.int32)
    out = grouped_mm(x, weight, offs=offs) if bias is None else grouped_mm_with_bias(x, weight, bias, offs=offs)
    cotangent = torch.randn(out.shape, device="cuda", generator=generator).to(out.dtype)
    (out * cotangent).sum().backward()


def _weight() -> torch.nn.Parameter:
    torch.manual_seed(0)
    return torch.nn.Parameter(torch.randn(EXPERTS, K, N, device="cuda", dtype=torch.bfloat16) * 0.02)


def _norm_sq(grad: torch.Tensor) -> float:
    return grad.double().pow(2).sum().item()


def _read(monkeypatch) -> list[int]:
    """Element counts ``local_grad_norm_sq`` reads back, in call order."""
    read: list[int] = []
    foreach_norm = torch._foreach_norm
    monkeypatch.setattr(
        torch,
        "_foreach_norm",
        lambda shards, **kw: read.extend(s.numel() for s in shards) or foreach_norm(shards, **kw),
    )
    return read


@pytest.mark.parametrize("with_bias", [False, True], ids=["plain", "bias_epilogue"])
def test_a_recorded_norm_replaces_the_read_of_a_fresh_gradient(armed, monkeypatch, with_bias):
    weight = _weight()
    bias = torch.zeros(EXPERTS, N, device="cuda", dtype=torch.bfloat16, requires_grad=True) if with_bias else None
    other = torch.randn(1000, device="cuda", dtype=torch.bfloat16)
    _backward(weight, bias)
    read = _read(monkeypatch)
    got = local_grad_norm_sq([other, weight.grad], device="cuda").item()
    assert read == [other.numel()], "the bank's gradient was read back although the kernel recorded its norm"
    want = _norm_sq(other) + _norm_sq(weight.grad)
    assert abs(got - want) / want < REL_TOL
    assert _norm_sq(weight.grad[0]) == 0 and _norm_sq(weight.grad) > 0, "the empty group or the whole bank is zero"


def test_an_accumulated_or_modified_gradient_is_read_back(armed, monkeypatch):
    accumulated, scaled = _weight(), _weight()
    _backward(accumulated)
    _backward(accumulated)
    _backward(scaled)
    scaled.grad.mul_(0.5)
    read = _read(monkeypatch)
    for weight in (accumulated, scaled):
        got = local_grad_norm_sq([weight.grad], device="cuda").item()
        assert abs(got - _norm_sq(weight.grad)) / _norm_sq(weight.grad) < REL_TOL
    assert read == [accumulated.numel(), scaled.numel()]


def test_the_clip_drops_a_step_s_records_and_nothing_is_recorded_unarmed(armed, monkeypatch):
    weight = _weight()
    _backward(weight)
    stale = weight.grad
    weight_grad_norms.rearm(True)
    read = _read(monkeypatch)
    local_grad_norm_sq([stale], device="cuda")
    monkeypatch.setenv("HALO_WEIGHT_GRAD_NORMS", "0")
    weight_grad_norms.rearm(True)
    weight.grad = None
    _backward(weight)
    local_grad_norm_sq([weight.grad], device="cuda")
    assert read == [weight.numel()] * 2


def test_recording_leaves_autograd_adopting_the_kernel_s_output(armed, monkeypatch):
    """A second reference to the output would make autograd copy the bank into ``.grad``."""
    written = []
    record = weight_grad_norms.record
    monkeypatch.setattr(
        weight_grad_norms, "record", lambda w, grad, sq: written.append(grad.data_ptr()) or record(w, grad, sq)
    )
    weight = _weight()
    _backward(weight)
    assert written == [weight.grad.data_ptr()]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
