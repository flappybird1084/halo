#!/usr/bin/env python
"""The norms the SM120 weight-gradient kernel records stand in for the clip's read of a gradient only while that
gradient is the parameter's whole, unmodified ``.grad``. The kernel is Triton, so the dispatch gate is patched open and
the checks run on any CUDA device."""

import contextlib
import os
from unittest import mock

import torch

from halo.kernels import grouped_mm as dispatch
from halo.kernels import weight_grad_norms
from halo.kernels.grouped_mm import grouped_mm, grouped_mm_with_bias
from halo.trainers.parallelism.grad_clipping import local_grad_norm_sq
from tests.common.harness import gpu_test_main, record_check

EXPERTS, K, N = 8, 2880, 1536
# One empty group, one under a tile, several past it.
GROUP_ROWS = (0, 17, 300, 129, 1, 455, 64, 230)
# fp32 sums of the same bf16 values in another order.
REL_TOL = 1e-6


@contextlib.contextmanager
def _armed():
    """Yields the element counts ``local_grad_norm_sq`` reads back, in call order."""
    read: list[int] = []
    foreach_norm = torch._foreach_norm

    def counting(shards, **kwargs):
        read.extend(shard.numel() for shard in shards)
        return foreach_norm(shards, **kwargs)

    with (
        mock.patch.object(dispatch, "_device_is_sm120", lambda index: True),
        mock.patch.dict(os.environ, {"HALO_WEIGHT_GRAD_NORMS": "1"}),
        mock.patch.object(torch, "_foreach_norm", counting),
    ):
        weight_grad_norms.rearm(True)
        try:
            yield read
        finally:
            weight_grad_norms.rearm(False)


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


def test_a_recorded_norm_replaces_the_read_of_a_fresh_gradient():
    for with_bias in (False, True):
        weight = _weight()
        bias = torch.zeros(EXPERTS, N, device="cuda", dtype=torch.bfloat16, requires_grad=True) if with_bias else None
        other = torch.randn(1000, device="cuda", dtype=torch.bfloat16)
        with _armed() as read:
            _backward(weight, bias)
            got = local_grad_norm_sq([other, weight.grad], device="cuda").item()
        assert read == [other.numel()], "the bank's gradient was read back although the kernel recorded its norm"
        want = _norm_sq(other) + _norm_sq(weight.grad)
        assert abs(got - want) / want < REL_TOL
        assert _norm_sq(weight.grad[0]) == 0 and _norm_sq(weight.grad) > 0, "the empty group or the bank is zero"


def test_an_accumulated_or_modified_gradient_is_read_back():
    accumulated, scaled = _weight(), _weight()
    with _armed() as read:
        _backward(accumulated)
        _backward(accumulated)
        _backward(scaled)
        scaled.grad.mul_(0.5)
        for weight in (accumulated, scaled):
            got = local_grad_norm_sq([weight.grad], device="cuda").item()
            assert abs(got - _norm_sq(weight.grad)) / _norm_sq(weight.grad) < REL_TOL
    assert read == [accumulated.numel(), scaled.numel()]


def test_the_clip_drops_a_step_s_records_and_nothing_is_recorded_unarmed():
    weight = _weight()
    with _armed() as read:
        _backward(weight)
        stale = weight.grad
        weight_grad_norms.rearm(True)
        local_grad_norm_sq([stale], device="cuda")
        weight_grad_norms.rearm(False)
        weight.grad = None
        _backward(weight)
        local_grad_norm_sq([weight.grad], device="cuda")
    assert read == [weight.numel()] * 2


def test_recording_leaves_autograd_adopting_the_kernel_s_output():
    """A second reference to the output would make autograd copy the bank into ``.grad``."""
    written = []
    record = weight_grad_norms.record

    def recording(weight, grad, tile_norm_sq):
        written.append(grad.data_ptr())
        record(weight, grad, tile_norm_sq)

    weight = _weight()
    with _armed(), mock.patch.object(weight_grad_norms, "record", recording):
        _backward(weight)
    assert written == [weight.grad.data_ptr()]


@gpu_test_main(exact_world_size=1, prefix="weight_grad_norms", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "a_recorded_norm_replaces_the_read_of_a_fresh_gradient",
        test_a_recorded_norm_replaces_the_read_of_a_fresh_gradient,
    )
    record_check(
        checks,
        "an_accumulated_or_modified_gradient_is_read_back",
        test_an_accumulated_or_modified_gradient_is_read_back,
    )
    record_check(
        checks,
        "the_clip_drops_a_step_s_records_and_nothing_is_recorded_unarmed",
        test_the_clip_drops_a_step_s_records_and_nothing_is_recorded_unarmed,
    )
    record_check(
        checks,
        "recording_leaves_autograd_adopting_the_kernel_s_output",
        test_recording_leaves_autograd_adopting_the_kernel_s_output,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
