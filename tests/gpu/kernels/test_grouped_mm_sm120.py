#!/usr/bin/env python
"""The SM120 grouped GEMM against an fp32 per-group reference: forward, input and weight gradients, the bias epilogue
and its gradient, an empty group, ragged groups past a tile, and the dispatch that serves it from ``grouped_mm``."""

import sys
from unittest import mock

import torch
import torch.nn.functional as F

from halo.kernels import grouped_mm as dispatch
from halo.kernels.fused_glu import GluCombine
from halo.kernels.grouped_mm import (
    grouped_gate_up_glu_with_bias,
    grouped_mm,
    grouped_mm_with_bias,
    runs_sm120_kernel,
)
from halo.kernels.grouped_mm_sm120 import (
    BIAS_GRAD_CHUNK,
    BIAS_GRAD_CHUNKED_ROWS,
    grouped_bias_grad,
    grouped_rows_mm,
    grouped_weight_grad,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

# bf16 against fp32 over K = 2880 (gpt-oss-20b's expert width): the dispatch path's own error, a few ULP of the output.
REL_TOL = 4e-3
EXPERTS, K, N = 8, 2880, 1536
# Ragged groups: one empty, one under a tile, one past several tiles, none on a tile edge.
GROUP_ROWS = (0, 17, 300, 129, 1, 455, 64, 230)


def _offs():
    return torch.tensor(GROUP_ROWS, device="cuda").cumsum(0).to(torch.int32)


def _per_group(fn):
    """``fn(group, start, end)`` stacked over the groups."""
    out, start = [], 0
    for group, end in enumerate(_offs().tolist()):
        out.append(fn(group, start, end))
        start = end
    return out


def _rel(got, want):
    return ((got.float() - want).norm() / want.norm()).item()


def _operands():
    torch.manual_seed(0)
    rows = sum(GROUP_ROWS)
    a = torch.randn(rows, K, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(EXPERTS, K, N, device="cuda", dtype=torch.bfloat16) * 0.02
    grad = torch.randn(rows, N, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(EXPERTS, N, device="cuda", dtype=torch.bfloat16)
    return a, b, grad, bias


def test_forward_and_input_gradient_match_the_per_group_product():
    a, b, grad, _ = _operands()
    want = torch.cat(_per_group(lambda g, s, e: a[s:e].float() @ b[g].float()))
    want_dx = torch.cat(_per_group(lambda g, s, e: grad[s:e].float() @ b[g].float().T))
    assert _rel(grouped_rows_mm(a, b, _offs()), want) < REL_TOL
    # The input gradient reads the weight transposed (K-contiguous), the layout with its own tile.
    assert _rel(grouped_rows_mm(grad, b.transpose(-2, -1), _offs()), want_dx) < REL_TOL


def test_weight_gradient_matches_and_an_empty_group_gets_zero():
    a, _, grad, _ = _operands()
    want = torch.stack(_per_group(lambda g, s, e: a[s:e].float().T @ grad[s:e].float()))
    got = grouped_weight_grad(a, grad, _offs())
    assert _rel(got, want) < REL_TOL
    assert torch.count_nonzero(got[0]) == 0


def test_the_bias_epilogue_and_its_gradient():
    a, b, grad, bias = _operands()
    want = torch.cat(_per_group(lambda g, s, e: a[s:e].float() @ b[g].float() + bias[g].float()))
    assert _rel(grouped_rows_mm(a, b, _offs(), bias=bias), want) < REL_TOL
    want_bias = torch.stack(_per_group(lambda g, s, e: grad[s:e].float().sum(0)))
    got_bias = grouped_bias_grad(grad, _offs(), torch.float32)
    assert torch.allclose(got_bias, want_bias, rtol=1e-4, atol=1e-2)


def test_bias_gradient_summed_in_row_tiles_matches_the_per_group_sum():
    """Past ``BIAS_GRAD_CHUNKED_ROWS`` rows: an empty group, groups under, on and one past a tile, and one group
    holding most of the rows over several tiles, at a width off the column tile."""
    torch.manual_seed(0)
    group_rows = (0, 3, 5 * BIAS_GRAD_CHUNK + 77, BIAS_GRAD_CHUNK + 1, BIAS_GRAD_CHUNK, 700, 1, BIAS_GRAD_CHUNKED_ROWS)
    ends = torch.tensor(group_rows, device="cuda").cumsum(0)
    grad = torch.randn(sum(group_rows), 300, device="cuda", dtype=torch.bfloat16)
    want = torch.stack(
        [grad[end - rows : end].double().sum(0) for rows, end in zip(group_rows, ends.tolist(), strict=True)]
    )
    got = grouped_bias_grad(grad, ends.to(torch.int32), torch.float32)
    assert torch.allclose(got.double(), want, rtol=1e-5, atol=1e-3)
    assert torch.count_nonzero(got[0]) == 0


def test_autograd_through_the_bias_function_matches_an_fp32_reference():
    """Output and all three gradients, against fp32 autograd over the per-group products."""
    a0, b0, grad, bias0 = _operands()
    a, b, bias = (t.clone().requires_grad_() for t in (a0, b0, bias0))
    grouped_mm_with_bias(a, b, bias, offs=_offs()).backward(grad)
    ra, rb, rbias = (t.float().requires_grad_() for t in (a0, b0, bias0))
    want = torch.cat(_per_group(lambda g, s, e: ra[s:e] @ rb[g] + rbias[g]))
    want.backward(grad.float())
    assert _rel(grouped_mm_with_bias(a0, b0, bias0, offs=_offs()), want.detach()) < REL_TOL
    for got, ref in ((a.grad, ra.grad), (b.grad, rb.grad), (bias.grad, rbias.grad)):
        assert _rel(got, ref) < REL_TOL


def test_grouped_mm_dispatches_bf16_to_the_kernel_and_the_rest_to_torch():
    a, b, grad, _ = _operands()
    assert runs_sm120_kernel(a, b, _offs())
    assert not runs_sm120_kernel(a.float(), b.float(), _offs())
    assert not runs_sm120_kernel(a, b, None)
    a = a.clone().requires_grad_()
    b = b.clone().requires_grad_()
    with mock.patch.object(dispatch.F, "grouped_mm", wraps=F.grouped_mm) as stock:
        grouped_mm(a, b, offs=_offs()).backward(grad)
    assert not stock.called  # forward, input and weight gradients all on the kernel


def _gate_up_glu_pair(group_rows, k=K, n=N):
    """The fused gate/up GLU and the three-launch path over the same operands, outputs and every gradient."""
    torch.manual_seed(1)
    offs = torch.tensor(group_rows, device="cuda").cumsum(0).to(torch.int32)
    rows = sum(group_rows)
    x0 = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
    # Large enough that both GptOss clamps (gate above 7, up beyond +-7) bind on some elements.
    banks = [torch.randn(EXPERTS, k, n, device="cuda", dtype=torch.bfloat16) * 0.1 for _ in range(2)]
    biases = [torch.randn(EXPERTS, n, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
    grad = torch.randn(rows, n, device="cuda", dtype=torch.bfloat16)
    combine = GluCombine.gptoss(1.702, 7.0)
    results = []
    for fused in (True, False):
        x, gate_w, up_w, gate_b, up_b = (t.clone().requires_grad_() for t in (x0, *banks, *biases))
        if fused:
            out = grouped_gate_up_glu_with_bias(x, gate_w, up_w, gate_b, up_b, combine, offs=offs)
        else:
            out = combine(
                grouped_mm_with_bias(x, gate_w, gate_b, offs=offs), grouped_mm_with_bias(x, up_w, up_b, offs=offs)
            )
        out.backward(grad)
        results.append([out.detach(), x.grad, gate_w.grad, up_w.grad, gate_b.grad, up_b.grad])
    return results


def test_fused_gate_up_glu_is_the_three_launch_path_bit_for_bit():
    """Output and the five gradients: ragged groups with an empty one, one row, every row on one expert, and widths
    off every tile."""
    cases = (
        (GROUP_ROWS, K, N),
        ((1,) + (0,) * (EXPERTS - 1), K, N),
        ((0,) * (EXPERTS - 1) + (777,), K, N),
        (GROUP_ROWS, 1000, 1500),
    )
    for group_rows, k, n in cases:
        fused, plain = _gate_up_glu_pair(group_rows, k, n)
        same = [torch.equal(f, p) for f, p in zip(fused, plain, strict=True)]
        assert all(same), (group_rows, k, n, same)


def test_fused_gate_up_glu_peaks_no_higher_than_the_three_launch_path():
    """Forward and backward of one layer's gate/up/GLU at 8,192 rows, peak allocation above what both hold before."""
    torch.manual_seed(2)
    rows = 8192
    offs = torch.linspace(0, rows, EXPERTS + 1, device="cuda")[1:].to(torch.int32)
    combine = GluCombine.gptoss(1.702, 7.0)
    peaks = []
    for fused in (True, False):
        x = torch.randn(rows, K, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        gate_w, up_w = (
            (torch.randn(EXPERTS, K, N, device="cuda", dtype=torch.bfloat16) * 0.02).requires_grad_() for _ in range(2)
        )
        gate_b, up_b = (
            torch.zeros(EXPERTS, N, device="cuda", dtype=torch.bfloat16, requires_grad=True) for _ in range(2)
        )
        grad = torch.randn(rows, N, device="cuda", dtype=torch.bfloat16)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        if fused:
            out = grouped_gate_up_glu_with_bias(x, gate_w, up_w, gate_b, up_b, combine, offs=offs)
        else:
            out = combine(
                grouped_mm_with_bias(x, gate_w, gate_b, offs=offs), grouped_mm_with_bias(x, up_w, up_b, offs=offs)
            )
        out.backward(grad)
        torch.cuda.synchronize()
        peaks.append(torch.cuda.max_memory_allocated() - start)
        del x, gate_w, up_w, gate_b, up_b, grad, out
    assert peaks[0] <= peaks[1], (
        f"fused peak {peaks[0] / 2**20:.0f} MiB over the three-launch {peaks[1] / 2**20:.0f} MiB"
    )


@gpu_test_main(exact_world_size=1, prefix="grouped_mm_sm120", partial_state=False)
def run(ctx) -> dict:
    log(f"SM120 grouped GEMM tests on {torch.cuda.get_device_name()}")
    checks: dict[str, bool] = {}
    record_check(
        checks,
        "fused_gate_up_glu_is_the_three_launch_path_bit_for_bit",
        test_fused_gate_up_glu_is_the_three_launch_path_bit_for_bit,
    )
    record_check(
        checks,
        "fused_gate_up_glu_peaks_no_higher_than_the_three_launch_path",
        test_fused_gate_up_glu_peaks_no_higher_than_the_three_launch_path,
    )
    record_check(
        checks,
        "forward_and_input_gradient_match_the_per_group_product",
        test_forward_and_input_gradient_match_the_per_group_product,
    )
    record_check(
        checks,
        "weight_gradient_matches_and_an_empty_group_gets_zero",
        test_weight_gradient_matches_and_an_empty_group_gets_zero,
    )
    record_check(checks, "the_bias_epilogue_and_its_gradient", test_the_bias_epilogue_and_its_gradient)
    record_check(
        checks,
        "bias_gradient_summed_in_row_tiles_matches_the_per_group_sum",
        test_bias_gradient_summed_in_row_tiles_matches_the_per_group_sum,
    )
    record_check(
        checks,
        "autograd_through_the_bias_function_matches_an_fp32_reference",
        test_autograd_through_the_bias_function_matches_an_fp32_reference,
    )
    record_check(
        checks,
        "grouped_mm_dispatches_bf16_to_the_kernel_and_the_rest_to_torch",
        test_grouped_mm_dispatches_bf16_to_the_kernel_and_the_rest_to_torch,
    )
    return {"checks": checks}


if __name__ == "__main__":
    if torch.cuda.get_device_capability()[0] != 12:
        log("SKIP: the SM120 grouped GEMM runs on compute capability 12.x only")
        sys.exit(0)
    run()
