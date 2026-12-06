#!/usr/bin/env python
"""GptOss's SM120 expert-bias gradient sums a receive past ``BIAS_GRAD_CHUNKED_ROWS`` rows through chunked kernels that
the warm-up's few rows per expert never launch; the GEMM warm-up launches them too, so none compiles between a
dispatch and its combine."""

import pytest
import torch

from halo.distributed.expert_parallel.families import gpt_oss as gpt_oss_layer
from halo.kernels import grouped_mm_sm120
from halo.kernels.grouped_mm_sm120 import BIAS_GRAD_CHUNK, BIAS_GRAD_CHUNKED_ROWS, warm_grouped_bias_grad
from halo.kernels.lowp.spec import LowpSpec
from tests.common.grouped_gemm_layers import gemm_layer


def _warm(monkeypatch, layer, serves: bool) -> list[tuple]:
    calls = []
    monkeypatch.setattr(gpt_oss_layer, "supports_sm120_kernel", lambda device, dtype: serves)
    monkeypatch.setattr(gpt_oss_layer, "warm_grouped_bias_grad", lambda *args: calls.append(args))
    layer._warm_expert_gemm(torch.device("cpu"), torch.bfloat16, layer.hidden_dim)
    return calls


@pytest.mark.parametrize("layout", ["ep1", "ep2"])
def test_the_gemm_warm_up_warms_every_bias_width_where_the_sm120_kernels_serve(monkeypatch, layout):
    layer = gemm_layer("gpt_oss", layout, "defaults")
    calls = _warm(monkeypatch, layer, serves=True)
    attrs = (*layer._deinterleaved_gate_up_attrs(), "down_proj")
    widths = {getattr(layer, f"{attr}_bias").shape[-1] for attr in attrs}
    assert calls == [(layer.experts_per_rank, widths, torch.device("cpu"), torch.bfloat16)]


def test_no_bias_warm_up_where_the_kernels_do_not_serve(monkeypatch):
    assert _warm(monkeypatch, gemm_layer("gpt_oss", "ep2", "defaults"), serves=False) == []


def test_no_bias_warm_up_under_low_precision_expert_compute(monkeypatch):
    layer = gemm_layer("gpt_oss", "ep2", "defaults")
    layer.set_lowp_compute(LowpSpec(precision="fp8"), weight_cacheable=True)
    assert _warm(monkeypatch, layer, serves=True) == []


def test_the_bias_warm_up_reaches_the_chunked_kernels(monkeypatch):
    """Every width runs the chunked pass and the reduce of its tile sums, the two launches a long receive takes."""
    launches = []

    def row_sums(grad, offs, dtype, chunk=0):
        launches.append((grad.shape[0], grad.shape[1], grad.dtype, dtype, chunk, offs.dtype))
        assert int(offs[-1]) <= grad.shape[0]
        rows = -(-grad.shape[0] // chunk) + offs.shape[0] if chunk else offs.shape[0]
        return torch.zeros((rows, grad.shape[1]), dtype=dtype)

    monkeypatch.setattr(grouped_mm_sm120, "_group_row_sums", row_sums)
    groups, width = 4, 16
    warm_grouped_bias_grad(groups, {width}, torch.device("cpu"), torch.bfloat16)
    rows = BIAS_GRAD_CHUNKED_ROWS + 1
    tiles = -(-rows // BIAS_GRAD_CHUNK) + groups
    assert launches[0] == (rows, width, torch.bfloat16, torch.float32, BIAS_GRAD_CHUNK, torch.int32)
    assert launches[1][1:] == (width, torch.float32, torch.bfloat16, 0, torch.int32)
    assert launches[1][0] == tiles
    assert len(launches) == 2


def test_the_warm_up_offsets_end_at_every_row(monkeypatch):
    """The group ends cover the whole receive, so the chunked pass sums real tiles in every group."""
    seen = []
    monkeypatch.setattr(
        grouped_mm_sm120, "grouped_bias_grad", lambda grad, offs, dtype: seen.append((grad.shape[0], offs.tolist()))
    )
    warm_grouped_bias_grad(3, {8}, torch.device("cpu"), torch.bfloat16)
    ((rows, offs),) = seen
    assert rows > BIAS_GRAD_CHUNKED_ROWS
    assert offs[-1] == rows and offs == sorted(offs) and offs[0] > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
