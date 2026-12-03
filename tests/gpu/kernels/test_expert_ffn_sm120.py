#!/usr/bin/env python
"""The lean-state SM120 expert FFN against the Functions it replaces: output and every gradient bit for bit, and two
``[rows, hidden]`` tensors fewer held for backward. The kernels are Triton, so the dispatch gate is patched open and
the checks run on any CUDA device."""

from unittest import mock

import torch

from halo.kernels import grouped_mm as dispatch
from halo.kernels.expert_ffn_sm120 import lean_expert_ffn
from halo.kernels.fused_glu import GluCombine
from halo.kernels.grouped_mm import grouped_mm_with_bias
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute
from halo.kernels.moe_route_sort import sort_routing_by_expert
from tests.common.harness import gpu_test_main, record_check

TOKENS, HIDDEN, WIDTH, EXPERTS, TOP_K = 1500, 320, 448, 8, 4
COMBINE = GluCombine.gptoss(1.702, 7.0)


def _operands():
    """Leaves in ``lean_expert_ffn`` order after the tokens and routing weights; expert 0 takes no token."""
    generator = torch.Generator(device="cuda").manual_seed(0)

    def leaf(*shape, scale):
        values = torch.randn(shape, device="cuda", generator=generator) * scale
        return values.to(torch.bfloat16).requires_grad_()

    # Scaled so that pre-activations pass the combine's clamps on both sides.
    tokens = leaf(TOKENS, HIDDEN, scale=3.0)
    banks = [leaf(EXPERTS, HIDDEN, WIDTH, scale=0.1), leaf(EXPERTS, HIDDEN, WIDTH, scale=0.1)]
    banks += [leaf(EXPERTS, WIDTH, HIDDEN, scale=0.05), leaf(EXPERTS, WIDTH, scale=1.0)]
    banks += [leaf(EXPERTS, WIDTH, scale=1.0), leaf(EXPERTS, HIDDEN, scale=1.0)]
    logits = torch.randn(TOKENS, EXPERTS - 1, device="cuda", generator=generator)
    top = logits.topk(TOP_K, dim=-1)
    weights = torch.softmax(top.values, dim=-1).requires_grad_()
    cotangent = torch.randn(TOKENS, HIDDEN, device="cuda", generator=generator).to(torch.bfloat16)
    return tokens, weights, banks, top.indices + 1, cotangent


def _reference(tokens, banks, sorted_weights, sorted_token_idx, inv_map, offs):
    gate_w, up_w, down_w, gate_bias, up_bias, down_bias = banks
    sorted_tokens = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
    gate = grouped_mm_with_bias(sorted_tokens, gate_w, gate_bias, offs=offs)
    up = grouped_mm_with_bias(sorted_tokens, up_w, up_bias, offs=offs)
    expert_out = grouped_mm_with_bias(COMBINE(gate, up), down_w, down_bias, offs=offs)
    return MoEWeightedUnpermute.apply(expert_out, sorted_weights, sorted_token_idx, inv_map)


def _lean(tokens, banks, sorted_weights, sorted_token_idx, inv_map, offs):
    return lean_expert_ffn(tokens, tuple(banks), COMBINE, sorted_weights, sorted_token_idx, inv_map, offs)


def _run(ffn, weights_need_grad: bool = True):
    """Output, gradients and the bytes the graph holds between forward and backward."""
    tokens, weights, banks, experts, cotangent = _operands()
    weights.requires_grad_(weights_need_grad)
    before = torch.cuda.memory_allocated()
    sorted_token_idx, sorted_weights, _, offs, inv_map = sort_routing_by_expert(experts, weights, EXPERTS, None)
    out = ffn(tokens, banks, sorted_weights.to(torch.bfloat16), sorted_token_idx, inv_map, offs)
    del sorted_token_idx, sorted_weights, offs, inv_map
    held = torch.cuda.memory_allocated() - before
    leaves = [tokens, *banks, *([weights] if weights_need_grad else [])]
    return out, torch.autograd.grad(out, leaves, cotangent), held


def test_output_and_every_gradient_match_bit_for_bit():
    for weights_need_grad in (True, False):
        want, want_grads, _ = _run(_reference, weights_need_grad)
        got, got_grads, _ = _run(_lean, weights_need_grad)
        assert torch.equal(got, want)
        assert all(grad.abs().sum() > 0 for grad in want_grads)
        mismatched = [i for i, (a, b) in enumerate(zip(got_grads, want_grads, strict=True)) if not torch.equal(a, b)]
        assert not mismatched, f"gradients {mismatched} differ (weights_need_grad={weights_need_grad})"


def test_the_graph_holds_two_row_tensors_fewer():
    row_tensor = TOKENS * TOP_K * 2 * (HIDDEN + WIDTH) // 2  # the sorted tokens and the combine, bf16
    *_, reference_held = _run(_reference)
    *_, lean_held = _run(_lean)
    assert reference_held - lean_held >= 0.95 * 2 * row_tensor, (reference_held, lean_held)


@gpu_test_main(exact_world_size=1, prefix="expert_ffn_sm120", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    with mock.patch.object(dispatch, "_device_is_sm120", lambda index: True):
        record_check(
            checks,
            "output_and_every_gradient_match_bit_for_bit",
            test_output_and_every_gradient_match_bit_for_bit,
        )
        record_check(checks, "the_graph_holds_two_row_tensors_fewer", test_the_graph_holds_two_row_tensors_fewer)
    return {"checks": checks}


if __name__ == "__main__":
    run()
