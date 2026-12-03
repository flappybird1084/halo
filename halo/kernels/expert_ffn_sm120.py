"""The SM120 bf16 expert FFN of a biased GLU MoE as two autograd Functions that save only what backward cannot rebuild:
the unsorted tokens instead of their expert-sorted copy, and the gate and up outputs without their combine. Backward
re-gathers and recombines bit for bit, so a layer that is not checkpointed holds two ``[rows, hidden]`` tensors fewer,
for one gather and one combine more. ``HALO_MOE_LEAN_BACKWARD`` forces it on or off; unset, the checkpointing plan
turns it on where that frees a layer from recompute."""

from __future__ import annotations

import torch
from torch.autograd import Function

from halo.env import env_str, parse_flag
from halo.kernels.fused_glu import GluCombine
from halo.kernels.grouped_mm import grouped_mm_grads
from halo.kernels.grouped_mm_sm120 import grouped_bias_grad, grouped_rows_mm
from halo.kernels.moe_permute import gather_reduce_rows, weighted_unpermute_grads

_forced = parse_flag(env_str("HALO_MOE_LEAN_BACKWARD", ""))
_planned = False
_offered_bytes = 0


def lean_backward_forced() -> bool | None:
    return _forced


def lean_backward_enabled() -> bool:
    return _planned if _forced is None else _forced


def offer_plain_layer_saving(nbytes: int) -> None:
    """A layer on the full saved set reports what the lean one would free it of, for the plan to price."""
    global _offered_bytes
    if _forced is None:
        _offered_bytes = max(_offered_bytes, nbytes)


def take_plain_layer_saving() -> int:
    """The largest saving offered since the last call."""
    global _offered_bytes
    offered, _offered_bytes = _offered_bytes, 0
    return offered


def plan_lean_backward(enabled: bool) -> None:
    global _planned
    _planned = enabled


class _GatherGateUp(Function):
    """``tokens[sorted_token_idx] @ W[g] + bias[g]`` for the gate and the up bank."""

    @staticmethod
    def forward(ctx, tokens, gate_w, up_w, gate_bias, up_bias, sorted_token_idx, inv_map, offs):
        sorted_tokens = tokens.index_select(0, sorted_token_idx)
        ctx.save_for_backward(tokens, gate_w, up_w, sorted_token_idx, inv_map, offs)
        ctx.bias_dtype = gate_bias.dtype
        gate = grouped_rows_mm(sorted_tokens, gate_w, offs, bias=gate_bias)
        return gate, grouped_rows_mm(sorted_tokens, up_w, offs, bias=up_bias)

    @staticmethod
    def backward(ctx, grad_gate, grad_up):
        tokens, gate_w, up_w, sorted_token_idx, inv_map, offs = ctx.saved_tensors
        needs_tokens, *needs = ctx.needs_input_grad
        sorted_tokens = tokens.index_select(0, sorted_token_idx)
        grad_sorted, weight_grads, bias_grads = None, [], []
        for half, (weight, grad) in enumerate(((gate_w, grad_gate), (up_w, grad_up))):
            grad = grad.contiguous()
            grad_rows, grad_weight = grouped_mm_grads(sorted_tokens, weight, grad, offs, needs_tokens, needs[half])
            if needs_tokens:
                grad_sorted = grad_rows if grad_sorted is None else grad_sorted + grad_rows
            weight_grads.append(grad_weight)
            bias_grads.append(grouped_bias_grad(grad, offs, ctx.bias_dtype) if needs[2 + half] else None)
        grad_tokens = gather_reduce_rows(grad_sorted, inv_map) if needs_tokens else None
        return grad_tokens, *weight_grads, *bias_grads, None, None, None


class _CombineDownUnpermute(Function):
    """``out[r] = sum_k w[j] * (combine(gate, up)[j] @ W[g] + bias[g])`` over ``j = inv_map[r, k]``."""

    @staticmethod
    def forward(ctx, gate, up, down_w, down_bias, weights, sorted_token_idx, inv_map, offs, combine):
        expert_out = grouped_rows_mm(combine.forward_rows(gate, up), down_w, offs, bias=down_bias)
        weights = weights.contiguous()
        ctx.weight_grad = ctx.needs_input_grad[4]
        ctx.save_for_backward(
            gate, up, down_w, expert_out if ctx.weight_grad else None, weights, sorted_token_idx, offs
        )
        ctx.combine, ctx.bias_dtype = combine, down_bias.dtype
        return gather_reduce_rows(expert_out, inv_map, weights)

    @staticmethod
    def backward(ctx, grad_out):
        gate, up, down_w, expert_out, weights, sorted_token_idx, offs = ctx.saved_tensors
        needs = ctx.needs_input_grad
        grad_expert, grad_weights = weighted_unpermute_grads(
            grad_out, expert_out, weights, sorted_token_idx, ctx.weight_grad
        )
        gated = ctx.combine.forward_rows(gate, up)
        grad_gated, grad_down_w = grouped_mm_grads(gated, down_w, grad_expert, offs, needs[0] or needs[1], needs[2])
        del gated
        grad_bias = grouped_bias_grad(grad_expert, offs, ctx.bias_dtype) if needs[3] else None
        grad_gate, grad_up = (None, None) if grad_gated is None else ctx.combine.backward_rows(gate, up, grad_gated)
        return grad_gate, grad_up, grad_down_w, grad_bias, grad_weights, None, None, None, None


def lean_expert_ffn(
    tokens: torch.Tensor,
    banks: tuple[torch.Tensor, ...],
    combine: GluCombine,
    sorted_weights: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    inv_map: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    """The routed output ``[T, H]`` of bf16 ``tokens`` through ``banks``, the gate, up and down weights then their
    biases, bit for bit ``MoEGatherPermute``, three ``grouped_mm_with_bias``, ``combine`` and
    ``MoEWeightedUnpermute``, gradients included; call only where :func:`runs_sm120_kernel` holds."""
    gate_w, up_w, down_w, gate_bias, up_bias, down_bias = banks
    gate, up = _GatherGateUp.apply(tokens, gate_w, up_w, gate_bias, up_bias, sorted_token_idx, inv_map, offs)
    return _CombineDownUnpermute.apply(
        gate, up, down_w, down_bias, sorted_weights, sorted_token_idx, inv_map, offs, combine
    )
