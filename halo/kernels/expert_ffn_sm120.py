"""The SM120 bf16 expert FFN of a biased GLU MoE as two autograd Functions that save only what backward cannot rebuild:
the unsorted tokens instead of their expert-sorted copy, and the gate and up outputs without their combine. Backward
re-gathers and recombines bit for bit, so a layer that is not checkpointed holds two ``[rows, hidden]`` tensors fewer,
for one gather and one combine more. ``HALO_MOE_LEAN_BACKWARD`` forces it on or off; unset, the checkpointing plan
turns it on where that frees a layer from recompute. ``HALO_MOE_DROP_EXPERT_OUTPUT`` also drops the expert output."""

from __future__ import annotations

import torch
from torch.autograd import Function

from halo.env import env_flag, env_str, parse_flag
from halo.kernels.fused_glu import GluCombine
from halo.kernels.grouped_mm import grouped_mm_grads
from halo.kernels.grouped_mm_sm120 import grouped_bias_grad, grouped_rows_mm
from halo.kernels.moe_permute import gather_reduce_rows, weighted_unpermute_grads

# The routing-weight gradient then comes from the down projection's input gradient, within bf16 rounding of today's.
DROP_EXPERT_OUTPUT = env_flag("HALO_MOE_DROP_EXPERT_OUTPUT")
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
    """``out[r] = sum_k w[j] * y[j]`` over ``j = inv_map[r, k]``, ``y = combine(gate, up) @ W[g] + bias[g]``. Without
    ``keep_expert_out`` the gradient of ``w[j]`` is ``<combine[j], d combine[j]> / w[j] + <d out[token of j], bias[g]>``
    in place of ``<d out[token of j], y[j]>``, so no ``y`` is saved, and ``output_unread`` returns zeros for an output
    whose values nothing reads (a checkpoint's recompute)."""

    @staticmethod
    def forward(
        ctx, gate, up, down_w, down_bias, weights, sorted_token_idx, sorted_expert_ids, inv_map, offs, combine, mode
    ):
        keep_expert_out, output_unread = mode
        weights = weights.contiguous()
        ctx.weight_grad, ctx.combine, ctx.keep_expert_out = ctx.needs_input_grad[4], combine, keep_expert_out
        saved = [gate, up, down_w, down_bias, weights, sorted_token_idx, sorted_expert_ids, offs]
        if output_unread:
            ctx.save_for_backward(*saved, None)
            return gate.new_zeros((inv_map.shape[0], down_w.shape[2]))
        expert_out = grouped_rows_mm(combine.forward_rows(gate, up), down_w, offs, bias=down_bias)
        ctx.save_for_backward(*saved, expert_out if ctx.weight_grad and keep_expert_out else None)
        return gather_reduce_rows(expert_out, inv_map, weights)

    @staticmethod
    def backward(ctx, grad_out):
        gate, up, down_w, down_bias, weights, sorted_token_idx, expert_ids, offs, expert_out = ctx.saved_tensors
        needs = ctx.needs_input_grad
        from_input_grad = ctx.weight_grad and not ctx.keep_expert_out
        # The bias term alone where y is not kept: row j reads its expert's row of the bias as its y.
        grad_expert, grad_weights = weighted_unpermute_grads(
            grad_out,
            down_bias if from_input_grad else expert_out,
            weights,
            sorted_token_idx,
            ctx.weight_grad,
            expert_ids if from_input_grad else None,
        )
        gated = ctx.combine.forward_rows(gate, up)
        if from_input_grad:
            _, grad_down_w = grouped_mm_grads(gated, down_w, grad_expert, offs, False, needs[2])
            grad_gated, dots = grouped_rows_mm(grad_expert, down_w.transpose(-2, -1), offs, row_dot=gated)
            # A weight of zero zeroed its row of grad_expert: its gradient is then the bias term alone, which a
            # softmax's backward multiplies by that zero.
            grad_weights = grad_weights + torch.where(weights != 0, dots / weights.float(), 0.0)
        else:
            grad_gated, grad_down_w = grouped_mm_grads(
                gated, down_w, grad_expert, offs, needs[0] or needs[1], needs[2]
            )
        del gated
        grad_bias = grouped_bias_grad(grad_expert, offs, down_bias.dtype) if needs[3] else None
        grad_gate, grad_up = (None, None) if grad_gated is None else ctx.combine.backward_rows(gate, up, grad_gated)
        grad_weights = grad_weights.to(weights.dtype) if ctx.weight_grad else None
        return grad_gate, grad_up, grad_down_w, grad_bias, grad_weights, None, None, None, None, None, None


def lean_expert_ffn(
    tokens: torch.Tensor,
    banks: tuple[torch.Tensor, ...],
    combine: GluCombine,
    sorted_weights: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    sorted_expert_ids: torch.Tensor,
    inv_map: torch.Tensor,
    offs: torch.Tensor,
    *,
    keep_expert_out: bool = True,
    output_unread: bool = False,
) -> torch.Tensor:
    """The routed output ``[T, H]`` of bf16 ``tokens`` through ``banks``, the gate, up and down weights then their
    biases, bit for bit ``MoEGatherPermute``, three ``grouped_mm_with_bias``, ``combine`` and
    ``MoEWeightedUnpermute``, gradients included; call only where :func:`runs_sm120_kernel` holds. Without
    ``keep_expert_out`` the gradient of ``sorted_weights`` moves within bf16 rounding, and ``output_unread`` (never
    with ``keep_expert_out``) returns zeros in place of an output only the graph of which is used."""
    gate_w, up_w, down_w, gate_bias, up_bias, down_bias = banks
    gate, up = _GatherGateUp.apply(tokens, gate_w, up_w, gate_bias, up_bias, sorted_token_idx, inv_map, offs)
    return _CombineDownUnpermute.apply(
        gate,
        up,
        down_w,
        down_bias,
        sorted_weights,
        sorted_token_idx,
        sorted_expert_ids,
        inv_map,
        offs,
        combine,
        (keep_expert_out, output_unread),
    )
