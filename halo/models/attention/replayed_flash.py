"""Causal flash attention whose checkpoint recompute replays the first pass's output and log-sum-exp from the layer's
:class:`RecomputeScope` slot instead of running the forward kernel again (``HALO_ATTENTION_REPLAY``, default on). The
recompute rebuilds ``q``, ``k`` and ``v`` bit for bit and the backward is SDPA flash's own, so gradients are unchanged;
each layer holds its ``[B, S, H, D]`` output and fp32 ``[B, H, S]`` log-sum-exp from its forward to its backward."""

from __future__ import annotations

import torch

from halo.env import env_flag
from halo.models.gradient_checkpointing import active_recompute_scope

REPLAY_ENABLED = env_flag("HALO_ATTENTION_REPLAY", True)
_SLOT = "replayed_flash_attention"
# FlashAttention-2's head widths, as SDPA's flash backend checks them.
_MAX_HEAD_DIM = 256


def _flash_forward(query, key, value, scale):
    out, logsumexp, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
        query, key, value, 0.0, True, False, scale=scale
    )
    return out, logsumexp


class _ReplayedFlashAttention(torch.autograd.Function):
    """``out`` and ``logsumexp`` from the first pass; the backward is SDPA flash's own."""

    @staticmethod
    def forward(ctx, query, key, value, out, logsumexp, scale):
        ctx.save_for_backward(query, key, value, out, logsumexp)
        ctx.scale = scale
        return out.view_as(out)

    @staticmethod
    def backward(ctx, grad):
        query, key, value, out, logsumexp = ctx.saved_tensors
        seq_q, seq_k = query.shape[-2], key.shape[-2]
        empty = torch.empty(0, dtype=torch.int64, device=query.device)
        grad_q, grad_k, grad_v = torch.ops.aten._scaled_dot_product_flash_attention_backward(
            grad,
            query,
            key,
            value,
            out,
            logsumexp,
            empty,
            empty,
            seq_q,
            seq_k,
            0.0,
            True,
            empty,
            empty,
            scale=ctx.scale,
        )
        return grad_q, grad_k, grad_v, None, None, None


def replays(query, key, value, attention_mask, dropout, is_causal) -> bool:
    """A causal, unmasked, dropout-free 16-bit call inside a training checkpoint, with flash-sized heads."""
    if not REPLAY_ENABLED or attention_mask is not None or dropout or not is_causal or query.shape[-2] < 2:
        return False
    scope = active_recompute_scope()
    if scope is None or not scope.grad_enabled:
        return False
    head_dim = query.shape[-1]
    return (
        query.is_cuda
        and query.dtype in (torch.float16, torch.bfloat16)
        and key.dtype == value.dtype == query.dtype
        and value.shape[-1] == head_dim
        and head_dim % 8 == 0
        and head_dim <= _MAX_HEAD_DIM
        and query.shape[1] % key.shape[1] == 0
        and key.shape[-2] == query.shape[-2]
        and torch.backends.cuda.flash_sdp_enabled()
    )


def replayed_flash_attention(module, query, key, value, scale: float) -> torch.Tensor:
    """``[B, H, S, D]`` inputs (KV heads may divide the query heads) to a ``[B, S, H, D]`` output; call only where
    :func:`replays` holds."""
    scope = active_recompute_scope()
    slot = scope.slot(module, _SLOT)
    if not scope.is_recompute:
        with torch.no_grad():
            out, logsumexp = _flash_forward(query, key, value, scale)
        slot["out"], slot["logsumexp"] = out, logsumexp
        result = out
    else:
        out, logsumexp = slot.pop("out"), slot.pop("logsumexp")
        result = _ReplayedFlashAttention.apply(query, key, value, out, logsumexp, scale)
    return result.transpose(1, 2).contiguous()
