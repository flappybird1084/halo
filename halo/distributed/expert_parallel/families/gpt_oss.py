"""EP layer for GptOss MoE (interleaved fused experts with bias)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_grad_all_to_all import ExpertGradOwners, ExpertGradSink
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.kernels import expert_ffn_sm120
from halo.kernels.fused_glu import GluCombine, fused_glu_enabled
from halo.kernels.grouped_mm import (
    grouped_gate_up_glu_with_bias,
    grouped_mm_with_bias,
    runs_sm120_kernel,
    supports_sm120_kernel,
)
from halo.kernels.grouped_mm_sm120 import warm_grouped_bias_grad
from halo.kernels.moe_permute import MoEExpertBiasGather
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.models.gradient_checkpointing import active_recompute_scope
from halo.models.moe.balancing import BALANCING_BIASES_ATTR
from halo.models.moe.expert_layout import split_interleaved_gate_up
from halo.models.moe.family_specs import GPT_OSS


class EPGptOssMoELayer(EPMoELayerBase):
    HF_MODULE_NAMES = ("GptOssMLP",)
    FAMILY = GPT_OSS

    SUPPORTS_BIAS_BALANCING = True
    # A GptOss decoder layer adds the MLP output to the residual, and only the final norm and the head follow.
    SCORED_ROWS_ONLY_AS_LAST_LAYER = True

    _ROUTER_ATTR = "router"
    # Set by install_expert_grad_all_to_all once FSDP2 shards whole experts of each bank per rank.
    expert_grad_owners: ExpertGradOwners | None = None
    _warming_expert_gemm = False

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """GptOss latches its own interleaved clamped-SwiGLU combine instead of an activation. ``alpha`` and ``limit``
        are attributes, since a substituted default corrupts every expert's clamp."""
        self._gptoss_glu = GluCombine.gptoss(experts.alpha, experts.limit)

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False):
        """``gate_up_proj`` is interleaved ``[g0,u0,g1,u1,...]``. Grouped GEMM and ETP store it de-interleaved, because
        stride-2 slicing on grouped_mm outputs gives NaN backward gradients. Expert biases are optional."""
        self._require_fused_experts(experts)
        start, end = self._local_expert_range(weights_already_sharded)

        if self.expert_tp_size > 1:
            self._adopt_expert_params_tp(experts, start, end)
            return

        local_gate_up = experts.gate_up_proj.data[start:end]
        if self._use_grouped_mm:
            gate, up = split_interleaved_gate_up(local_gate_up)
            self.gate_proj_gmm = nn.Parameter(gate.contiguous())
            self.up_proj_gmm = nn.Parameter(up.contiguous())
            if getattr(experts, "gate_up_proj_bias", None) is not None:
                gate_bias, up_bias = split_interleaved_gate_up(experts.gate_up_proj_bias.data[start:end])
                self.gate_proj_gmm_bias = nn.Parameter(gate_bias.contiguous())
                self.up_proj_gmm_bias = nn.Parameter(up_bias.contiguous())
        else:
            self.gate_up_proj = nn.Parameter(local_gate_up.clone())
            if getattr(experts, "gate_up_proj_bias", None) is not None:
                self.gate_up_proj_bias = nn.Parameter(experts.gate_up_proj_bias.data[start:end].clone())

        self.down_proj = nn.Parameter(experts.down_proj.data[start:end].clone())
        if getattr(experts, "down_proj_bias", None) is not None:
            self.down_proj_bias = nn.Parameter(experts.down_proj_bias.data[start:end].clone())

    def _adopt_expert_params_tp(self, experts: nn.Module, start: int, end: int):
        """ETP-sharded params: de-interleave gate_up, shard the intermediate dim; ``down_proj`` shards on dim 1."""
        tp_rank = self.expert_tp_rank

        # [E, H, 2M] → two [E, H, M]; the biases likewise [E, 2M] → two [E, M].
        gate, up = split_interleaved_gate_up(experts.gate_up_proj.data[start:end])
        self.gate_proj = nn.Parameter(self._etp_narrow(gate.contiguous(), 2).clone())
        self.up_proj = nn.Parameter(self._etp_narrow(up.contiguous(), 2).clone())

        if getattr(experts, "gate_up_proj_bias", None) is not None:
            gate_bias, up_bias = split_interleaved_gate_up(experts.gate_up_proj_bias.data[start:end])
            self.gate_proj_bias = nn.Parameter(self._etp_narrow(gate_bias.contiguous(), 1).clone())
            self.up_proj_bias = nn.Parameter(self._etp_narrow(up_bias.contiguous(), 1).clone())

        full_down = experts.down_proj.data[start:end]
        self.down_proj = nn.Parameter(self._etp_narrow(full_down, 1).clone())

        if getattr(experts, "down_proj_bias", None) is not None and tp_rank == 0:
            self.down_proj_bias = nn.Parameter(experts.down_proj_bias.data[start:end].clone())

    def _glu_combine_name(self) -> str:
        """Never reaches the base GLU seam; every path calls its latched combine, eager under ``HALO_FUSED_GLU=0``."""
        return self._gptoss_glu.name if fused_glu_enabled() else "eager"

    def _gate_weights_at(self, router_logits: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
        """``GptOssTopKRouter`` weights at ``indices``: the softmax over the selected logits."""
        return F.softmax(router_logits.float().gather(-1, indices), dim=-1)

    def _route_with_bias(self, router_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Balanced routing through the adopted native ``router.bias``, entering via ``F.linear`` as at serving, so
        selection is the native top-k over bias-inclusive logits."""
        # The adopted bias integrates sign-steps in fp32 but F.linear rejects a mixed-dtype bias, and under
        # ep1+fsdp_shard_ep1_experts the router computes in bf16, so cast at the read. ``None``-safe for a
        # transient-fallback route on a bias-less router.
        bias = self.router.bias
        logits = F.linear(router_input, self.router.weight, bias if bias is None else bias.to(router_input.dtype))
        experts, weights = self._biased_route(logits)
        return logits, weights, experts.long()

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        B, S, H = hidden_states.shape
        input_dtype = hidden_states.dtype
        flat = hidden_states.view(-1, H)

        bias = getattr(self, BALANCING_BIASES_ATTR, None)
        with torch.amp.autocast("cuda", enabled=False):
            router_input = self._router_input(flat)
            if bias is not None:
                logits, weights, experts = self._route_with_bias(router_input)
            else:
                router_out = self.router(router_input)
                if not (isinstance(router_out, tuple) and len(router_out) == 3):
                    raise RuntimeError(
                        f"GptOss router returned {type(router_out)} (expected a 3-tuple of "
                        f"logits/scores/indices) — transformers changed the router contract; "
                        f"update EPGptOssMoELayer."
                    )
                logits, weights, experts = router_out
                experts, weights = self._replay_router_choice(logits, experts.long(), weights.float())

        result = self._dispatch_compute_combine(flat, experts, weights, input_dtype)
        return result.view(B, S, H), logits.to(input_dtype)

    def _expert_forward(self, idx: int, x: torch.Tensor) -> torch.Tensor:
        """One local expert from this rank's layout: ETP keeps gate/up de-interleaved, every other mode interleaved."""
        if self.expert_tp_size > 1:
            gated = self._gptoss_glu(
                self._proj_with_bias(idx, x, "gate_proj"), self._proj_with_bias(idx, x, "up_proj")
            )
        else:
            gated = self._gptoss_glu(*split_interleaved_gate_up(self._proj_with_bias(idx, x, "gate_up_proj")))
        return self._proj_with_bias(idx, gated, "down_proj")

    def _proj_with_bias(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
        out = self._expert_proj_single(idx, x, weight_attr)
        bias = getattr(self, f"{weight_attr}_bias", None)
        return out if bias is None else out + bias[idx]

    def _deinterleaved_gate_up_attrs(self) -> tuple[str, str]:
        return ("gate_proj_gmm", "up_proj_gmm") if hasattr(self, "gate_proj_gmm") else ("gate_proj", "up_proj")

    def _compute_experts_grouped(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """Through :func:`~halo.kernels.expert_ffn_sm120.lean_expert_ffn` where its kernels serve this layer and it is
        enabled, bit for bit the base path while the expert output is kept. At ``ep_size`` 1 only: no warm-up launches
        the kernel variant its backward takes without that output, and a compile inside a DeepEP span stalls every
        peer."""
        attrs = (*self._deinterleaved_gate_up_attrs(), "down_proj")
        banks = [getattr(self, attr).to(output_dtype) for attr in attrs]
        biases = [getattr(self, f"{attr}_bias", None) for attr in attrs]
        serves = (
            self.ep_size == 1
            and self.expert_tp_size == 1
            and fused_glu_enabled()
            and None not in biases
            and (self._lowp is None or not self._lowp.enabled)
            and not (self._expert_adapters_enabled and self._expert_lora_attrs)
            and runs_sm120_kernel(tokens, banks[0], experts)
            # The lean Functions compute every weight gradient locally, so a layer whose owners sum them takes the
            # path that hands them its sink.
            and self.expert_grad_owners is None
        )
        if serves and not expert_ffn_sm120.lean_backward_enabled():
            # The sorted tokens, the combine and a dropped expert output, less the tokens themselves where the
            # router does not hold them.
            saved_rows = (2 + expert_ffn_sm120.DROP_EXPERT_OUTPUT) * experts.numel()
            saved_rows -= tokens.shape[0] * self._fp32_router_input
            expert_ffn_sm120.offer_plain_layer_saving(saved_rows * tokens.shape[1] * tokens.element_size())
        if not serves or not expert_ffn_sm120.lean_backward_enabled():
            return super()._compute_experts_grouped(tokens, experts, weights, output_dtype, recv_counts=recv_counts)
        # As the base path sorts them: the last layer's unscored positions take no expert here either.
        experts, counts = self._scored_routing(experts, None)
        sorted_token_idx, sorted_weights, sorted_expert_ids, offs, inv_map = sort_routing_by_expert(
            experts, weights, self.experts_per_rank, counts
        )
        # A scope wraps one decoder layer, which only adds this output to its residual: the recompute reads no value.
        scope = active_recompute_scope()
        return expert_ffn_sm120.lean_expert_ffn(
            tokens,
            (*banks, *(bias.to(output_dtype) for bias in biases)),
            self._gptoss_glu,
            sorted_weights.to(output_dtype),
            sorted_token_idx,
            sorted_expert_ids,
            inv_map,
            offs,
            keep_expert_out=not expert_ffn_sm120.DROP_EXPERT_OUTPUT,
            output_unread=expert_ffn_sm120.DROP_EXPERT_OUTPUT and scope is not None and scope.is_recompute,
        )

    def _warm_expert_gemm(self, device: torch.device, dtype: torch.dtype, hidden: int) -> None:
        """Also the SM120 expert-bias gradient past its chunking threshold, which the warm-up's few rows per expert
        never reach and a long receive would otherwise compile inside the dispatch-to-combine span."""
        # The warm-up's autograd.grad must get its weight gradients back, never an owner's write into ``.grad``.
        self._warming_expert_gemm = True
        try:
            super()._warm_expert_gemm(device, dtype, hidden)
        finally:
            self._warming_expert_gemm = False
        attrs = (*self._deinterleaved_gate_up_attrs(), "down_proj")
        biases = [bias for bias in (getattr(self, f"{attr}_bias", None) for attr in attrs) if bias is not None]
        if biases and (self._lowp is None or not self._lowp.enabled) and supports_sm120_kernel(device, dtype):
            warm_grouped_bias_grad(self.experts_per_rank, {bias.shape[-1] for bias in biases}, device, dtype)

    def expert_grad_bank_attrs(self) -> tuple[str, ...] | None:
        """The gate, up and down banks whose weight gradients an owner can sum from routed rows, then the gate and up
        biases it rebuilds their outputs with: the plain bf16 grouped banks at ``ep_size`` 1 without expert TP,
        adapters or low-precision compute."""
        if not (self._use_grouped_mm and self.ep_size == 1 and self.expert_tp_size == 1):
            return None
        if (self._lowp is not None and self._lowp.enabled) or self._expert_lora_attrs:
            return None
        gate, up = self._deinterleaved_gate_up_attrs()
        if getattr(self, f"{gate}_bias", None) is None or getattr(self, f"{up}_bias", None) is None:
            return None
        return (gate, up, "down_proj", f"{gate}_bias", f"{up}_bias")

    def _expert_grad_sink(self, offs: torch.Tensor) -> ExpertGradSink | None:
        """COLLECTIVE where installed: the sink of this pass's expert weight gradients. The counts are gathered in the
        original pass and kept in the recompute scope, so the recompute and the backward read them without a sync."""
        owners = self.expert_grad_owners
        if owners is None or not self.training or self._warming_expert_gemm:
            return None
        scope = active_recompute_scope()
        if scope is None:
            return (
                ExpertGradSink(owners, owners.gather_counts(offs), self._gptoss_glu)
                if torch.is_grad_enabled()
                else None
            )
        if not scope.grad_enabled:
            return None
        slot = scope.slot(self, "expert_grad_counts")
        if not scope.is_recompute:
            slot["counts"] = owners.gather_counts(offs)
        return ExpertGradSink(owners, slot["counts"], self._gptoss_glu) if torch.is_grad_enabled() else None

    def _grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Three grouped GEMM calls (gate, up, down) with de-interleaved weights, each plus its expert bias."""
        gate_attr, up_attr = self._deinterleaved_gate_up_attrs()
        sink = self._expert_grad_sink(offs)
        if sink is not None:
            sink.tokens = sorted_tokens
        gated = self._fused_gate_up_glu(sorted_tokens, gate_attr, up_attr, offs, output_dtype, sink)
        if gated is None:
            sink = None
            gate = self._grouped_proj_with_bias(sorted_tokens, gate_attr, offs, output_dtype, sorted_expert_ids)
            up = self._grouped_proj_with_bias(sorted_tokens, up_attr, offs, output_dtype, sorted_expert_ids)
            gated = self._gptoss_glu(gate, up)
        return self._grouped_proj_with_bias(
            gated.to(output_dtype), "down_proj", offs, output_dtype, sorted_expert_ids, sink
        )

    def _fused_gate_up_glu(
        self,
        x: torch.Tensor,
        gate_attr: str,
        up_attr: str,
        offs: torch.Tensor,
        out_dtype: torch.dtype,
        sink: ExpertGradSink | None = None,
    ) -> torch.Tensor | None:
        """Both projections and the GLU in one SM120 kernel, bit for bit the three-launch path; ``None`` where that
        path's bias epilogue or fused GLU would not serve."""
        biases = [getattr(self, f"{attr}_bias", None) for attr in (gate_attr, up_attr)]
        if None in biases or not fused_glu_enabled() or (self._lowp is not None and self._lowp.enabled):
            return None
        if self._expert_adapters_enabled and {gate_attr, up_attr} & set(self._expert_lora_attrs):
            return None
        gate_w, up_w = (getattr(self, attr).to(out_dtype) for attr in (gate_attr, up_attr))
        if not runs_sm120_kernel(x, gate_w, offs):
            return None
        gate_bias, up_bias = (bias.to(out_dtype) for bias in biases)
        return grouped_gate_up_glu_with_bias(
            x, gate_w, up_w, gate_bias, up_bias, self._gptoss_glu, offs=offs, sink=sink
        )

    def _grouped_proj_with_bias(
        self,
        x: torch.Tensor,
        weight_attr: str,
        offs: torch.Tensor,
        out_dtype: torch.dtype,
        eids: torch.Tensor,
        sink: ExpertGradSink | None = None,
    ) -> torch.Tensor:
        bias = getattr(self, f"{weight_attr}_bias", None)
        weight = getattr(self, weight_attr).to(out_dtype)
        plain_bf16 = (self._lowp is None or not self._lowp.enabled) and not (
            self._expert_adapters_enabled and weight_attr in self._expert_lora_attrs
        )
        if bias is not None and plain_bf16 and runs_sm120_kernel(x, weight, offs):
            # One kernel adds the bias in its epilogue: no [T, N] bias gather and add per projection.
            return grouped_mm_with_bias(x, weight, bias.to(out_dtype), offs=offs, sink=sink)
        out = self._expert_proj(x, weight_attr, offs, out_dtype)
        # MoEExpertBiasGather's backward is an atomic-free GEMM: index_add's value, no bf16 atomic.
        return out if bias is None else out + MoEExpertBiasGather.apply(bias, eids)

    def _warm_expert_activation(self, gate_up: torch.Tensor) -> torch.Tensor:
        """Every path runs the same Triton kernel and differs only in how the halves reach it: grouped-GEMM and ETP
        store them contiguous, the per-expert loop splits one interleaved output."""
        if self._use_grouped_mm or self.expert_tp_size > 1:
            gate, up = (half.contiguous() for half in gate_up.chunk(2, dim=-1))
        else:
            gate, up = split_interleaved_gate_up(gate_up)
        return self._gptoss_glu(gate, up)
