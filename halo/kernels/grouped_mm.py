"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``) and offsets cast to the int32 the kernel requires."""

import functools

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.kernels.fused_glu import GluCombine, glu_kernel_args
from halo.kernels.grouped_mm_sm120 import (
    grouped_bias_grad,
    grouped_gate_up_glu,
    grouped_rows_mm,
    grouped_rows_mm_pair,
    grouped_weight_grad,
)

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128


@functools.cache
def _device_is_sm120(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index)[0] == 12


def supports_sm120_kernel(device: torch.device, dtype: torch.dtype) -> bool:
    """Whether the Triton kernels serve ``dtype`` operands on ``device``: bf16 on an SM120 GPU."""
    return device.type == "cuda" and dtype == torch.bfloat16 and _device_is_sm120(device.index)


def runs_sm120_kernel(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None) -> bool:
    """SM120 has no grouped kernel in torch's bf16 ``grouped_mm``: it reads ``offs`` back to the host and loops a
    cuBLAS GEMM per group. The Triton kernels serve bf16 calls with group ends there instead."""
    return (
        offs is not None
        and mat_a.dtype == mat_b.dtype
        and mat_a.dim() == 2
        and supports_sm120_kernel(mat_a.device, mat_a.dtype)
    )


def _grouped_mm(
    mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None, weight: torch.Tensor | None = None
) -> torch.Tensor:
    """``F.grouped_mm`` for the two layouts the expert compute runs: ``[R, K] @ [G, K, N]`` and, for the gradient of
    ``weight``, ``[K, R] @ [R, N] -> [G, K, N]``."""
    if runs_sm120_kernel(mat_a, mat_b, offs):
        if mat_b.dim() == 3:
            return grouped_rows_mm(mat_a, mat_b, offs)
        if mat_b.dim() == 2:
            return grouped_weight_grad(mat_a.transpose(0, 1), mat_b, offs, weight=weight)
    return F.grouped_mm(mat_a, mat_b, offs=offs)


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()
    grad_a = _grouped_mm(grad_output, mat_b.transpose(-2, -1), offs) if needs_a else None
    grad_b = _grouped_mm(mat_a.transpose(-2, -1), grad_output, offs, weight=mat_b) if needs_b else None
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(mat_a, mat_b, offs)
        return _grouped_mm(mat_a, mat_b, offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None


def grouped_mm(mat_a, mat_b, *, offs=None):
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)


class _SM120GroupedMMBiasFunction(Function):
    """``mat_a @ mat_b[g] + bias[g]`` per group in one SM120 kernel, the bias added to the fp32 accumulator; its
    gradient is each group's row sum. A ``sink`` that routes takes the weight gradient's operands instead."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, bias, offs, sink):
        offs = offs.to(torch.int32)
        ctx.save_for_backward(mat_a, mat_b, offs)
        ctx.bias_dtype, ctx.sink = bias.dtype, sink
        return grouped_rows_mm(mat_a, mat_b, offs, bias=bias)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_output = grad_output.contiguous()
        needs_b = ctx.needs_input_grad[1]
        routed = needs_b and ctx.sink is not None and ctx.sink.routes()
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], needs_b and not routed
        )
        if routed:
            ctx.sink.take_down(mat_a, grad_output, offs)
        grad_bias = grouped_bias_grad(grad_output, offs, ctx.bias_dtype) if ctx.needs_input_grad[2] else None
        return grad_mat_a, grad_mat_b, grad_bias, None, None


def grouped_mm_with_bias(mat_a, mat_b, bias, *, offs, sink=None):
    """``grouped_mm`` plus the per-group ``bias`` ``[G, N]``; call only where :func:`runs_sm120_kernel` holds."""
    return _SM120GroupedMMBiasFunction.apply(mat_a, mat_b, bias, offs, sink)


class _SM120GateUpGLUFunction(Function):
    """``combine(x @ gate_w[g] + gate_bias[g], x @ up_w[g] + up_bias[g])`` in one SM120 kernel, saving what the two
    bias GEMMs and the GLU would save; the backward is theirs bit for bit, the two input gradients summed in one launch."""

    @staticmethod
    def forward(ctx, x, gate_w, up_w, gate_bias, up_bias, offs, combine, sink):
        offs = offs.to(torch.int32)
        ctx.sink = sink
        gate, up, out = grouped_gate_up_glu(x, gate_w, up_w, gate_bias, up_bias, offs, glu_kernel_args(combine))
        ctx.save_for_backward(x, gate_w, up_w, offs)
        # Held outside the saved tensors so the backward frees them once the GLU's gradient is taken, as the three-launch
        # path frees the GLU's inputs before its GEMMs' backward; nothing outside this Function sees them.
        ctx.gate_up = (gate, up)
        ctx.combine, ctx.bias_dtype = combine, gate_bias.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, gate_w, up_w, offs = ctx.saved_tensors
        needs_x, needs_gate_w, needs_up_w, needs_gate_bias, needs_up_bias = ctx.needs_input_grad[:5]
        gate, up = ctx.gate_up
        ctx.gate_up = None
        grad_gate, grad_up = ctx.combine.backward_rows(gate, up, grad_out)
        del gate, up
        grad_gate_bias = grouped_bias_grad(grad_gate, offs, ctx.bias_dtype) if needs_gate_bias else None
        grad_up_bias = grouped_bias_grad(grad_up, offs, ctx.bias_dtype) if needs_up_bias else None
        # The two input gradients' sum, rounded as autograd's add of the two 16-bit products rounds it.
        grad_x = (
            grouped_rows_mm_pair(grad_gate, grad_up, gate_w.transpose(-2, -1), up_w.transpose(-2, -1), offs)
            if needs_x
            else None
        )
        if (needs_gate_w or needs_up_w) and ctx.sink is not None and ctx.sink.routes():
            ctx.sink.take_gate_up(x, grad_gate, grad_up, offs)
            return grad_x, None, None, grad_gate_bias, grad_up_bias, None, None, None
        _, grad_gate_w = grouped_mm_grads(x, gate_w, grad_gate, offs, False, needs_gate_w)
        del grad_gate
        _, grad_up_w = grouped_mm_grads(x, up_w, grad_up, offs, False, needs_up_w)
        return grad_x, grad_gate_w, grad_up_w, grad_gate_bias, grad_up_bias, None, None, None


def grouped_gate_up_glu_with_bias(x, gate_w, up_w, gate_bias, up_bias, combine: GluCombine, *, offs, sink=None):
    """The GLU of the gate and up projections with their biases; call only where :func:`runs_sm120_kernel` holds for
    both banks and the fused GLU is enabled. A ``sink`` that routes takes both weight gradients' operands."""
    return _SM120GateUpGLUFunction.apply(x, gate_w, up_w, gate_bias, up_bias, offs, combine, sink)
