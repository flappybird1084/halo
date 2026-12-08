"""Grouped GEMM on SM120 (RTX PRO 6000 Blackwell), where torch's bf16 ``grouped_mm`` has no grouped kernel: it reads
the group ends back to the host and runs one cuBLAS GEMM per group. These Triton kernels read the group ends on the
device, so a call launches one kernel and never synchronizes."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.kernels import weight_grad_norms
from halo.kernels.fused_glu import glu_combine


@triton.jit
def _row_tile(offs_ptr, tile, GROUPS: tl.constexpr, BLOCK_M: tl.constexpr):
    """``(group, first row, group end)`` of row tile ``tile``, the groups' tiles of ``BLOCK_M`` rows numbered in group
    order; group -1 and no rows past the last group's tiles."""
    group = -1
    row_begin = 0
    row_end = 0
    tiles_before = 0
    group_start = 0
    for g in range(GROUPS):
        group_end = tl.load(offs_ptr + g)
        tiles = tl.cdiv(group_end - group_start, BLOCK_M)
        hit = (tile >= tiles_before) & (tile < tiles_before + tiles)
        group = tl.where(hit, g, group)
        row_begin = tl.where(hit, group_start + (tile - tiles_before) * BLOCK_M, row_begin)
        row_end = tl.where(hit, group_end, row_end)
        tiles_before += tiles
        group_start = group_end
    return group, row_begin, row_end


@triton.jit(do_not_specialize=["rows"])
def _grouped_rows_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    bias_ptr,
    offs_ptr,
    rows,
    N,
    K,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_bias,
    dot_ptr,
    row_dot_ptr,
    stride_dm,
    GROUPS: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    ROW_DOT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """``C[rows of g] = A[rows of g] @ B[g] (+ bias[g])``: one program per (row tile of one group, column tile).
    Programs past the last group's tiles exit. ``ROW_DOT`` also stores each row's dot of the fp32 accumulator with
    the same columns of ``D``, one partial per column tile."""
    pid_n = tl.program_id(0)
    group, row_begin, row_end = _row_tile(offs_ptr, tl.program_id(1), GROUPS, BLOCK_M)
    if group >= 0:
        offs_m = (row_begin + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < row_end
        mask_n = offs_n < N
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + group.to(tl.int64) * stride_be + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BLOCK_K)):
            k_left = K - k * BLOCK_K
            a = tl.load(a_ptrs, mask=mask_m[:, None] & (offs_k[None, :] < k_left), other=0.0)
            b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_left) & mask_n[None, :], other=0.0)
            acc = tl.dot(a, b, acc)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk
        if HAS_BIAS:
            bias = tl.load(bias_ptr + group.to(tl.int64) * stride_bias + offs_n, mask=mask_n, other=0.0)
            acc += bias.to(tl.float32)[None, :]
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])
        if ROW_DOT:
            d_ptrs = dot_ptr + offs_m[:, None] * stride_dm + offs_n[None, :]
            d = tl.load(d_ptrs, mask=mask_m[:, None] & mask_n[None, :], other=0.0).to(tl.float32)
            tl.store(row_dot_ptr + offs_m * tl.cdiv(N, BLOCK_N) + pid_n, tl.sum(acc * d, axis=1), mask=mask_m)


@triton.jit(do_not_specialize=["rows"])
def _grouped_gate_up_kernel(
    a_ptr,
    gate_w_ptr,
    up_w_ptr,
    gate_bias_ptr,
    up_bias_ptr,
    gate_ptr,
    up_ptr,
    out_ptr,
    offs_ptr,
    rows,
    N,
    K,
    stride_am,
    stride_ak,
    stride_we,
    stride_wk,
    stride_wn,
    stride_bias,
    stride_cm,
    alpha,
    limit,
    GROUPS: tl.constexpr,
    ACTIVATION: tl.constexpr,
    CLAMP_ACTIVATED: tl.constexpr,
    UP_PLUS_ONE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """:func:`_grouped_rows_kernel`'s gate and up projections of one row tile together, one accumulator each over the
    same ``A`` tiles, each plus its bias and rounded as that kernel stores it; the GLU of the rounded pair is stored
    too. The two weight banks share strides."""
    pid_n = tl.program_id(0)
    group, row_begin, row_end = _row_tile(offs_ptr, tl.program_id(1), GROUPS, BLOCK_M)
    if group >= 0:
        offs_m = (row_begin + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < row_end
        mask_n = offs_n < N
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        w_offs = group.to(tl.int64) * stride_we + offs_k[:, None] * stride_wk + offs_n[None, :] * stride_wn
        acc_gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BLOCK_K)):
            k_left = K - k * BLOCK_K
            a = tl.load(a_ptrs, mask=mask_m[:, None] & (offs_k[None, :] < k_left), other=0.0)
            w_mask = (offs_k[:, None] < k_left) & mask_n[None, :]
            acc_gate = tl.dot(a, tl.load(gate_w_ptr + w_offs, mask=w_mask, other=0.0), acc_gate)
            acc_up = tl.dot(a, tl.load(up_w_ptr + w_offs, mask=w_mask, other=0.0), acc_up)
            a_ptrs += BLOCK_K * stride_ak
            w_offs += BLOCK_K * stride_wk
        bias_offs = group.to(tl.int64) * stride_bias + offs_n
        acc_gate += tl.load(gate_bias_ptr + bias_offs, mask=mask_n, other=0.0).to(tl.float32)[None, :]
        acc_up += tl.load(up_bias_ptr + bias_offs, mask=mask_n, other=0.0).to(tl.float32)[None, :]
        gate = acc_gate.to(gate_ptr.dtype.element_ty)
        up = acc_up.to(up_ptr.dtype.element_ty)
        mask = mask_m[:, None] & mask_n[None, :]
        c_offs = offs_m[:, None] * stride_cm + offs_n[None, :]
        tl.store(gate_ptr + c_offs, gate, mask=mask)
        tl.store(up_ptr + c_offs, up, mask=mask)
        out = glu_combine(
            gate.to(tl.float32), up.to(tl.float32), alpha, limit, ACTIVATION, CLAMP_ACTIVATED, UP_PLUS_ONE
        )
        tl.store(out_ptr + c_offs, out.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _rows_product(
    a_ptrs,
    b_ptrs,
    mask_m,
    mask_n,
    K,
    stride_ak,
    stride_bk,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """The fp32 ``[BLOCK_M, BLOCK_N]`` product of a row tile, in :func:`_grouped_rows_kernel`'s K order."""
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_left = K - k * BLOCK_K
        a = tl.load(a_ptrs, mask=mask_m[:, None] & (offs_k[None, :] < k_left), other=0.0)
        b = tl.load(b_ptrs, mask=(offs_k[:, None] < k_left) & mask_n[None, :], other=0.0)
        acc = tl.dot(a, b, acc)
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    return acc


@triton.jit(do_not_specialize=["rows"])
def _grouped_rows_pair_kernel(
    a_ptr,
    a2_ptr,
    b_ptr,
    b2_ptr,
    c_ptr,
    offs_ptr,
    rows,
    N,
    K,
    stride_am,
    stride_ak,
    stride_be,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    GROUPS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """``C = A @ B[g] + A2 @ B2[g]`` as two :func:`_grouped_rows_kernel` launches and a 16-bit add compute it: each
    product rounded to ``C``'s dtype on its own, then the two summed in fp32 and rounded once more. The pairs share
    strides."""
    pid_n = tl.program_id(0)
    group, row_begin, row_end = _row_tile(offs_ptr, tl.program_id(1), GROUPS, BLOCK_M)
    if group >= 0:
        offs_m = (row_begin + tl.arange(0, BLOCK_M)).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        mask_m = offs_m < row_end
        mask_n = offs_n < N
        a_offs = offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_offs = group.to(tl.int64) * stride_be + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
        first = _rows_product(
            a_ptr + a_offs, b_ptr + b_offs, mask_m, mask_n, K, stride_ak, stride_bk, BLOCK_M, BLOCK_N, BLOCK_K
        )
        second = _rows_product(
            a2_ptr + a_offs, b2_ptr + b_offs, mask_m, mask_n, K, stride_ak, stride_bk, BLOCK_M, BLOCK_N, BLOCK_K
        )
        total = first.to(c_ptr.dtype.element_ty).to(tl.float32) + second.to(c_ptr.dtype.element_ty).to(tl.float32)
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
        tl.store(c_ptrs, total.to(c_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _grouped_weight_grad_kernel(
    a_ptr,
    g_ptr,
    c_ptr,
    offs_ptr,
    K,
    N,
    stride_am,
    stride_ak,
    stride_gm,
    stride_gn,
    stride_ce,
    stride_ck,
    stride_cn,
    sq_ptr,
    stride_sqe,
    NORM_SQ: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """``C[g] = A[rows of g]^T @ G[rows of g]``, ``[K, N]`` per group, zero for an empty group: one program per
    (group, output tile), reducing over the group's rows. ``NORM_SQ`` also stores the tile's sum of squares, taken
    of the values as stored."""
    pid = tl.program_id(0)
    group = tl.program_id(1)
    tiles_n = tl.cdiv(N, BLOCK_N)
    pid_k = pid // tiles_n
    pid_n = pid % tiles_n
    start = tl.load(offs_ptr + group - 1, mask=group > 0, other=0)
    end = tl.load(offs_ptr + group)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_k = offs_k < K
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
    for m in range(start, end, BLOCK_M):
        offs_m = (m + tl.arange(0, BLOCK_M)).to(tl.int64)
        mask_m = offs_m < end
        a = tl.load(
            a_ptr + offs_m[None, :] * stride_am + offs_k[:, None] * stride_ak,
            mask=mask_k[:, None] & mask_m[None, :],
            other=0.0,
        )
        g = tl.load(
            g_ptr + offs_m[:, None] * stride_gm + offs_n[None, :] * stride_gn,
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        )
        acc = tl.dot(a, g, acc)
    c_ptrs = c_ptr + group.to(tl.int64) * stride_ce + offs_k[:, None] * stride_ck + offs_n[None, :] * stride_cn
    out = acc.to(c_ptr.dtype.element_ty)
    tl.store(c_ptrs, out, mask=mask_k[:, None] & mask_n[None, :])
    if NORM_SQ:
        # Masked elements accumulated zeros.
        stored = out.to(tl.float32)
        tl.store(sq_ptr + group * stride_sqe + pid, tl.sum(tl.sum(stored * stored, axis=1), axis=0))


@triton.jit
def _grouped_bias_grad_kernel(
    g_ptr,
    c_ptr,
    offs_ptr,
    N,
    stride_gm,
    stride_gn,
    stride_ce,
    GROUPS: tl.constexpr,
    CHUNK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """``C[g] = sum of G[rows of g]``, ``[N]`` per group in fp32: one program per (group, column tile). Under ``CHUNK``
    a program instead sums one tile of ``CHUNK`` rows of one group, ``C`` holding a row per :func:`_row_tile` tile."""
    group = tl.program_id(0)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    if CHUNK:
        _, start, end = _row_tile(offs_ptr, group, GROUPS, CHUNK)
        end = tl.minimum(start + CHUNK, end)
    else:
        start = tl.load(offs_ptr + group - 1, mask=group > 0, other=0)
        end = tl.load(offs_ptr + group)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for m in range(start, end, BLOCK_M):
        offs_m = (m + tl.arange(0, BLOCK_M)).to(tl.int64)
        g = tl.load(
            g_ptr + offs_m[:, None] * stride_gm + offs_n[None, :] * stride_gn,
            mask=(offs_m < end)[:, None] & mask_n[None, :],
            other=0.0,
        )
        acc += tl.sum(g.to(tl.float32), axis=0)
    tl.store(c_ptr + group.to(tl.int64) * stride_ce + offs_n, acc.to(c_ptr.dtype.element_ty), mask=mask_n)


# (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages), swept on an RTX PRO 6000 at the gpt-oss-20b expert shapes.
ROWS_CONFIG = (128, 128, 32, 4, 3)
# For a K-contiguous B (the transposed weight of the input gradient), a deeper K tile: 1.5x at 1k tokens, even past 4k.
ROWS_K_CONTIGUOUS_CONFIG = (128, 128, 64, 4, 2)
WEIGHT_GRAD_CONFIG = (32, 128, 128, 4, 3)
# Two accumulators: a narrower column tile than the single projection's.
GATE_UP_CONFIG = (128, 64, 32, 4, 4)
# Rows up to which the weight-gradient launch also sums its norm. On an RTX PRO 6000 the sum still won 0.9% of a
# 16k-token step (65,536 rows); its reduce slows a compute-bound launch by 3-7% on an RTX 4070 SUPER from 32k rows,
# which past some row count outweighs the clip's read of the bank. Unmeasured past this many.
NORM_SQ_MAX_ROWS = 65536
# Rows one bias-gradient program sums. Past BIAS_GRAD_CHUNKED_ROWS rows in all, each group's rows are summed in tiles
# of this many and the tiles then reduced, so a group holding most of the rows is not one program's serial loop.
BIAS_GRAD_CHUNK = 1024
BIAS_GRAD_CHUNKED_ROWS = 8192


def grouped_rows_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    offs: torch.Tensor,
    bias: torch.Tensor | None = None,
    config=None,
    row_dot: torch.Tensor | None = None,
):
    """``[R, K] @ [G, K, N] (+ bias [G, N]) -> [R, N]``, rows grouped by the int32 group ends ``offs``; the bias is
    added to the fp32 accumulator. With a contiguous ``row_dot`` ``[R, N]``, a pair with the fp32 ``[R]`` dots of each
    output row, before its rounding to ``a``'s dtype, with that row of ``row_dot``."""
    k_contiguous = b.stride(1) == 1 and b.stride(2) != 1
    block_m, block_n, block_k, warps, stages = config or (ROWS_K_CONTIGUOUS_CONFIG if k_contiguous else ROWS_CONFIG)
    rows, k = a.shape
    groups, _, n = b.shape
    out = torch.empty((rows, n), device=a.device, dtype=a.dtype)
    grid = (triton.cdiv(n, block_n), triton.cdiv(rows, block_m) + groups)
    dots = out if row_dot is None else torch.empty((rows, grid[0]), device=a.device, dtype=torch.float32)
    _grouped_rows_kernel[grid](
        a,
        b,
        out,
        a if bias is None else bias,
        offs,
        rows,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        out.stride(0),
        out.stride(1),
        0 if bias is None else bias.stride(0),
        out if row_dot is None else row_dot,
        dots,
        0 if row_dot is None else row_dot.stride(0),
        GROUPS=groups,
        HAS_BIAS=bias is not None,
        ROW_DOT=row_dot is not None,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=warps,
        num_stages=stages,
    )
    return out if row_dot is None else (out, dots.sum(dim=1))


def grouped_rows_mm_pair(a, a2, b, b2, offs, config=None):
    """``grouped_rows_mm(a, b, offs) + grouped_rows_mm(a2, b2, offs)`` bit for bit in one launch, with no second
    ``[R, N]`` product written and read back; the pairs share strides."""
    if a.stride() != a2.stride() or b.stride() != b2.stride():
        raise ValueError(f"a pair shares strides, got {a.stride()}/{a2.stride()} and {b.stride()}/{b2.stride()}")
    k_contiguous = b.stride(1) == 1 and b.stride(2) != 1
    block_m, block_n, block_k, warps, stages = config or (ROWS_K_CONTIGUOUS_CONFIG if k_contiguous else ROWS_CONFIG)
    rows, k = a.shape
    groups, _, n = b.shape
    out = torch.empty((rows, n), device=a.device, dtype=a.dtype)
    grid = (triton.cdiv(n, block_n), triton.cdiv(rows, block_m) + groups)
    _grouped_rows_pair_kernel[grid](
        a,
        a2,
        b,
        b2,
        out,
        offs,
        rows,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        b.stride(2),
        out.stride(0),
        out.stride(1),
        GROUPS=groups,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=warps,
        num_stages=stages,
    )
    return out


def grouped_gate_up_glu(
    a: torch.Tensor,
    gate_w: torch.Tensor,
    up_w: torch.Tensor,
    gate_bias: torch.Tensor,
    up_bias: torch.Tensor,
    offs: torch.Tensor,
    glu_args: dict,
    config=None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(gate, up, glu(gate, up))``, each ``[R, N]``: bit for bit two :func:`grouped_rows_mm` calls with their biases
    and the fused GLU kernel over their outputs. ``glu_args`` are :func:`~halo.kernels.fused_glu.glu_kernel_args`."""
    if gate_w.stride() != up_w.stride() or gate_bias.stride() != up_bias.stride():
        raise ValueError(
            f"gate and up banks and biases must share strides, got {gate_w.stride()}/{up_w.stride()} and "
            f"{gate_bias.stride()}/{up_bias.stride()}"
        )
    block_m, block_n, block_k, warps, stages = config or GATE_UP_CONFIG
    rows, k = a.shape
    groups, _, n = gate_w.shape
    gate = torch.empty((rows, n), device=a.device, dtype=a.dtype)
    up, out = torch.empty_like(gate), torch.empty_like(gate)
    grid = (triton.cdiv(n, block_n), triton.cdiv(rows, block_m) + groups)
    _grouped_gate_up_kernel[grid](
        a,
        gate_w,
        up_w,
        gate_bias,
        up_bias,
        gate,
        up,
        out,
        offs,
        rows,
        n,
        k,
        a.stride(0),
        a.stride(1),
        gate_w.stride(0),
        gate_w.stride(1),
        gate_w.stride(2),
        gate_bias.stride(0),
        gate.stride(0),
        **glu_args,
        GROUPS=groups,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=warps,
        num_stages=stages,
    )
    return gate, up, out


def grouped_weight_grad(
    a: torch.Tensor, grad: torch.Tensor, offs: torch.Tensor, config=None, weight: torch.Tensor | None = None
) -> torch.Tensor:
    """``[R, K]^T @ [R, N]`` per group -> ``[G, K, N]``, the gradient of ``weight`` when one is named: its norm is then
    recorded for the clip while :mod:`~halo.kernels.weight_grad_norms` is armed."""
    block_m, block_n, block_k, warps, stages = config or WEIGHT_GRAD_CONFIG
    k, n, groups = a.shape[1], grad.shape[1], offs.shape[0]
    out = torch.empty((groups, k, n), device=a.device, dtype=a.dtype)
    grid = (triton.cdiv(k, block_k) * triton.cdiv(n, block_n), groups)
    record = weight is not None and a.shape[0] <= NORM_SQ_MAX_ROWS and weight_grad_norms.armed()
    tile_norm_sq = torch.empty(grid[::-1], device=a.device, dtype=torch.float32) if record else out
    _grouped_weight_grad_kernel[grid](
        a,
        grad,
        out,
        offs,
        k,
        n,
        a.stride(0),
        a.stride(1),
        grad.stride(0),
        grad.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        tile_norm_sq,
        tile_norm_sq.stride(0),
        NORM_SQ=record,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=warps,
        num_stages=stages,
    )
    if record:
        weight_grad_norms.record(weight, out, tile_norm_sq)
    return out


def _group_row_sums(grad: torch.Tensor, offs: torch.Tensor, dtype: torch.dtype, chunk: int = 0) -> torch.Tensor:
    n, groups = grad.shape[1], offs.shape[0]
    out_rows = triton.cdiv(grad.shape[0], chunk) + groups if chunk else groups
    out = torch.empty((out_rows, n), device=grad.device, dtype=dtype)
    _grouped_bias_grad_kernel[(out_rows, triton.cdiv(n, 256))](
        grad,
        out,
        offs,
        n,
        grad.stride(0),
        grad.stride(1),
        out.stride(0),
        GROUPS=groups,
        CHUNK=chunk,
        BLOCK_M=32,
        BLOCK_N=256,
        num_warps=4,
    )
    return out


def grouped_bias_grad(grad: torch.Tensor, offs: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The gradient of a per-group bias: the sum of each group's rows of ``grad``, ``[G, N]``, accumulated in fp32."""
    if grad.shape[0] <= BIAS_GRAD_CHUNKED_ROWS:
        return _group_row_sums(grad, offs, dtype)
    tiles = (torch.diff(offs, prepend=offs.new_zeros(1)) + (BIAS_GRAD_CHUNK - 1)) // BIAS_GRAD_CHUNK
    tile_sums = _group_row_sums(grad, offs, torch.float32, BIAS_GRAD_CHUNK)
    return _group_row_sums(tile_sums, torch.cumsum(tiles, 0, dtype=torch.int32), dtype)


def warm_grouped_bias_grad(groups: int, widths: set[int], device: torch.device, dtype: torch.dtype) -> None:
    """Launch :func:`grouped_bias_grad` past :data:`BIAS_GRAD_CHUNKED_ROWS` rows at each bias width, so the chunked
    kernels a long receive takes never compile mid-run; the shorter receives' kernel is warmed by any call."""
    rows = BIAS_GRAD_CHUNKED_ROWS + 1
    offs = (torch.arange(1, groups + 1, device=device, dtype=torch.int64) * rows // groups).to(torch.int32)
    for width in sorted(widths):
        grouped_bias_grad(torch.zeros((rows, width), device=device, dtype=dtype), offs, dtype)
