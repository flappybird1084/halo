"""AdamW moments in one byte each (``HALO_ADAMW_MOMENT_BITS=8``), a lower-precision optimizer state. Each is a
minifloat rounded stochastically, unbiased in the stored quantity: the first moment itself, and the fourth root of the
second. Rounding ``v`` unbiased leaves ``E[v ** -0.5]``, which the step multiplies by, high by 3/8 of ``v``'s relative
variance, and rounding ``v ** -0.5`` unbiased leaves it as low; the fourth root cancels the two once the moment has
settled. Each coder has a Triton form for the fused step and a torch form for the eager one."""

import torch
import triton
import triton.language as tl
from torch import Tensor

# A code's low MANTISSA bits k and the exponent field e above them hold (k + 2^MANTISSA * (e > 0)) *
# 2^(max(e, 1) + MIN_EXPONENT - 1 - MANTISSA): from 0 in equal steps up to 2^MIN_EXPONENT, then 2^MANTISSA values per
# octave. A magnitude past the largest code saturates.
# First moment, under a sign bit: steps of 2^-32 up to 2^-30, then four values per octave up to 1.75.
_M_MANTISSA = tl.constexpr(2)
_M_MIN_EXPONENT = tl.constexpr(-30)
_M_MAX = tl.constexpr(1.75)
# Fourth root of the second moment: steps of 2^-18 up to 2^-14 (v = 3.6e-17, whose square root is under AdamW's
# default eps), then sixteen values per octave, 1/8 to 1/4 apart in v, up to 1.9375 (v = 14).
_Q_MANTISSA = tl.constexpr(4)
_Q_MIN_EXPONENT = tl.constexpr(-14)
_Q_MAX = tl.constexpr(1.9375)
_NOISE_STEP = tl.constexpr(2.0**-16)


@triton.jit
def _pow2(exponent):
    return ((exponent + 127) << 23).to(tl.float32, bitcast=True)


@triton.jit
def _value(code, MANTISSA: tl.constexpr, MIN_EXPONENT: tl.constexpr):
    exponent = code >> MANTISSA
    mantissa = (code & ((1 << MANTISSA) - 1)) + tl.where(exponent > 0, 1 << MANTISSA, 0)
    return mantissa.to(tl.float32) * _pow2(tl.maximum(exponent, 1) + (MIN_EXPONENT - 1 - MANTISSA))


@triton.jit
def _code(magnitude, noise_int32, MANTISSA: tl.constexpr, MIN_EXPONENT: tl.constexpr):
    """``noise_int32`` holds 16 random bits: up with the probability of the fraction, to half a noise step either
    way."""
    exponent = tl.maximum(((magnitude.to(tl.int32, bitcast=True) >> 23) & 0xFF) - 127, MIN_EXPONENT)
    scaled = magnitude * _pow2(MANTISSA - exponent)
    mantissa = scaled.to(tl.int32)
    mantissa += ((noise_int32.to(tl.float32) + 0.5) * _NOISE_STEP < scaled - mantissa.to(tl.float32)).to(tl.int32)
    return ((exponent - MIN_EXPONENT + 1) << MANTISSA) + mantissa - (1 << MANTISSA)


@triton.jit
def load_first_moment(code_uint8):
    code = code_uint8.to(tl.int32)
    value = _value(code & 127, _M_MANTISSA, _M_MIN_EXPONENT)
    return tl.where(code >= 128, -value, value)


@triton.jit
def first_moment_code(x_fp32, noise_int32):
    code = _code(tl.minimum(tl.abs(x_fp32), _M_MAX), noise_int32, _M_MANTISSA, _M_MIN_EXPONENT)
    return (code | tl.where((x_fp32 < 0.0) & (code > 0), 128, 0)).to(tl.uint8)


@triton.jit
def load_second_moment(code_uint8):
    root = _value(code_uint8.to(tl.int32), _Q_MANTISSA, _Q_MIN_EXPONENT)
    square = root * root
    return square * square


@triton.jit
def second_moment_code(v_fp32, noise_int32):
    root = tl.minimum(tl.sqrt(tl.sqrt(v_fp32)), _Q_MAX)
    return _code(root, noise_int32, _Q_MANTISSA, _Q_MIN_EXPONENT).to(tl.uint8)


def _torch_value(code: Tensor, mantissa_bits: int, min_exponent: int) -> Tensor:
    exponent = code >> mantissa_bits
    mantissa = (code & ((1 << mantissa_bits) - 1)) + (exponent > 0) * (1 << mantissa_bits)
    return torch.ldexp(mantissa.to(torch.float32), exponent.clamp_min(1) + (min_exponent - 1 - mantissa_bits))


def _torch_code(magnitude: Tensor, noise: Tensor, mantissa_bits: int, min_exponent: int) -> Tensor:
    exponent = (((magnitude.view(torch.int32) >> 23) & 0xFF) - 127).clamp_min(min_exponent)
    scaled = torch.ldexp(magnitude, mantissa_bits - exponent)
    mantissa = scaled.to(torch.int32)
    mantissa = mantissa + ((noise.to(torch.float32) + 0.5) * _NOISE_STEP.value < scaled - mantissa)
    return ((exponent - min_exponent + 1) << mantissa_bits) + mantissa - (1 << mantissa_bits)


def decode_first_moment(code: Tensor) -> Tensor:
    code = code.to(torch.int32)
    value = _torch_value(code & 127, _M_MANTISSA.value, _M_MIN_EXPONENT.value)
    return torch.where(code >= 128, -value, value)


def encode_first_moment(x_fp32: Tensor, noise: Tensor) -> Tensor:
    """``noise`` holds 16 random bits per element, as int32."""
    magnitude = torch.fmin(x_fp32.abs(), x_fp32.new_tensor(_M_MAX.value))
    code = _torch_code(magnitude, noise, _M_MANTISSA.value, _M_MIN_EXPONENT.value)
    return (code | 128 * ((x_fp32 < 0) & (code > 0))).to(torch.uint8)


def decode_second_moment(code: Tensor) -> Tensor:
    square = _torch_value(code.to(torch.int32), _Q_MANTISSA.value, _Q_MIN_EXPONENT.value).square()
    return square.square()


def encode_second_moment(v_fp32: Tensor, noise: Tensor) -> Tensor:
    root = torch.fmin(v_fp32.sqrt().sqrt(), v_fp32.new_tensor(_Q_MAX.value))
    return _torch_code(root, noise, _Q_MANTISSA.value, _Q_MIN_EXPONENT.value).to(torch.uint8)
