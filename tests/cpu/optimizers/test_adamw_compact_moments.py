#!/usr/bin/env python
"""AdamWBF16's one-byte moments (``HALO_ADAMW_MOMENT_BITS=8``): the codes, their unbiased rounding, the eager step
that reads and writes them, and the refusal to step or load the other format. The fused kernel is compiled, not run."""

import copy

import pytest
import torch
import torch.nn as nn
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from halo import env
from halo.optimizers.adamw_bf16 import _ADAM_MAX_REGISTERS, _ADAM_NUM_WARPS, AdamWBF16, _adam_bf16_sr_kernel
from halo.optimizers.compact_moments import (
    decode_first_moment,
    decode_second_moment,
    encode_first_moment,
    encode_second_moment,
)
from halo.optimizers.stochastic_rounding import SR_BLOCK_SIZE


def _noise(shape, seed: int = 0) -> torch.Tensor:
    return torch.randint(0, 1 << 16, shape, dtype=torch.int32, generator=torch.Generator().manual_seed(seed))


def test_every_code_is_a_fixed_point_and_the_codes_are_ordered():
    codes = torch.arange(256, dtype=torch.uint8)
    for decode, encode in ((decode_first_moment, encode_first_moment), (decode_second_moment, encode_second_moment)):
        values = decode(codes)
        for seed in range(3):
            again = encode(values, _noise(values.shape, seed))
            # -0 has no code of its own.
            assert torch.equal(again[codes != 128], codes[codes != 128])
    first, second = decode_first_moment(codes), decode_second_moment(codes)
    assert first[0] == 0 and first[128] == 0 and second[0] == 0
    assert (first[1:128].diff() > 0).all() and torch.equal(first[129:], -first[1:128])
    assert (second.diff() > 0).all()
    assert first[127] == 1.75 and second[255] == 1.9375**4


def test_values_past_either_end_saturate_or_round_to_zero():
    noise = _noise((4,))
    big = torch.tensor([3.0, -1e30, float("inf"), float("nan")])
    assert decode_first_moment(encode_first_moment(big, noise)).abs().eq(1.75).all()
    assert encode_second_moment(big.abs() ** 4, noise).eq(255).all()
    tiny = torch.full((100_000,), 2.0**-34)
    decoded = decode_first_moment(encode_first_moment(tiny, _noise(tiny.shape)))
    assert set(decoded.unique().tolist()) == {0.0, 2.0**-32} and abs(decoded.mean().item() / 2.0**-34 - 1) < 0.02
    # Under the smallest code a second moment rounds to it or to 0, unbiased in its fourth root.
    step = decode_second_moment(torch.tensor([1], dtype=torch.uint8)).item()
    low = torch.full((100_000,), step / 81)
    decoded = decode_second_moment(encode_second_moment(low, _noise(low.shape)))
    assert set(decoded.unique().tolist()) == {0.0, step} and abs(decoded.ne(0).float().mean().item() * 3 - 1) < 0.02
    assert (
        encode_second_moment(torch.zeros(4), noise).eq(0).all()
        and encode_first_moment(torch.zeros(4), noise).eq(0).all()
    )


def test_rounding_is_unbiased_in_the_stored_quantity():
    """The first moment in value, the second in its fourth root, between whose neighbours the step's ``v ** -0.5`` reads
    high and ``v`` itself low."""
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(200_000, generator=generator) * torch.logspace(-7, -2, 200_000)
    v = (x * x).float()
    means = {name: torch.zeros_like(x, dtype=torch.float64) for name in ("m", "root", "v", "rate")}
    draws = 64
    for seed in range(draws):
        noise = _noise(x.shape, seed)
        means["m"] += decode_first_moment(encode_first_moment(x, noise)).double() / draws
        decoded = decode_second_moment(encode_second_moment(v, noise)).double()
        means["root"] += decoded.pow(0.25) / draws
        means["v"] += decoded / draws
        means["rate"] += decoded.rsqrt() / draws
    signed_error = ((means["m"] - x.double()) * x.sign()).sum() / x.double().abs().sum()
    assert abs(signed_error.item()) < 1e-3
    exact = v.double()
    settled = exact > 1e-15  # past the equal steps under 2^-14
    assert abs((means["root"] / exact.pow(0.25))[settled].mean().item() - 1) < 1e-4
    assert 1e-4 < (means["v"] / exact)[settled].mean().item() - 1 < 5e-3
    assert 1e-4 < (means["rate"] * exact.sqrt())[settled].mean().item() - 1 < 5e-3


def test_one_stored_step_is_within_a_grid_step_of_its_value():
    x = torch.randn(50_000, generator=torch.Generator().manual_seed(2)) * 1e-4
    noise = _noise(x.shape)
    m = decode_first_moment(encode_first_moment(x, noise))
    assert ((m - x).abs() <= 0.25 * x.abs() + 2.0**-32).all()
    v = (x * x).float()
    root_ratio = (decode_second_moment(encode_second_moment(v, noise)) / v).pow(0.25)
    assert ((root_ratio - 1).abs() <= 1 / 16 + 2.0**-18 / v.pow(0.25)).all()


def _problem(moment_bits: int, steps: int = 60):
    torch.manual_seed(0)
    target = torch.randn(64, 32)
    weight = nn.Parameter((torch.randn(64, 32) * 0.5).bfloat16())
    optimizer = AdamWBF16([("w", weight)], lr=1e-2, weight_decay=0.0, moment_bits=moment_bits)
    losses = []
    for _ in range(steps):
        loss = (weight.float() - target).pow(2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return weight, optimizer, losses


def test_the_eager_step_trains_as_the_bf16_moments_do():
    weight, optimizer, compact = _problem(8)
    _, _, reference = _problem(16)
    state = optimizer.state[weight]
    assert state["exp_avg"].dtype == state["exp_avg_sq"].dtype == torch.uint8
    assert state["exp_avg"].any() and state["exp_avg_sq"].any()
    assert compact[-1] < 0.5 * compact[0]
    assert abs(compact[-1] / reference[-1] - 1) < 0.02, (compact[-1], reference[-1])


def test_fp32_parameters_keep_fp32_moments_and_the_default_is_bf16(monkeypatch):
    monkeypatch.delenv("HALO_ADAMW_MOMENT_BITS", raising=False)
    params = [("half", nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))), ("full", nn.Parameter(torch.zeros(4)))]
    for bits, expected in ((None, torch.bfloat16), (8, torch.uint8)):
        optimizer = AdamWBF16(params, moment_bits=bits)
        for _, p in params:
            p.grad = torch.ones_like(p)
        optimizer.step()
        assert optimizer.state[params[0][1]]["exp_avg"].dtype == expected
        assert optimizer.state[params[1][1]]["exp_avg"].dtype == torch.float32


def test_a_resumed_state_replays_and_the_other_format_is_refused():
    weight, optimizer, _ = _problem(8, steps=3)
    saved, start = copy.deepcopy(optimizer.state_dict()), weight.detach().clone()
    grad = torch.randn(64, 32, generator=torch.Generator().manual_seed(3)).bfloat16()

    def step_from_saved(bits: int) -> torch.Tensor:
        p = nn.Parameter(start.clone())
        resumed = AdamWBF16([("w", p)], lr=1e-2, weight_decay=0.0, moment_bits=bits)
        resumed.load_state_dict(copy.deepcopy(saved))
        p.grad = grad.clone()
        resumed.step()
        return torch.cat(
            [
                p.detach().view(torch.int16).flatten(),
                *(resumed.state[p][k].flatten() for k in ("exp_avg", "exp_avg_sq")),
            ]
        )

    assert torch.equal(step_from_saved(8), step_from_saved(8))
    with pytest.raises(ValueError, match="HALO_ADAMW_MOMENT_BITS"):
        step_from_saved(16)
    _, wide, _ = _problem(16, steps=2)
    narrow = AdamWBF16([("w", nn.Parameter(start.clone()))], lr=1e-2, moment_bits=8)
    with pytest.raises(ValueError, match="HALO_ADAMW_MOMENT_BITS"):
        narrow.load_state_dict(wide.state_dict())


def test_a_state_swapped_in_without_load_state_dict_is_refused_at_the_step():
    weight, optimizer, _ = _problem(8, steps=1)
    optimizer.state[weight]["exp_avg"] = torch.zeros_like(weight)
    weight.grad = torch.ones_like(weight)
    with pytest.raises(ValueError, match="HALO_ADAMW_MOMENT_BITS"):
        optimizer.step()


@pytest.mark.parametrize(("raw", "bits"), [(None, 16), ("16", 16), ("8", 8)])
def test_the_switch_resolves_to_a_width(monkeypatch, raw, bits):
    monkeypatch.delenv("HALO_ADAMW_MOMENT_BITS", raising=False)
    if raw is not None:
        monkeypatch.setenv("HALO_ADAMW_MOMENT_BITS", raw)
    assert env.adamw_moment_bits() == bits
    assert AdamWBF16([("w", nn.Parameter(torch.zeros(2)))])._moment_bits == bits


def test_any_other_width_raises(monkeypatch):
    monkeypatch.setenv("HALO_ADAMW_MOMENT_BITS", "4")
    with pytest.raises(ValueError, match="HALO_ADAMW_MOMENT_BITS"):
        env.adamw_moment_bits()
    with pytest.raises(ValueError, match="moment_bits"):
        AdamWBF16([("w", nn.Parameter(torch.zeros(2)))], moment_bits=4)


@pytest.mark.parametrize("arch", [89, 120])
@pytest.mark.parametrize("skips_untouched", [False, True])
def test_the_fused_kernel_compiles_with_one_byte_moments(arch, skips_untouched):
    """Byte stores of both moments, and the second moment's fourth root beside the bf16 kernel's square root."""
    flags = ("HAS_GRAD_SCALE", "HAS_SKIP", "SKIPS_UNTOUCHED", "COMPACT_MOMENTS", "NUMEL_DIVISIBLE")
    aligned = ("P_ALIGNED", "GRAD_ALIGNED", "EA_ALIGNED", "EASQ_ALIGNED")
    sizes = ("TABLE_SIZE", "BLOCKS_PER_PROGRAM", "BLOCK_SIZE")

    def ptx(moments: str) -> str:
        signature = {
            "p_base": "*bf16",
            "grad_base": "*bf16",
            "ea_base": moments,
            "easq_base": moments,
            "index_table": "*i64",
            "hparam_table": "*fp32",
            "num_tensors": "i32",
            "grad_scale_ptr": "*fp32",
            "skip_ptr": "*i1",
            "touched_ptr": "*u8",
            **dict.fromkeys((*flags, *aligned, *sizes), "constexpr"),
        }
        constexprs = {
            **dict.fromkeys(flags, True),
            **dict.fromkeys(aligned, True),
            "SKIPS_UNTOUCHED": skips_untouched,
            "COMPACT_MOMENTS": moments == "*u8",
            "TABLE_SIZE": 1,
            "BLOCKS_PER_PROGRAM": 16,
            "BLOCK_SIZE": SR_BLOCK_SIZE,
        }
        source = ASTSource(fn=_adam_bf16_sr_kernel, signature=signature, constexprs=constexprs, attrs={})
        options = {"num_warps": _ADAM_NUM_WARPS, "maxnreg": _ADAM_MAX_REGISTERS}
        return triton.compile(source, target=GPUTarget("cuda", arch, 32), options=options).asm["ptx"]

    compact, wide = ptx("*u8"), ptx("*bf16")
    assert "st.global.b8" in compact or "st.global.v4.b8" in compact or "st.global.v2.b8" in compact, "no byte store"
    assert compact.count("sqrt.") > wide.count("sqrt.") and compact.count("div.") == wide.count("div.")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
