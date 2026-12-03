"""GptOss takes ``sdpa_flex_sliding`` only once its sinks are reset, where dropping ``s_aux`` is exact; live sinks keep
plain SDPA."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from transformers import GptOssConfig
from transformers.models.gpt_oss.modeling_gpt_oss import eager_attention_forward

from halo.models.attention import sdpa_flex_sliding
from halo.models.attention.gpt_oss_sinks import RESOLVED_SINKS_RESET_ATTR, neutralized_sink_value
from halo.models.attention.sdpa_flex_sliding import SDPA_FLEX_SLIDING, resolve_flex_sliding_attn_implementation

_TINY = {
    "num_hidden_layers": 2,
    "hidden_size": 64,
    "intermediate_size": 64,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "num_local_experts": 4,
    "num_experts_per_tok": 2,
    "vocab_size": 128,
    "sliding_window": 8,
    "layer_types": ["sliding_attention", "full_attention"],
}


def _config(sinks_reset):
    config = GptOssConfig(**_TINY)
    if sinks_reset is not None:
        setattr(config, RESOLVED_SINKS_RESET_ATTR, sinks_reset)
    return config


@pytest.mark.parametrize(("sinks_reset", "resolved"), [(None, "sdpa"), (False, "sdpa"), (True, SDPA_FLEX_SLIDING)])
def test_only_reset_sinks_resolve_gpt_oss_to_flex_sliding(sinks_reset, resolved):
    """Live or unrecorded sinks need a sink-carrying kernel; reset ones contribute a zero softmax column."""
    with patch.object(torch.cuda, "is_available", lambda: True):
        assert resolve_flex_sliding_attn_implementation(_config(sinks_reset), "sdpa") == resolved


def _sdpa_kwargs(sinks_reset: bool) -> dict:
    """The kwargs ``flex_sliding_attention`` hands SDPA for one CPU call carrying ``s_aux``."""
    module = SimpleNamespace(config=_config(sinks_reset), is_causal=True)
    query = torch.zeros(1, 4, 16, 16)
    key = value = torch.zeros(1, 2, 16, 16)
    seen = {}

    def record(module, query, key, value, attention_mask, **kwargs):
        seen.update(kwargs)
        return query.transpose(1, 2), None

    with patch.dict(sdpa_flex_sliding.ALL_ATTENTION_FUNCTIONS, {"sdpa": record}):
        sdpa_flex_sliding.flex_sliding_attention(module, query, key, value, None, s_aux=torch.zeros(4))
    return seen


def test_reset_sinks_drop_s_aux():
    assert "s_aux" not in _sdpa_kwargs(sinks_reset=True)


def test_live_sinks_keep_s_aux():
    assert "s_aux" in _sdpa_kwargs(sinks_reset=False)


def test_a_neutralized_sink_column_leaves_attention_unchanged():
    """The premise of dropping ``s_aux``: GptOss's eager attention with a dtype-min sink equals sink-free SDPA."""
    torch.manual_seed(0)
    heads, kv_heads, seq, dim = 4, 2, 12, 16
    query = torch.randn(1, heads, seq, dim)
    key, value = torch.randn(1, kv_heads, seq, dim), torch.randn(1, kv_heads, seq, dim)
    causal = torch.ones(seq, seq, dtype=torch.bool).tril()
    additive = torch.zeros(1, 1, seq, seq).masked_fill(~causal, torch.finfo(torch.float32).min)
    module = SimpleNamespace(
        num_key_value_groups=heads // kv_heads,
        sinks=torch.full((heads,), neutralized_sink_value(torch.float32)),
        training=False,
    )
    with_sinks, _ = eager_attention_forward(module, query, key, value, additive, scaling=dim**-0.5)
    without = F.scaled_dot_product_attention(query, key, value, is_causal=True, scale=dim**-0.5, enable_gqa=True)
    torch.testing.assert_close(with_sinks, without.transpose(1, 2), rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
