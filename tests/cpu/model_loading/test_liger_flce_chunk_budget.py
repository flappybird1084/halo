"""The fused loss scores only the positions that carry a label and sizes its chunks by a logits byte budget: one
chunk while a row fits it, and bounded logits past it. Liger's fixed vocab / hidden ratio splits a 1k-token gpt-oss row into eight chunks, each rewriting the whole
lm_head gradient."""

import math
import sys
import types

import pytest
import torch

from halo.model_loading.liger import cross_entropy
from halo.model_loading.liger.cross_entropy import FLCE_CHUNK_LOGITS_BYTES, flce_chunk_mem_const

VOCAB, HIDDEN = 201088, 2880  # gpt-oss-20b


def _liger_chunks(tokens: int, chunk_mem_const: int) -> tuple[int, int]:
    """``(chunks, chunk_size)`` as ``fused_linear_cross_entropy_forward`` derives them."""
    inc_factor = math.ceil(VOCAB / (chunk_mem_const * HIDDEN))
    chunk_size = min(1 << (math.ceil(tokens / inc_factor) - 1).bit_length(), tokens)
    return math.ceil(tokens / chunk_size), chunk_size


@pytest.mark.parametrize("tokens", [1024, 4096, 8192])
def test_a_row_within_the_budget_scores_in_one_chunk(tokens):
    assert _liger_chunks(tokens, flce_chunk_mem_const(tokens, VOCAB, HIDDEN, 2))[0] == 1


@pytest.mark.parametrize("tokens", [16384, 32768, 12 * 4096, 131072])
def test_a_longer_row_keeps_each_chunk_near_the_budget(tokens):
    """Liger rounds the chunk to a power of two, so a chunk may reach twice the budget, never more."""
    _, chunk_size = _liger_chunks(tokens, flce_chunk_mem_const(tokens, VOCAB, HIDDEN, 2))
    assert chunk_size * VOCAB * 2 <= 2 * FLCE_CHUNK_LOGITS_BYTES


def test_the_budget_overrides_the_chunk_mem_const_upstream_passes(monkeypatch):
    seen = {}
    module = types.ModuleType("fake_upstream_model")
    module.LigerForCausalLMLoss = lambda **kwargs: seen.update(kwargs)
    monkeypatch.setitem(sys.modules, "fake_upstream_model", module)
    cross_entropy.install_flce_chunk_budget("fake_upstream_model")
    cross_entropy.install_flce_chunk_budget("fake_upstream_model")  # idempotent: one wrapper
    hidden = torch.zeros(1, 1024, HIDDEN, dtype=torch.bfloat16)
    module.LigerForCausalLMLoss(hidden_states=hidden, lm_head_weight=torch.empty(VOCAB, HIDDEN), chunk_mem_const=8)
    assert seen["chunk_mem_const"] == flce_chunk_mem_const(1024, VOCAB, HIDDEN, 2)


def test_the_fused_head_scores_only_the_positions_that_carry_a_label():
    """Prompt tokens and padding (label -100 after the shift) add nothing to the loss: their rows leave the call."""
    hidden = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)
    labels = torch.tensor([[-100, -100, 5, 6], [-100, 7, -100, -100]])
    kept = cross_entropy._scored_rows_only({"hidden_states": hidden, "labels": labels, "lm_head_weight": None})
    # Shifted labels: [-100, 5, 6, -100] and [7, -100, -100, -100], so rows 1, 2 and 4 of the flattened batch stay.
    assert kept["labels"] is None
    assert kept["shift_labels"].tolist() == [5, 6, 7]
    assert torch.equal(kept["hidden_states"], hidden.reshape(-1, 3)[[1, 2, 4]])


@pytest.mark.parametrize(
    "shift_labels",
    [torch.tensor([[1, 2, 3, 4]]), torch.full((1, 4), -100)],
    ids=["nothing_masked", "everything_masked"],
)
def test_a_call_with_nothing_to_drop_or_nothing_left_is_unchanged(shift_labels):
    call = {"hidden_states": torch.zeros(1, 4, 3), "shift_labels": shift_labels, "lm_head_weight": None}
    assert cross_entropy._scored_rows_only(call) is call


def test_per_position_predictions_keep_every_row():
    call = {
        "hidden_states": torch.zeros(1, 4, 3),
        "labels": torch.tensor([[-100, 1, 2, 3]]),
        "return_predicted_tokens": True,
    }
    assert cross_entropy._scored_rows_only(call) is call


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
