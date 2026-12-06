"""The last GptOss EP layer of a loss-only training forward computes its experts at the positions the loss scores:
the loss and every gradient stay those of the full forward, the other positions get zeros, and any forward that
returns logits or hidden states, or runs another process' layers, keeps every position."""

from types import SimpleNamespace

import pytest
import torch
from transformers import GptOssConfig, GptOssForCausalLM

from halo.distributed.expert_parallel import config as ep_config
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.models import TINY_GPTOSS_CONFIG

# The CPU GEMMs round a row by where it sits in its group, so the comparison is to fp32 rounding, not bitwise.
TOL = 1e-5


@pytest.fixture
def model_and_batch(monkeypatch):
    monkeypatch.setattr(ep_config, "supports_grouped_mm", lambda: True)
    torch.manual_seed(0)
    model = GptOssForCausalLM(GptOssConfig(**{**TINY_GPTOSS_CONFIG, "num_hidden_layers": 2}))
    apply_ep_layers(model, ParallelismConfig(ep_size=1).ep_config())
    input_ids = torch.randint(2, 50, (2, 24))
    labels = input_ids.clone()
    labels[:, :11] = -100  # a prompt
    labels[1, 20:] = -100  # padding
    return model.train(), input_ids, labels


def _loss_grads_and_last_output(model, input_ids, labels, scored):
    last = named_ep_layers(model)[-1][1]
    last.score_rows(labels if scored else None)
    seen = []
    hook = last.register_forward_hook(lambda module, args, output: seen.append(output[0].detach()))
    model.zero_grad()
    loss = model(input_ids=input_ids, labels=labels).loss
    loss.backward()
    hook.remove()
    return loss.detach(), [param.grad for param in model.parameters()], seen[0]


def test_the_loss_and_every_gradient_match_the_full_forward(model_and_batch):
    model, input_ids, labels = model_and_batch
    want_loss, want_grads, full = _loss_grads_and_last_output(model, input_ids, labels, scored=False)
    loss, grads, kept = _loss_grads_and_last_output(model, input_ids, labels, scored=True)
    torch.testing.assert_close(loss, want_loss, rtol=TOL, atol=0)
    for grad, want in zip(grads, want_grads, strict=True):
        torch.testing.assert_close(grad, want, rtol=TOL, atol=TOL * want.abs().max().item())
    # Position s is scored by the label of s + 1: the experts ran there and nowhere else.
    scored = torch.nn.functional.pad(labels, (0, 1), value=-100)[:, 1:] != -100
    assert kept[~scored].abs().max() == 0 and full[~scored].abs().min(dim=-1).values.max() > 0
    torch.testing.assert_close(kept[scored], full[scored], rtol=TOL, atol=TOL)


def test_an_eval_forward_and_other_row_counts_keep_every_position(model_and_batch):
    model, input_ids, labels = model_and_batch
    last = named_ep_layers(model)[-1][1]
    last.score_rows(labels)
    seen = []
    last.register_forward_hook(lambda module, args, output: seen.append(output[0].detach()))
    with torch.no_grad():
        model.eval()(input_ids=input_ids)
        model.train()(input_ids=input_ids[:, :20])
    assert all(output.abs().min(dim=-1).values.min() > 0 for output in seen)


@pytest.mark.parametrize(
    ("inputs", "mode", "training", "scores"),
    [
        ({"skip_logits": True}, None, True, True),
        ({"skip_logits": False}, None, True, False),  # the logits of every position are returned
        ({}, None, True, False),
        ({"skip_logits": True, "output_hidden_states": True}, None, True, False),
        ({"skip_logits": True, "shift_labels": None}, None, True, False),
        ({"skip_logits": True}, None, False, False),
        ({"skip_logits": True}, "is_pp_mode", True, False),
        ({"skip_logits": True}, "is_tp_mode", True, False),
        ({"skip_logits": True}, "is_expert_tp_mode", True, False),
    ],
)
def test_the_trainer_hands_labels_to_the_last_layer_of_a_loss_only_training_forward(inputs, mode, training, scores):
    calls = []
    layers = [SimpleNamespace(score_rows=None), SimpleNamespace(score_rows=calls.append)]
    modes = {name: name == mode for name in ("is_pp_mode", "is_tp_mode", "is_expert_tp_mode")}
    trainer = SimpleNamespace(
        _ep_layers=lambda: layers,
        parallelism_config=SimpleNamespace(**modes),
        model=SimpleNamespace(training=training),
    )
    labels = torch.tensor([[1, 2]])
    DistributedSFTTrainer._score_last_layer_labelled_rows(trainer, {**inputs, "labels": labels})
    assert calls == [labels if scores else None]


def test_the_env_switch_and_other_families_score_every_position(model_and_batch, monkeypatch):
    model, _, labels = model_and_batch
    last = named_ep_layers(model)[-1][1]
    last.score_rows(labels)
    assert last._scored_rows[1] == 22  # 13 completion positions and 9
    monkeypatch.setenv("HALO_LAST_LAYER_SCORED_ROWS", "0")
    last.score_rows(labels)
    assert last._scored_rows is None
    monkeypatch.delenv("HALO_LAST_LAYER_SCORED_ROWS")
    monkeypatch.setattr(type(last), "SCORED_ROWS_ONLY_AS_LAST_LAYER", False)
    last.score_rows(labels)
    assert last._scored_rows is None


def _assert_grads_close(grads, want_grads):
    for grad, want in zip(grads, want_grads, strict=True):
        torch.testing.assert_close(grad, want, rtol=TOL, atol=TOL * want.abs().max().item())


def _single_labelled(labels):
    one = torch.full_like(labels, -100)
    one[0, 15] = labels[0, 15]
    return one


def _two_labelled_tokens(labels):
    """A two-token row whose second token is labelled: only position 0 is scored."""
    short = labels[:, :2].clone()
    short[:, 1] = 9
    return short


def _packed(labels):
    """Two documents per row, each first position unlabelled as the packing collators mark it."""
    packed = labels.clone()
    packed[:, :11] = 7
    packed[:, [0, 12]] = -100
    return packed


@pytest.mark.parametrize(
    "relabel",
    [_single_labelled, _packed, _two_labelled_tokens, lambda labels: labels[:1]],
    ids=["one-labelled-token", "packed-documents", "two-tokens", "batch-one"],
)
def test_edge_label_layouts_match_the_full_forward(model_and_batch, relabel):
    model, input_ids, labels = model_and_batch
    labels = relabel(labels)
    input_ids = input_ids[: labels.shape[0], : labels.shape[1]]
    want_loss, want_grads, _ = _loss_grads_and_last_output(model, input_ids, labels, scored=False)
    loss, grads, _ = _loss_grads_and_last_output(model, input_ids, labels, scored=True)
    torch.testing.assert_close(loss, want_loss, rtol=TOL, atol=0)
    _assert_grads_close(grads, want_grads)


def test_gradient_accumulation_with_a_new_mask_per_micro_batch(model_and_batch):
    """Each micro-batch's forward and backward read its own mask: the second must not run under the first's."""
    model, input_ids, labels = model_and_batch
    second = labels.clone()
    second[:, 11:16] = -100
    second[0, 3:6] = input_ids[0, 3:6]
    last = named_ep_layers(model)[-1][1]

    def accumulate(scored):
        model.zero_grad()
        for micro in (labels, second):
            last.score_rows(micro if scored else None)
            model(input_ids=input_ids, labels=micro).loss.backward()
        return [param.grad.clone() for param in model.parameters()]

    _assert_grads_close(accumulate(scored=True), accumulate(scored=False))


@pytest.mark.parametrize("use_reentrant", [True, False])
def test_a_checkpointed_last_layer_recomputes_under_the_same_mask(model_and_batch, use_reentrant):
    model, input_ids, labels = model_and_batch
    want_loss, want_grads, _ = _loss_grads_and_last_output(model, input_ids, labels, scored=False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    loss, grads, _ = _loss_grads_and_last_output(model, input_ids, labels, scored=True)
    torch.testing.assert_close(loss, want_loss, rtol=TOL, atol=0)
    _assert_grads_close(grads, want_grads)


def test_no_labelled_position_keeps_every_position(model_and_batch):
    model, _, labels = model_and_batch
    last = named_ep_layers(model)[-1][1]
    last.score_rows(torch.full_like(labels, -100))
    assert last._scored_rows is None
    last.score_rows(labels[:, :1])  # one position, whose next token lies past the row
    assert last._scored_rows is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
