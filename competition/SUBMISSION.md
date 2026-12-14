# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): gpt-oss-20b-sft-par-ep1
- Best-use tracks: modal
- Team lead: @flappybird1084 (Rian Butala). Team: Avinash Senthil (@xerneas3318), Akki Singh
- Branch of the public fork that holds the final code: competition

## What changed and why

On 8x RTX PRO 6000 (SM12x, PCIe only) the row's step was mostly GPU-to-GPU traffic, so we cut the bytes at the
source. A startup probe lets NCCL use PCIe peer-to-peer; FSDP2's weight all-gather sends only the weights that
changed since the last step and rebuilds them in place; embedding traffic moves only the rows a step used; and expert
weight gradients are summed once on their owning rank through an all-to-all instead of a full reduce-scatter. On the
compute side, Triton grouped GEMMs with fused bias and GLU replace torch's per-expert loop on SM120, sliding-window
layers run block-sparse FlexAttention, attention outputs are replayed instead of recomputed, the loss scores only
labelled rows, and a memory-aware plan drops checkpoint recompute where memory allows. Everything lives in `halo/`,
the row's YAML is unchanged, and each change has a `HALO_*` switch.

## Result

4k x 1: 3.64 s per step on base, 1.02 s on ours (3.6x), on 8x RTX PRO 6000, attention forced to SDPA on both sides,
seed 42, steady-state mean over 24 steps, 3 repeats. Base numbers come from earlier jobs on a slower box; Modal boxes
vary up to 2x in bandwidth.

- seq 1k, batch 1: 3.45 -> 0.54
- seq 2k, batch 1: base not measured -> 0.77
- seq 4k, batch 1: 3.64 -> 1.02
- seq 8k, batch 1: base not measured -> 1.79
- seq 16k, batch 1: 6.50 -> 2.26
- seq 32k, batch 1: base out of memory -> 4.48
- seq 1k, batch 8: base not measured -> 1.71
- seq 2k, batch 4: base not measured -> 1.71
- seq 4k, batch 8: base out of memory -> 3.72 (earlier branch, Dec 12)
- odd shapes 77x2, 129x1, 1000x3, 3001x1: 4.20 -> 0.90 (slowest of each side)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-sft-par-ep1 --point 4096x1
```

8 GPUs, measured on RTX 6000 PRO, about 6 minutes per launch, with attention forced to SDPA as the organizers run this
GPU. No environment variables are needed.

## What it builds on

Halo at `db5cca3f`; [Liger Kernel](https://github.com/linkedin/Liger-Kernel)'s fused linear cross-entropy (already in
Halo); the sparse embedding-gradient idea from [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt);
PyTorch FSDP2's custom all-gather hook, FlexAttention and SDPA flash; Triton; NCCL. Code written with Claude Code.
Writeup: https://huggingface.co/spaces/flappybird1084/halo-writeup

## Limits

The communication changes and SM120 kernels switch on only on SM12x. On NVLink GPUs only the checkpoint plan, the
attention replay and the labelled-row loss apply, and the delta gather stays off. Not bit-identical to base (order of
additions only, nothing below bf16): expert-gradient all-to-all, P2P transport, SM120 GEMMs, FlexAttention sliding
layers, labelled-row loss, last-layer scored rows. Base was not re-measured on the same box as the final branch, and
2k, 8k and largest-batch base points are missing. Startup is 5 to 25 s longer.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @flappybird1084, 2026-12-02
