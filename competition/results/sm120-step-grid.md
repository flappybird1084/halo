# Step-time grid on one RTX PRO 6000 (SM120)

Median step time in milliseconds, 20 timed steps after 5 warm-up steps, 2 launches per cell, seed 42.
All four arms ran in one Slurm job on the same card. Lower is better.

The model is an 8-layer stand-in with gpt-oss-20b's real widths (hidden 2880, vocabulary 201088, 32 experts),
not the 24-layer checkpoint, so these are relative numbers. The full model has three times the per-layer work
and the same embedding and optimizer work, which shifts the short-sequence points more than the long ones.

| seq x batch | base `db5cca3f` | `feat/sm120-gptoss-kernels` | this branch | this branch, 8-bit moments |
|---|---|---|---|---|
| 1024 x 1 | 201.7 | 167.0 | 138.0 | 120.1 |
| 2048 x 1 | 242.8 | 190.8 | 159.4 | 140.1 |
| 4096 x 1 | 356.5 | 257.2 | 209.1 | 190.2 |
| 8192 x 1 | 668.0 | 413.4 | 327.1 | 308.2 |
| 16384 x 1 | 1618.9 | 774.4 | 602.4 | 582.9 |
| 32768 x 1 | out of memory | 1682.4 | 1383.4 | 1305.7 |
| 1024 x 16 | 865.1 | 694.0 | 520.2 | 501.2 |
| 2048 x 8 | 912.5 | 684.6 | 521.6 | 502.5 |
| 4096 x 4 | 1007.0 | 693.7 | 532.4 | 512.9 |
| 8192 x 2 | 1202.7 | 718.4 | 556.1 | 536.4 |

Geometric mean speedup:

| arm | vs base (9 points, 32768 x 1 left out) | vs `feat/sm120-gptoss-kernels` (10 points) |
|---|---|---|
| `feat/sm120-gptoss-kernels` | 1.454 | 1.000 |
| this branch | 1.845 | 1.264 |
| this branch, 8-bit moments | 1.973 | 1.350 |

Switches for the two arms of this branch: `HALO_GRADIENT_CHECKPOINTING_PLAN=1 HALO_WEIGHT_GRAD_NORMS=1`, and
`HALO_ADAMW_MOMENT_BITS=8` on top for the last column. The 8-bit moments change the optimizer's arithmetic;
their loss check has only been run on Qwen3-4B (it passed there), not on gpt-oss-20b.

Not measured here: the 24-layer checkpoint, the largest batch each point fits (the batched points above hold
16384 tokens per step), and loss agreement with base on gpt-oss-20b.
