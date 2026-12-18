# Round 4 plan: residual diffusion on top of the 4R U-Net

Status: **implemented in [experiments-round-4/](../experiments-round-4/) and run; results in [results/round4/](../results/round4/).** Date: 2026-11-29.

## Motivation

The deterministic U-Net (4R) is our most accurate model: 2.87% test relative L2, with test masked MSE 2.25e-5. Direct diffusion on the same backbone is worse (7.56%). The samples are noisy rather than sharp ([validation audit](validation-audit-20261129.md)). The course brief suggests a residual variant: a regression model gets the smooth bulk right, and a diffusion model generates only the correction `u − u_reg`.

## What Experiment 6 already tells us

Experiment 6 used exactly this residual design, with the Fourier DeepONet as the base. It ended up **worse than its own base** ([results/comparison.csv](../results/comparison.csv), test split):

| Model | Test MSE | Ratio to base |
|---|---:|---:|
| Fourier DeepONet (base) | 4.03e-5 | 1.00 |
| Residual DDPM, single draw (DDIM-50) | 9.26e-5 | 2.30 |
| Residual DDPM, mean of 3 draws | 4.90e-5 | 1.21 |

The ratios follow a simple pattern. Suppose the residual cannot be predicted from `x`, so it behaves like zero-mean noise with variance σ². A perfect generative model then samples an *independent* residual with the same variance. One draw gives an expected MSE of 2σ², which is twice the base error. The mean of K draws gives σ²(1 + 1/K), which is 1.33σ² for K = 3. The observed ratios are 2.30 and 1.21.

So the residual model in Experiment 6 appears to have learned the *distribution* of the base model's errors, but not their *values*. That is the expected behaviour of a generative model on a deterministic target, and it is the main risk for this experiment as well:

- Residual diffusion can lower MSE only to the extent that the base model's residual is predictable from `x`. A deterministic regression model can capture that same predictable part.
- Without a matched regression control, a residual-diffusion result cannot be interpreted.

## Design

Two matched arms share one frozen base model and one residual target.

| | Arm A: residual DDPM | Arm B: residual U-Net (control) |
|---|---|---|
| Base | frozen 4R checkpoint `results/unet_regression/11604740/best-regression.pt`, epoch 37 | same |
| Target | `r = u − u_4R` on valid pixels, standardized with training-split statistics | same |
| Network | `ConditionalUNet(residual=True, base=36)`: noisy residual (2 channels) plus the standardized 4R prediction (2 channels). This is the Experiment 6 architecture, so only the base model changes. | same network with zero noisy input and t = 0. This is the 4R recipe applied to the residual. |
| Objective | masked epsilon MSE, 1,000 linear steps | masked MSE on `r` |
| Optimizer | AdamW, batch 16, FP32, EMA 0.999, gradient clip 1; warmup + cosine to 1e-6, peak 1e-4, 220,500 updates (the Round 3 protocol) | same optimizer and schedule; the update budget is reported if it stops early |
| Selection | generated-field MSE on the 128-design validation panel every 20 epochs (Round 3 protocol); DDIM-20 vs DDIM-50 on full validation | validation masked field MSE |
| Output | `u_4R + r_sample`, clipped to [-1, 1], with masked pixels set to 0 | `u_4R + r_pred`, same post-processing |

**Why the 4R residual is usable for training.** At its selected epoch, 4R's training and validation MSE are nearly equal: 3.21e-5 vs 2.91e-5 at epoch 37, a ratio of 0.91. Its residuals on the training split should therefore look like its residuals on held-out designs. Out-of-fold predictions are not needed. This assumption will be checked directly, by comparing train and validation residual statistics before training.

## Evaluation (after validation-only selection)

Arm A, Arm B, and 4R itself, on `test` and `test_extrap`:

- Relative L2, 3-pixel edge relative L2, gradient relative L2, and time per prediction, with the existing metric code.
- **Arm A at K = 1, 3, 8 draws,** with per-design sample variance. The plot of MSE against K checks the σ²(1 + 1/K) pattern directly.
- **Sanity checks:** a zero residual must reproduce 4R exactly; and the residual standard deviation and its 4R-error equivalent are reported.

**Reading the results:**

- If Arm B beats 4R, part of the residual was predictable, and the remaining question is whether Arm A matches Arm B.
- If Arm A at K = 1 lands near 2 × MSE(4R), we have a measured confirmation that, for this deterministic map, diffusion's sampling noise costs accuracy. That is a clear negative result to report.
- Arm A could be better on gradient or edge metrics and worse on MSE. That would be the "sharper but noisier" trade-off, and it should be reported as such.

## Implementation (no frozen file is modified)

A new folder, `experiments-round-4/`, contains:

- `base_predictions.py`: loads the 4R checkpoint with the unchanged `experiments/unet_regression/paired_model.py` and writes `u_4R` for all 9,789 designs to an HDF5 file under `/scratch`, with hashes. This takes a few GPU minutes.
- `train.py`: one script with `--arm diffusion|regression`. It imports the unchanged `models.ConditionalUNet`, `ddim_update`, `schedule`, the Round 2 `FieldData`/`validation_rows` helpers, the Round 3 `schedules.Schedule`, and `metric_utils`. It follows the Round 3 training loop and its recovery checkpoints.
- `evaluate.py`, `run.sbatch` (taking a `--data` argument for the moved dataset), unit tests, and a CPU smoke test.

## Compute and timeline

| Step | Resource | Estimate |
|---|---|---|
| Base predictions | 1 V100 | under 10 min |
| Arm A training | 1 V100 | about 3.5 h (Round 3 timing) |
| Arm B training | 1 V100 | about 1–3.5 h |
| Evaluation, Arm A with K = 8 on both held-out splits | 1 V100 | about 1 h |

Arms A and B can run in parallel within the two-job limit. Implementation and CPU tests take about a day. Training and evaluation take about a day. All of this fits the Dec 2–9 window and leaves Dec 9–16 for analysis and the poster. A single training seed is planned; replicate with more seeds only if Arm A or Arm B beats 4R.
