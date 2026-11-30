# Round 4: residual learning on top of the frozen 4R U-Net

Code: [experiments-round-4/](../../experiments-round-4/) at commit ce11df7. Design and motivation: [docs/residual-4r-plan.md](../../docs/residual-4r-plan.md).

Both arms learn the correction `r = u − u_4R` to the frozen deterministic U-Net from [job 11604740](../unet_regression/11604740/). They use the same 5,602,322-parameter network and the same input, which is the standardized 4R prediction, and they differ only in how they learn `r`:

- **Arm A, residual DDPM:** conditional diffusion on `r`, sampled with DDIM.
- **Arm B, residual U-Net:** deterministic regression of `r`.

Each arm has one training seed, 6180. Checkpoints and DDIM step counts were selected on validation only. The held-out splits were each scored once.

## Headline results

Mean per-design relative L2 over valid pixels, with the same metric code as all earlier rounds. "MSE ratio" is the per-design masked MSE divided by that of 4R on the same split.

**Test (881 designs)**

| Model | Rel. L2 | Edge rel. L2 | Gradient rel. L2 | MSE ratio vs 4R | Time per prediction (V100, batch 1) |
|---|---:|---:|---:|---:|---:|
| 4R (frozen base) | 2.873% | 4.46% | 38.2% | 1.00 | — |
| **Arm B: residual U-Net** | **2.511%** | **3.94%** | 37.3% | **0.89** | 7.2 ms + 4R |
| Arm A: residual DDPM, one draw (mean over 8 draws) | 3.304% | 5.06% | 45.7% | 1.34 | 154 ms + 4R |
| Arm A: mean of 3 draws | 2.833% | 4.45% | 39.1% | 1.06 | 3 × 154 ms + 4R |
| Arm A: mean of 8 draws | 2.633% | 4.09% | **36.5%** | 0.96 | 8 × 154 ms + 4R |

**Extrapolation (979 designs, thickest substrates)**

| Model | Rel. L2 | Edge rel. L2 | Gradient rel. L2 | MSE ratio vs 4R |
|---|---:|---:|---:|---:|
| 4R (frozen base) | 1.155% | 1.50% | 21.7% | 1.00 |
| **Arm B: residual U-Net** | 0.701% | 0.88% | 20.3% | **0.34** |
| Arm A: one draw (mean over 8 draws) | 0.856% | 0.97% | 21.1% | 0.72 |
| Arm A: mean of 8 draws | **0.647%** | **0.72%** | **17.2%** | 0.39 |

Arm B is the most accurate single-pass model so far. Its test error of 2.51% is below 4R (2.87%) and well below the PCA-32 + GP baseline (3.67%). Arm A needs eight draws to match Arm B on MSE. Even then it is behind on overall and edge error. It is ahead only on gradient error, and it costs about 170 times more compute.

## Diffusion = regression + sampling noise

For Arm A, the MSE of a K-draw ensemble follows `MSE(K) = a + b / K` almost exactly, fitted on K = 1, 3, 8:

| Split | Fitted `a` (K → ∞) | Arm B MSE | Fitted `b` | Measured pixel sample variance |
|---|---:|---:|---:|---:|
| test | 2.04e-5 | 2.00e-5 | 1.03e-5 | 1.0e-5 (K = 3), 9.5e-6 (K = 8) |
| test_extrap | 7.06e-7 | 6.97e-7 | 6.44e-7 | 7.5e-7 |

| K | Observed test MSE | Fit |
|---:|---:|---:|
| 1 | 3.072e-5 | 3.071e-5 |
| 3 | 2.376e-5 | 2.381e-5 |
| 8 | 2.170e-5 | 2.166e-5 |

The infinite-ensemble limit `a` matches the deterministic residual U-Net. The excess `b` matches the measured variance between draws. In other words, the diffusion model's conditional mean is the regression answer, and each draw adds independent noise of that variance on top. Each design has a single correct field, so this noise can only increase single-draw error. This is a measured version of the argument in the [design document](../../docs/residual-4r-plan.md), where we predicted a larger penalty (2×). The observed one-draw penalty is smaller, 1.34×, because the model's sample variance is smaller than the variance of the base residual.

## Training and selection

| | Arm A (DDPM) | Arm B (U-Net) |
|---|---|---|
| Job | 12238742, V100, 3 h 32 min | 12238743, V100, 3 h 38 min |
| Updates | 220,500 of 220,500 (warmup + cosine, peak 1e-4) | same |
| Selected checkpoint | epoch 420 (field MSE, 128-design panel, DDIM-50, every 20 epochs) | epoch 21 (field MSE, all 881 validation designs, every epoch) |
| Validation, selected | DDIM-20, mean of 3 single draws: rel. L2 3.577%, MSE 3.756e-5 | rel. L2 2.737%, MSE 2.708e-5 |
| 4R on validation | rel. L2 3.111%, MSE 2.917e-5 | same |

Arm B overfits early. Validation field MSE is lowest at epoch 21 and rises to 3.4e-5 by epoch 500, while training loss keeps falling (see `regression-seed6180/history.jsonl`). Arm A's validation field MSE flattens after about epoch 400.

## Checks

- **Base reproduction.** Job 12238685, on a P100 like the original 4R run, regenerated `u_4R` for all designs. It reproduced the published 4R test and extrapolation relative L2 to within 3e-11 and 1.3e-10 ([base-4r-predictions.json](base-4r-predictions.json)).
- **Train/validation residual size.** The RMS of the 4R residual is 0.00485 on train and 0.00540 on validation, so training on in-sample 4R residuals is reasonable.
- **Zero residual.** With `r = 0`, every evaluation reproduces 4R exactly (maximum per-design metric gap 0).
- **Integrity.** `evaluate.py` checked the checkpoint hashes against `validation.json` and the base-prediction hash against the training config.

## Limitations

- **One training seed per arm.** The Arm B improvement over 4R (MSE ratio 0.89 on test) has not been replicated across seeds.
- **Small, early-selected correction.** Arm B's checkpoint is from epoch 21 of a 500-epoch cosine schedule. A schedule or regularization designed for this small target might do better or worse.
- **Extrapolation gains are on a tiny base error.** The large relative improvements on `test_extrap` are on top of a 4R error that is already 1.15%.
- **Timing excludes the 4R forward pass.** 4R took 10 ms per design on a P100 in job 11604740, so both arms need one 4R pass per new design.
- **Not run:** the sampler variant that recomputes the noise estimate after clipping ([validation audit](../../docs/validation-audit-20261129.md), item 5).

## Figures

Rebuild both figures from the committed metrics with `python results/round4/make_figures.py`.

- [figures/ensemble_mse_vs_inverse_k.png](figures/ensemble_mse_vs_inverse_k.png): arm A's K-draw MSE against 1/K, with the `a + b/K` fit, arm B and 4R. One panel each for test and extrapolation.
- [figures/accuracy_vs_cost.png](figures/accuracy_vs_cost.png): test relative L2 against time per prediction for every reported model. Hardware differs between points, as noted on the figure.

## Files

- `base-4r-predictions.json`: the base reproduction check and residual statistics. The 642 MB HDF5 of predictions stays on Explorer at `/scratch/lyu.haor/round4/`.
- `{diffusion,regression}-seed6180/`: `config.json`, `history.jsonl`, `validation.json`, `complete.json`. Checkpoints are not in Git.
- `eval-{diffusion,regression}-{test,test_extrap}/`: `metrics.json`, with per-design records in `per_design.json`.
- `accounting.txt`, `gpu-*.txt`, `logs/`: Slurm accounting, `nvidia-smi` output and job logs.
