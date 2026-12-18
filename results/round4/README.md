# Round 4: residual learning on top of the frozen 4R U-Net

Code: [experiments-round-4/](../../experiments-round-4/). Design and motivation: [docs/residual-4r-plan.md](../../docs/residual-4r-plan.md).

Arms A, B and C learn the correction `r = u − u_4R` to the frozen deterministic U-Net from [job 11604740](../unet_regression/11604740/). They use the same 5,602,322-parameter network and the same input, which is the standardized 4R prediction. They differ only in how they learn `r`:

- **Arm A, residual DDPM:** conditional diffusion on `r`, sampled with DDIM.
- **Arm B, residual U-Net:** deterministic regression of `r`.
- **Arm C, residual flow matching:** rectified flow on `r`, sampled with Euler steps.
- **Single U-Net control:** no base model. A 4R-style U-Net with the same parameter count, trained from scratch on the field under the same protocol. It separates "residual learning helps" from "the Round 3 training protocol helps".

Every arm was trained with seeds 6180, 6181 and 6182 under the same protocol: 220,500 updates, warmup + cosine LR, and EMA. Checkpoints and sampler step counts were selected on validation only. Each held-out split was scored once per trained model.

## Headline results (mean ± sd over 3 training seeds)

Mean per-design relative L2 over valid pixels, with the same metric code as all earlier rounds. "MSE ratio" is the per-design masked MSE divided by that of 4R on the same split. Generative arms are scored with K = 8 draws per design; "1 draw" is the mean over those eight single draws. Every number below is in [summary.csv](summary.csv), which `python results/round4/summarize.py` rebuilds from the committed `eval-*/metrics.json`.

**Test (881 designs)**

| Model | Rel. L2 | Edge rel. L2 | Gradient rel. L2 | MSE ratio vs 4R | Time per prediction (V100, batch 1) |
|---|---:|---:|---:|---:|---:|
| 4R (frozen base) | 2.873% | 4.46% | 38.2% | 1.00 | 10 ms (P100) |
| **Arm B: residual U-Net** | **2.521 ± 0.009%** | 3.95 ± 0.02% | 37.3% | 0.895 ± 0.004 | 7 ms + 4R |
| **Single U-Net control** | 2.536 ± 0.003% | 3.93 ± 0.01% | **36.4%** | **0.862 ± 0.003** | 7 ms |
| Arm A: residual DDPM, 1 draw | 3.283 ± 0.024% | 5.02 ± 0.05% | 45.6% | 1.326 ± 0.009 | 151 ms + 4R |
| Arm A: mean of 8 draws | 2.624 ± 0.011% | 4.08 ± 0.02% | 36.5% | 0.960 ± 0.005 | 8 × 151 ms + 4R |
| Arm C: residual flow, 1 draw | 2.866 ± 0.010% | 4.14 ± 0.01% | 43.7% | 1.094 ± 0.002 | 131 ms + 4R |
| Arm C: mean of 8 draws | **2.519 ± 0.018%** | **3.75 ± 0.01%** | 36.7% | 0.952 ± 0.013 | 8 × 131 ms + 4R |

**Extrapolation (979 designs, thickest substrates)**

| Model | Rel. L2 | Edge rel. L2 | Gradient rel. L2 | MSE ratio vs 4R |
|---|---:|---:|---:|---:|
| 4R (frozen base) | 1.155% | 1.50% | 21.7% | 1.00 |
| Arm B: residual U-Net | 0.711 ± 0.008% | 0.91 ± 0.03% | 20.5% | 0.351 ± 0.006 |
| Single U-Net control | 0.690 ± 0.015% | 0.86 ± 0.03% | 18.8% | 0.342 ± 0.012 |
| Arm A: 1 draw | 0.832 ± 0.023% | 0.93 ± 0.03% | 21.0% | 0.655 ± 0.052 |
| Arm A: mean of 8 draws | 0.640 ± 0.010% | 0.71 ± 0.01% | **17.2%** | 0.376 ± 0.014 |
| Arm C: 1 draw | 0.636 ± 0.006% | 0.69 ± 0.01% | 21.5% | 0.326 ± 0.008 |
| **Arm C: mean of 8 draws** | **0.520 ± 0.004%** | **0.57 ± 0.01%** | 17.3% | **0.239 ± 0.003** |

Unless noted, every difference discussed below is several times larger than the seed-to-seed standard deviation.

### What the three seeds show

1. **The Round 3 protocol, not residual learning, explains arm B's gain.** The single U-Net control matches arm B on test relative L2 (2.536% vs 2.521%) beats it on test MSE (0.862 vs 0.895 of 4R), and is slightly better on extrapolation. It needs no 4R pass. The original 4R recipe was simply under-trained: retraining the same backbone with 220,500 warmup-cosine updates and EMA gives a 14% lower test MSE.
2. **With a deterministic target, a single generative draw is worse than regression.** DDPM's single draw is worse than 4R on test (MSE ratio 1.33). Flow matching's single draw roughly ties 4R (1.09).
3. **Flow matching beats DDPM on relative L2, edge error and MSE, on both splits, with one draw or eight.** Gradient error is close, and DDPM's 8-draw mean is slightly better on it. Flow is also about 13% cheaper per draw. Its draws vary about 2.6 times less (pixel variance 3.7e-6 vs 9.4e-6 on test).
4. **On test, averaging draws only approaches regression.** Eight flow draws reach the lowest relative L2 and edge error (2.519%, 3.75%). But that relative L2 is within one seed sd of arm B, and the MSE stays above both deterministic U-Nets. The cost is about 60 times the inference time of arm B.
5. **On extrapolation, flow matching is the most accurate model.** One flow draw already beats every deterministic model on MSE (0.326 vs 0.342 for the best regression). The 8-draw mean cuts the MSE to 0.239 of 4R. This is the only setting in the project where a generative model clearly beats regression on field error.

## Generative MSE = conditional mean + sampling noise

For both generative arms, the MSE of a K-draw ensemble follows `MSE(K) = a + b / K`. The table fits it per seed on K = 1, 3, 8 and gives mean ± sd over the three seeds.

| Arm, split | Fitted `a` (K → ∞) | Arm B MSE | Single U-Net MSE | Fitted `b` | Measured pixel sample variance (K = 8) |
|---|---:|---:|---:|---:|---:|
| A (DDPM), test | 2.03e-5 ± 0.9e-7 | 2.01e-5 | 1.94e-5 | 1.04e-5 | 9.4e-6 |
| C (flow), test | 2.09e-5 ± 3.3e-7 | 2.01e-5 | 1.94e-5 | 4.2e-6 | 3.7e-6 |
| A (DDPM), extrapolation | 6.90e-7 ± 2.0e-8 | 7.11e-7 | 6.92e-7 | 5.3e-7 | 6.5e-7 |
| C (flow), extrapolation | **4.63e-7** ± 3.0e-9 | 7.11e-7 | 6.92e-7 | 1.7e-7 | 2.0e-7 |

- **The slope `b` is the sampling noise.** In every row, `b` matches the measured variance between draws.
- **On test, both generative models have the regression answer as their mean.** Their limit `a` is equal to or slightly above the deterministic U-Nets, so every draw adds independent noise of variance `b` on top of the regression answer. Each design has a single correct field, so this noise can only increase single-draw error.
- **On extrapolation, flow differs.** Its conditional mean (`a` = 4.63e-7) is about 35% below both deterministic U-Nets. Its sampling noise is also small enough that one draw already beats them. DDPM's limit equals regression here too.

We do not have a mechanism for the flow result, which appears only under distribution shift. A plausible explanation is that the time-conditioned velocity field acts as a different inductive bias on the residual. Testing that would require ablations we have not run.

## Sampler ablations (arm A, seed 6180)

| Variant | Test rel. L2, 1 draw / 8 draws | Extrap. rel. L2, 1 draw / 8 draws | Time per draw |
|---|---:|---:|---:|
| DDIM-20, validated (main) | 3.304% / 2.633% | 0.856% / 0.647% | 153 ms |
| DDIM-20, noise estimate recomputed after clipping | 3.305% / 2.633% | 0.856% / 0.647% | 151 ms |
| DDIM-100 | 3.339% / 2.638% | 0.866% / 0.646% | 715 ms |

- **Recomputing the noise estimate after clipping changes nothing.** The changes are at most 0.001 percentage points ([validation audit](../../docs/validation-audit-20261129.md), item 5), so that detail does not affect the results.
- **DDIM-100 is slightly worse and 4.7 times slower.** This agrees with validation, which already preferred DDIM-20 over DDIM-50 for every DDPM and flow seed.

## Training and selection

| Arm | Selected epoch (seeds 6180 / 6181 / 6182) | Validation MSE, selected (3-seed mean) | Training jobs | Training time |
|---|---|---:|---|---|
| B: residual U-Net | 21 / 17 / 19 | 2.71e-5 | 12238743, 12265478, 12265482 | 3.6 h each |
| Single U-Net control | 147 / 158 / 152 | 2.64e-5 | 12265696, 12308429, 12308432 | 3.6 h each |
| A: residual DDPM (DDIM-20) | 420 / 480 / 460 | 3.73e-5 | 12238742, 12265602, 12265603 | 3.4 h each |
| C: residual flow (Euler-20) | 500 / 380 / 340 | 3.17e-5 | 12265699, 12308435, 12308438 | 3.3 h each |

4R's validation MSE is 2.917e-5. All runs finished their 220,500 updates on a single V100-SXM2-32GB. For the generative arms, the "Validation MSE" column is the mean of three single draws on full validation at the chosen step count.

- **Both deterministic arms overfit.** Arm B's validation field MSE is lowest at about epoch 20 and then rises, while training loss keeps falling. The single U-Net, which has the full field to learn rather than a small correction, peaks around epoch 150.
- **The generative arms select late.** DDPM selects late in every seed. Flow seed 6180 selected the last epoch, but seeds 6181 and 6182 peaked at epochs 380 and 340, so flow is not systematically under-trained.

**Code versions.**
- Seed-6180 arms A and B, and the A/B seeds 6181/6182, were trained from commit ce11df7. The seed runs used [run_seed.sbatch](run_seed.sbatch), a thin wrapper around the unchanged `train.py`.
- Flow, the single U-Net control, all follow-up evaluations and both ablations ran from commit b304be0. That commit adds the new arms and evaluation options without changing the A/B training path.
- Each `metrics.json` records the SHA-256 of every source file it used.

## Checks

- **Base reproduction.** Job 12238685, on a P100 like the original 4R run, regenerated `u_4R` for all designs. It reproduced the published 4R test and extrapolation relative L2 to within 3e-11 and 1.3e-10 ([base-4r-predictions.json](base-4r-predictions.json)).
- **Train/validation residual size.** The RMS of the 4R residual is 0.00485 on train and 0.00540 on validation, so training on in-sample 4R residuals is reasonable.
- **Zero residual.** With `r = 0`, every evaluation reproduces 4R exactly (maximum per-design metric gap 0).
- **Integrity.**
  - `evaluate.py` checked the checkpoint hashes against `validation.json` and the base-prediction hash against the training config.
  - Every training and evaluation job in [accounting.txt](accounting.txt) completed with exit code 0.

## Limitations

- **The sampler ablations** use arm A, seed 6180 only.
- **The extrapolation gains are on a tiny base error.** The 4R error there is already 1.15%, and the flow advantage appears only on this split. We have not explained it.
- **Timing excludes the 4R forward pass** for the residual arms. 4R took 10 ms per design on a P100 in job 11604740, so arms A, B and C need one 4R pass per new design. The single U-Net control does not.
- **Not tried:** a wider single U-Net (`RESIDUAL_BASE_WIDTH=52`, matching 4R plus arm B in parameters), early stopping or regularization tuned for the deterministic arms, and a flow model without the 4R base.

## Figures

Rebuild both figures from the committed metrics with `python results/round4/make_figures.py`. Round 4 points are means over the three training seeds.

- [figures/ensemble_mse_vs_inverse_k.png](figures/ensemble_mse_vs_inverse_k.png): K-draw MSE against 1/K for arms A and C, with the `a + b/K` fits, arm B and 4R. One panel each for test and extrapolation.
- [figures/accuracy_vs_cost.png](figures/accuracy_vs_cost.png): test relative L2 against time per prediction for every reported model. Hardware differs between points, as noted on the figure.

## Files

- `summary.csv` and `summarize.py`: one row per arm, split, training seed and report (single draw or K-draw ensemble), including the two ablations.
- `base-4r-predictions.json`: the base reproduction check and residual statistics. The 642 MB HDF5 of predictions stays on Explorer at `/scratch/lyu.haor/round4/`.
- `{diffusion,regression,flow,single}-seed{6180,6181,6182}/`: `config.json`, `history.jsonl`, `validation.json` and `complete.json`. Checkpoints are not in Git; they stay on Explorer at `/scratch/lyu.haor/round4/`.
- Later controls, added after the headline tables: `flow-direct-seed{6180,6181,6182}/` (flow matching on the field without the 4R base), `single-symmetric-seed{6180,6181,6182}/` (single U-Net with the mirror symmetry built in) and the data-efficiency runs `single-f{0.1,0.25,0.5}-seed*/` and `single-symmetric-f0.5-seed6180/` (fixed nested subsets of the training designs, same 220,500 updates). Their evaluations follow the naming below. They are summarized in the top-level README and the [poster](../../poster/), not in `summary.csv`.
- `eval-{arm}-{split}[-seed{N}][-recompute-eps|-steps100]/`: `metrics.json`, with per-design records in `per_design.json`. Seed 6180 has no seed suffix.
- `accounting.txt`, `gpu-*.txt`, `logs/`: Slurm accounting, `nvidia-smi` output and job logs. Seed-run logs are `logs/r4-seed-*.log`.
- `run_seed.sbatch`: the wrapper used for the A/B seed 6181/6182 training jobs.
