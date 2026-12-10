# Microstrip Field Diffusion

CS 6180 final project comparing regression with conditional diffusion for microstrip electric-field prediction.

Given four design parameters, each model predicts a two-channel, peak-normalized field on a 64 × 128 grid. The experiments use the fixed course dataset of 9,789 designs and measure field accuracy, trace-edge detail, spatial gradients, and compute cost.

## Results

All five schedules in the [Round 3 learning-rate screen](results/round3/11802771/) completed 220,500 updates. Warmup + cosine had the lowest screening validation MSE (5.747883e-5, with 4.874% relative L2) and was selected for comparison with constant in the frozen confirmation plan. Over three training seeds, `choose.py confirm` [kept warmup + cosine with DDIM-20](results/round3/final-12311626/), but its validation MSE is only about 1% below constant, less than the seed-to-seed spread. The table below reports mean per-design relative L2 over valid pixels on the held-out splits. Diffusion entries average single-draw errors for seeds 6180–6182. Three-draw ensembles and their extra cost are reported separately.

| Experiment | Model | Test error | Extrapolation error | Results |
|---|---|---:|---:|---|
| 1 | Staff PCA-32 + Gaussian process | 3.67% | 2.51% | [11601747](results/pca_gp/11601747/) |
| 2, original | Plain DeepONet (100-epoch run) | 17.75% | 18.39% | [11597463](results/deeponet_plain/11597463/) |
| 2, continuation | Plain DeepONet to validation plateau | 5.76% | 4.75% | [11638570](results/deeponet_plateau/11638570/) |
| 3 | Fourier DeepONet | 4.93% | 3.81% | [11603443](results/remaining/11603443/) |
| 4–5 | Direct DDPM, DDIM-20 | 6.32% | 4.48% | [11603443](results/remaining/11603443/) |
| 4R | Deterministic U-Net | 2.87% | 1.15% | [11604740](results/unet_regression/11604740/) |
| 4, matched to 4R | Position-conditioned DDPM, DDIM-50 | 7.56% | 5.81% | [11604740](results/unet_regression/11604740/) |
| 6 | Residual DDPM, DDIM-50 | 7.99% | 6.50% | [11603443](results/remaining/11603443/) |
| Round 3, confirmed | Direct DDPM, warmup + cosine, DDIM-20 (single-draw average; 3-draw ensemble; 3 seeds) | 4.83% (4.15%) | 2.54% (2.19%) | [12311626](results/round3/final-12311626/) |
| Round 4, arm B | Residual U-Net on frozen 4R (3 seeds) | **2.52%** | 0.71% | [round4](results/round4/) |
| Round 4, control | Single U-Net, Round 3 training protocol, no base (3 seeds) | 2.54% | 0.69% | [round4](results/round4/) |
| Round 4, arm A | Residual DDPM on frozen 4R, DDIM-20 (one draw; mean of 8 draws; 3 seeds) | 3.28% (2.62%) | 0.83% (0.64%) | [round4](results/round4/) |
| Round 4, arm C | Residual flow matching on frozen 4R, Euler-20 (one draw; mean of 8 draws; 3 seeds) | 2.87% (**2.52%**) | 0.64% (**0.52%**) | [round4](results/round4/) |
| Round 4, flow control | Flow matching on the field, no 4R base (one draw; mean of 8 draws; 3 seeds) | 3.61% (2.86%) | 1.14% (0.85%) | [round4](results/round4/) |
| Round 4, symmetric control | Single U-Net with mirror symmetry built in (3 seeds) | 2.55% | 0.65% | [round4](results/round4/) |
| Round 5, chosen | DeepONet, geometry trunk, 3.2M parameters (3 seeds) | 2.88% | 1.03% | [round5](results/round5/) |
| Round 5b | DeepONet, plain trunk, 3.2M parameters (3 seeds) | 2.73% | 0.90% | [round5](results/round5/) |
| Round 5b | DeepONet, plain trunk, mirror symmetry built in (3 seeds) | 2.68% | 0.68% | [round5](results/round5/) |

**Round 4 (residual learning on top of 4R, three training seeds per arm).**

- **Best single-pass models.** A deterministic U-Net trained on the 4R residual (arm B, 2.52% test error) is among the most accurate single-pass models so far, against 2.87% for 4R.
- **The gain comes from the training protocol.** A single U-Net with 4R's architecture, retrained from scratch under the Round 3 protocol, matches arm B (2.54%) and has a lower test MSE, without needing 4R at all. So the gain over 4R comes from the longer warmup-cosine training with EMA, not from residual learning.
- **Generative arms on test.** On the same residual target, one DDPM draw is worse than 4R (3.28%). One flow-matching draw roughly ties it (2.87%). Averaging eight draws brings both close to the deterministic U-Nets, at about 60 times the cost.
- **Generative MSE = regression + sampling noise.** For both generative arms, the K-draw MSE fits `a + b/K`. On test, the limit `a` is the regression MSE and `b` is the measured variance between draws. Each draw adds independent noise to the regression answer.
- **The exception: flow on extrapolation.** Flow matching's conditional mean is about 35% better than regression in MSE, and one draw already beats every deterministic model (0.64% vs 0.69%).

See [results/round4](results/round4/).

**Round 5 (DeepONet under the Round 4 protocol) and the symmetry analysis.**

- **Under the same protocol, DeepONet nearly matches the U-Net.** DeepONets with 0.5M parameters or more reach 2.65–3.14% test error (most 2.7–2.9%), against 5.76% for the Experiment 2 network; that 67K network itself stays near 9% under the new protocol, because it underfits. The configuration chosen on validation MSE (geometry trunk, 3.2M) scores 2.88% / 1.03%.
- **Overfitting is real, but regularization does not help.** Larger DeepONets overfit (by epoch 500 the validation MSE is 3.7 times the training MSE), yet weight decay, dropout, a shorter schedule and more capacity all end within a few percent of each other on validation.
- **Built-in mirror symmetry helps extrapolation.** It cuts DeepONet's extrapolation error by 25% (0.90% → 0.68%) and the U-Net's by 5%, with little change on test. Trained on 50% of the data, the symmetric DeepONet matches the unconstrained one trained on all of it on extrapolation (0.91% vs 0.90%).
- **Part of the error is in the data.** The stored test fields break the mirror symmetry by 1.24% of their norm. The antisymmetric part of every model's error is about that large, no model predicts more than 6% of it, and per-design error tracks it (Spearman ρ = 0.96 for the U-Net).
- **The flow-matching extrapolation gain needs the 4R base.** Flow matching on the field alone extrapolates worse (0.85% with 8 draws) than the regression U-Net.

See [results/round5](results/round5/), [experiments-round-5](experiments-round-5/README.md) and the [poster](poster/).

Among the earlier results (Experiments 1–6), the deterministic U-Net has the lowest overall field and edge errors. The plain DeepONet continuation reduced its original test error from 17.75% to 5.76%, showing that the original 100-epoch cutoff understated its performance. Against its matched diffusion control on the same P100, it needs about 10 ms per prediction versus 586 ms per diffusion draw. Averaging three diffusion draws improves accuracy but adds cost and does not close the field-error gap. Residual diffusion's three-draw average slightly improves extrapolation gradient error; the complete reports retain this tradeoff.

These are single-training-seed, budgeted results. The paired diffusion model reached its two-hour training limit, while 4R stopped early. The comparison does not establish that longer or differently tuned diffusion training cannot improve performance. PCA/GP timing used a CPU; the original diffusion runs used a V100. Only the 4R pair provides a comparison with the same backbone, position inputs, initial weights, and GPU.

## Quick start

**Data.** The single input file is the course dataset `em2d_task.h5`, which holds 9,789 designs and the fixed splits (628,631,589 bytes; SHA-256 `7670297247077ee223a572b724e45236a6970a1f38da02f9a96e074ca0215af2`). On Explorer it is at `/courses/CS6180.202710/shared/final_proj_emfield/em2d_task.h5`. A copy is attached to this repository's [data-v1 release](https://github.com/matcha-programming/cs6180-microstrip-diffusion/releases/tag/data-v1). See [Dataset and cluster setup](docs/data-and-hpc.md).

**Install.** Use Python 3.11:

```sh
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

**Headline result, one command.** This trains and evaluates Round 4 arm B (residual U-Net on frozen 4R; 2.51% test error at seed 6180, 2.52% over three seeds) on Explorer. It submits a dependent Slurm chain: base predictions, then training (about 3.5 V100 hours), then test and extrapolation evaluation:

```sh
cd experiments-round-4 && MICROSTRIP_PYTHON=$(which python) RESIDUAL_ROOT=/scratch/$USER/round4 ./reproduce.sh
```

The scores are written to `$RESIDUAL_ROOT/eval-regression-test/metrics.json`. The committed copy is [results/round4/eval-regression-test/metrics.json](results/round4/eval-regression-test/metrics.json).

**Figures without a GPU.** These are rebuilt from the committed metrics:

```sh
python results/round4/make_figures.py
```

**Where each number comes from.** Every row of the results table links to a results folder. Each folder's `metrics.json` holds the reported mean, and its README gives the job ID, hardware, selected checkpoint and source hashes. Round 4 numbers come from `results/round4/eval-*/metrics.json`. They are collected per seed into [summary.csv](results/round4/summary.csv) by [summarize.py](results/round4/summarize.py), and the K-draw fits come from [make_figures.py](results/round4/make_figures.py).

## Reports and artifacts

- [Round 5: DeepONet screen, capacity ladder, regularization, data efficiency and symmetry analysis](results/round5/)
- [Round 4: residual U-Net, DDPM and flow matching on top of 4R, plus a single U-Net control, three seeds each, with figures](results/round4/)
- [Round 3: confirmed selection and held-out evaluation, three training seeds](results/round3/final-12311626/)
- [Round 3: confirmation runs at training seeds 6181/6182](results/round3/confirm-12143806/)
- [Round 3: completed schedule comparison and frozen confirmation plan](results/round3/11802771/)
- [Original Fourier, direct diffusion, DDIM, and residual experiments](results/remaining/11603443/)
- [4R and its matched diffusion control](results/unet_regression/11604740/)
- [PCA/GP and plain DeepONet comparison](results/pca_gp/11601747/)

Reports include per-design metrics, configurations, source hashes, learning curves, fixed field/error examples, edge zooms, sampler settings, sample variation, and selected checkpoints. Test and extrapolation results remain separate. Validation selects models and sampling steps; PCA, GP, and normalization fitting use training data only.

## Reproduction

- [Experiment 1: PCA-32 + GP](experiments/pca_gp/)
- [Experiment 2: plain DeepONet](experiments/deeponet_plain/) · [Continuation to a plateau](experiments/deeponet_plateau/)
- [Experiments 3–6: Fourier features and diffusion](experiments/remaining/)
- [Experiment 4R and matched DDPM](experiments/unet_regression/)
- [Round 4: residual learning on top of 4R](experiments-round-4/) ([results](results/round4/))

The course moved the shared dataset on 2026-11-25. It is now at `/courses/CS6180.202710/shared/final_proj_emfield/em2d_task.h5`, with the same file and the same SHA-256. The scripts above still name the old `final_proj/` path, so pass the new path with `--data`. See [Dataset and cluster setup](docs/data-and-hpc.md#dataset-location-changed-on-2026-11-25) for details.

## Documentation

- [Course project brief](reference/project-proposal.pdf) · [Text version](reference/project-proposal.txt)
- [Experiment plan](docs/project-plan.md)
- [Dataset and cluster setup](docs/data-and-hpc.md)
- [Validation pipeline audit (2026-11-29)](docs/validation-audit-20261129.md)
- [References and reading guide](reference/README.md)
- [Project context](docs/source-notes.md)
