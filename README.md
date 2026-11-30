# Microstrip Field Diffusion

CS 6180 final project comparing regression with conditional diffusion for microstrip electric-field prediction.

Given four design parameters, each model predicts a two-channel, peak-normalized field on a 64 × 128 grid. The experiments use the fixed course dataset of 9,789 designs and measure field accuracy, trace-edge detail, spatial gradients, and compute cost.

## Results

All five schedules in the [Round 3 learning-rate screen](results/round3/11802771/) completed 220,500 updates. Warmup + cosine had the lowest screening validation MSE (5.747883e-5, with 4.874% relative L2) and was selected for comparison with constant in the frozen confirmation plan. The table below reports mean per-design relative L2 over valid pixels on the held-out splits. Diffusion entries average single-draw errors for seeds 6180–6182. Three-draw ensembles and their extra cost are reported separately.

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
| Round 4, arm B | Residual U-Net on frozen 4R | **2.51%** | 0.70% | [round4](results/round4/) |
| Round 4, arm A | Residual DDPM on frozen 4R, DDIM-20 (one draw; mean of 8 draws) | 3.30% (2.63%) | 0.86% (**0.65%**) | [round4](results/round4/) |

**Round 4 (residual learning on top of 4R).** A deterministic U-Net trained on the 4R residual is the most accurate single-pass model so far: 2.51% test error, against 2.87% for 4R. The same network trained as a residual DDPM is worse than 4R with one draw (3.30%), and needs eight draws to come close (2.63%), at about 170 times the cost. Its K-draw MSE fits `a + b/K`. The limit `a` equals the residual U-Net's MSE, and `b` equals the measured variance between draws. The diffusion model's mean is the regression answer, and every draw adds independent noise. See [results/round4](results/round4/). These are single-seed results.

Among the earlier results (Experiments 1–6), the deterministic U-Net has the lowest overall field and edge errors. The plain DeepONet continuation reduced its original test error from 17.75% to 5.76%, showing that the original 100-epoch cutoff understated its performance. Against its matched diffusion control on the same P100, it needs about 10 ms per prediction versus 586 ms per diffusion draw. Averaging three diffusion draws improves accuracy but adds cost and does not close the field-error gap. Residual diffusion's three-draw average slightly improves extrapolation gradient error; the complete reports retain this tradeoff.

These are single-training-seed, budgeted results. The paired diffusion model reached its two-hour training limit, while 4R stopped early. The comparison does not establish that longer or differently tuned diffusion training cannot improve performance. PCA/GP timing used a CPU; the original diffusion runs used a V100. Only the 4R pair provides a comparison with the same backbone, position inputs, initial weights, and GPU.

## Quick start

**Data.** The single input file is the course dataset `em2d_task.h5`, which holds 9,789 designs and the fixed splits (628,631,589 bytes; SHA-256 `7670297247077ee223a572b724e45236a6970a1f38da02f9a96e074ca0215af2`). On Explorer it is at `/courses/CS6180.202710/shared/final_proj_emfield/em2d_task.h5`. A copy is attached to this repository's [data-v1 release](https://github.com/matcha-programming/cs6180-microstrip-diffusion/releases/tag/data-v1). See [Dataset and cluster setup](docs/data-and-hpc.md).

**Install.** Use Python 3.11:

```sh
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

**Headline result, one command.** This trains and evaluates Round 4 arm B (residual U-Net on frozen 4R, 2.51% test error) on Explorer. It submits a dependent Slurm chain: base predictions, then training (about 3.5 V100 hours), then test and extrapolation evaluation:

```sh
cd experiments-round-4 && MICROSTRIP_PYTHON=$(which python) RESIDUAL_ROOT=/scratch/$USER/round4 ./reproduce.sh
```

The scores are written to `$RESIDUAL_ROOT/eval-regression-test/metrics.json`. The committed copy is [results/round4/eval-regression-test/metrics.json](results/round4/eval-regression-test/metrics.json).

**Figures without a GPU.** These are rebuilt from the committed metrics:

```sh
python results/round4/make_figures.py
```

**Where each number comes from.** Every row of the results table links to a results folder. Each folder's `metrics.json` holds the reported mean, and its README gives the job ID, hardware, selected checkpoint and source hashes. Round 4 numbers come from `results/round4/eval-*/metrics.json`, and the K-draw fit comes from [make_figures.py](results/round4/make_figures.py).

## Reports and artifacts

- [Round 4: residual U-Net and residual DDPM on top of 4R, with figures](results/round4/)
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
