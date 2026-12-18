# Round 4: residual learning on top of the frozen 4R U-Net

Status: **run on Explorer; results in [results/round4/](../results/round4/).** The design and its motivation are in [docs/residual-4r-plan.md](../docs/residual-4r-plan.md).

Arms A, B and C learn the residual `r = u − u_4R` of the best regression model, the deterministic U-Net from [job 11604740](../results/unet_regression/11604740/), which is used frozen. Arms A and B are summarized here; arm C and the controls are described under follow-up arms.

| | Arm A: `--arm diffusion` | Arm B: `--arm regression` |
|---|---|---|
| Network | `ConditionalUNet(residual=True, base=36)` from `experiments/remaining/models.py`, unchanged. Input: 2 residual planes plus 2 standardized 4R planes. | same |
| Input planes | noisy standardized residual at a random timestep t | zeros, with t = 0 |
| Objective | masked epsilon MSE, 1,000 linear steps | masked MSE on the standardized residual |
| Output | `u_4R + r`, clipped to [-1, 1], with masked pixels set to 0 | same |

**Shared protocol (Round 3):** AdamW with peak LR 1e-4, warmup + cosine down to 1e-6, 220,500 updates (500 epochs), batch 16, FP32, EMA 0.999, gradient clip 1, seed 6180. Normalization statistics come from valid training pixels only. The best EMA checkpoint is selected by generated-field MSE on validation: Arm A on the fixed 128-design panel with DDIM-50 every 20 epochs, Arm B on all validation designs every epoch. Arm A then picks DDIM-20 or DDIM-50 on full validation. Test splits are never loaded during training.

### Follow-up arms and ablations (added 2026-11-30)

| Option | What it tests |
|---|---|
| `--arm flow` (arm C) | Residual flow matching (rectified flow) with the same network, condition and protocol as arm A. It interpolates linearly `x_t = (1 − t)·noise + t·r` with t ~ U(0, 1), predicts the velocity `r − noise`, and samples with Euler steps. The step count (20 or 50) is chosen on validation. This checks whether the arm A result is specific to DDPM. |
| `--arm flow-direct` | Control for arm C, added 2026-12-02. It uses the same network, flow objective, sampler and protocol, but trains on the standardized field with zero condition planes. The 4R base is never seen. Arm C is much better than regression on extrapolation; this control tests whether that comes from flow matching itself or from building on 4R. |
| `--arm single` | A single position U-Net trained the 4R way (zero field planes, t = 0, the 4R backbone), with no base model, under the same 220,500-update cosine protocol. It separates "residual learning helps" from "this training protocol helps". With `RESIDUAL_BASE_WIDTH=52` in `run.sbatch` it roughly matches the combined parameter count of 4R plus arm B. With `RESIDUAL_FRACTION=0.25` (or 0.5) it trains on a fixed nested subset of the training designs with the same update budget, for the data-efficiency comparison in [Round 5c](../experiments-round-5/README.md#round-5c-confirmation-and-data-efficiency). |
| `--arm single-symmetric` | The `single` control with the mirror symmetry built in. The field-unit output is symmetrized (E_y odd, E_z even in y; the y grid and mask are mirror-symmetric) before the loss and at prediction. It tests whether the symmetry that improved DeepONet extrapolation in Round 5 also helps the best model (see the [symmetry analysis](../experiments-round-5/README.md#symmetry-analysis-is-there-a-data-floor)). |
| `evaluate.py --sampler recompute-eps` | Arm A, sampler only: re-derive the noise estimate from the clipped clean field at every DDIM step. |
| `evaluate.py --steps N` | Generative arms: evaluate with N sampler steps (for example DDIM-100) instead of the validated count. The run is recorded as an ablation. |

Generative arms (`diffusion`, `flow`, `flow-direct`) are evaluated with K = 8 draws and nested ensembles. Deterministic arms (`regression`, `single`, `single-symmetric`) give one prediction.

**Reused unchanged:** Round 2 `FieldData`, `validation_rows`, keyed `initial_noise` and `masked_epsilon_objective`; the Round 3 `Schedule`; the legacy `ConditionalUNet`, `schedule` and `ddim_update`; and `experiments/pca_gp/metric_utils.py`. No frozen file is modified.

## Files

- `common.py`: data wrapper adding `u_4R`, the residual transform and its no-base counterpart, the DDIM and flow samplers, deterministic prediction and field scoring.
- `base_predictions.py`: writes `u_4R` for all 9,789 designs to HDF5. It reproduces the published 4R test and extrapolation relative L2 to within 1e-4 and stops if it cannot.
- `train.py`: trains any arm, with per-epoch recovery via `--resume`.
- `evaluate.py`: scores one held-out split for the selected checkpoint, the frozen 4R base, and a zero residual (which must equal 4R). For generative arms it scores K = 8 draws, nested 1/3/8-draw ensembles, and unbiased per-pixel sample variance.
- `run.sbatch`: Slurm wrapper for all stages.
- `test_residual.py`: CPU tests and smoke runs of all five arms and both ablation options on a synthetic fixture.
- `reproduce.sh`: one-command Slurm chain for the headline result (arm B).

## Run on Explorer

From this directory, with a CUDA environment and an output root on scratch:

```sh
export MICROSTRIP_PYTHON=/path/to/env/bin/python RESIDUAL_ROOT=/scratch/$USER/round4
sbatch --time=00:30:00 run.sbatch base                    # u_4R for all designs, plus the 4R reproduction check
sbatch run.sbatch train diffusion                         # Arm A, about 3.5 h on a V100
sbatch run.sbatch train regression                        # Arm B
sbatch --time=02:00:00 run.sbatch evaluate diffusion test
sbatch --time=02:00:00 run.sbatch evaluate diffusion test_extrap
sbatch --time=00:30:00 run.sbatch evaluate regression test
sbatch --time=00:30:00 run.sbatch evaluate regression test_extrap
```

The dataset defaults to the post-2026-11-25 location `/courses/CS6180.202710/shared/final_proj_emfield/em2d_task.h5`. Override it with `MICROSTRIP_DATA`. To resume an interrupted training job, submit the same command with `RESIDUAL_RESUME=1` exported. Training resumes at the next full epoch.

## Local tests

```sh
PYTHONDONTWRITEBYTECODE=1 python -m unittest -v test_residual
```
