# Round 5: DeepONet under the Round 4 training protocol

## Why

The plain DeepONet of Experiment 2 is the only operator-learning model in the comparison, and it was never trained on equal terms with the U-Nets:

| | Experiment 2 DeepONet ([11638570](../results/deeponet_plateau/11638570/)) | Round 4 single U-Net |
|---|---|---|
| Parameters | 67,074 | 5,602,322 |
| Network | branch and trunk MLPs, 2 hidden layers of width 128, rank 64 | four-level U-Net with attention |
| Training | constant LR 1e-3, no EMA, 1,024 sampled pixels per design | warmup + cosine, EMA 0.999, every pixel |
| GPU training time | 27 minutes (to a validation plateau) | about 3.3 V100 hours (220,500 updates) |
| Test / extrapolation relative L2 | 5.76% / 4.75% | 2.54% / 0.69% |
| Test edge / gradient relative L2 | 10.1% / 50.8% | 3.9% / 36.4% |

Round 4 showed that the training protocol alone, not residual learning, explains the U-Net's gain over 4R. This round asks the same question for DeepONet: how good is it with the same protocol and a comparable budget, and which architectural changes matter?

The DeepONet trunk takes physical coordinates (y/h, z/h); the U-Net sees only pixel indices, although the y grid stretches with w/h. Its weakness is also clear: a smooth MLP trunk struggles with the field singularity at the trace corners and with the jump of E_z across the dielectric interface, which is where the edge and gradient errors come from.

## Protocol (shared with Round 4)

- 220,500 AdamW updates (500 epochs, batch 16, all 7,048 training designs). Warmup + cosine LR (5 warmup epochs, peak 1e-3, floor 1e-6), weight decay 0, gradient clipping at 1, EMA 0.999, float32.
- Masked MSE on the channel-standardized field over **every** valid pixel of the 64 × 128 grid. The channel mean and standard deviation are fitted on valid training pixels only.
- Prediction: de-standardize, clip to [-1, 1], zero masked pixels (as for 4R).
- Selection: the EMA checkpoint with the lowest global masked field MSE on all 881 validation designs, checked after every epoch. `train.py` never loads test targets.
- Held-out scoring uses the original metric functions (`experiments/pca_gp/metric_utils.py`) through the Round 2 loader, so numbers are comparable with every earlier table.

## Screening configurations (seed 6180)

| Config | Trunk input | Network | Width × depth, rank | Parameters | Question |
|---|---|---|---|---:|---|
| `plain-small` | (y, z)/8 | MLP | 128 × 2, 64 | 67,074 | Protocol only: the Experiment 2 network, retrained |
| `plain` | (y, z)/8 | MLP | 256 × 4, 128 | 528,386 | Capacity |
| `fourier` | (y, z)/8 + 128 Gaussian Fourier pairs, scale 2 | MLP | 256 × 4, 128 | 593,922 | Spectral bias (scale 2 was the validation choice in job 11603443) |
| `geometry` | 11 trace-relative features | MLP | 256 × 4, 128 | 530,690 | Edge singularity and dielectric interface |
| `geometry-modified` | as `geometry` | Modified DeepONet (Wang, Wang & Perdikaris 2022) | 256 × 4, 128 | 535,042 | Branch/trunk gating |
| `geometry-large` | as `geometry` | MLP | 512 × 6, 256 | 3,160,578 | Capacity near the U-Net's size |
| `pod` | fixed POD modes of training fields | branch MLP only | 256 × 4, 128 modes | 264,448 | POD-DeepONet (Lu et al. 2022); the neural version of PCA + GP |

**Geometry features.** From the four design inputs the code recovers the trace half-width w/(2h) and top height 1 + t/h (the substrate top is z/h = 1). For every pixel it computes: y and z; the signed horizontal distance to the nearest trace edge; heights above the substrate top and the trace top; an above-substrate indicator, so that the trunk can represent the E_z jump at the dielectric interface; the log distance to the nearest trace corner and the direction to it; y times the indicator; and the under-trace part of the edge distance. Nothing is learned or fitted from data.

**Modified DeepONet.** Two encoders, U from the design and V from the trunk features, gate every hidden layer of both sub-networks: H ← (1 − Z) ⊙ U + Z ⊙ V. As in the paper it uses tanh, and the branch is evaluated per pixel.

**POD-DeepONet.** The trunk is replaced by the leading 128 POD modes per channel of the standardized training fields, computed exactly via the Gram matrix of the training designs. The branch predicts the scaled coefficients. Unlike the coordinate trunks, this model is tied to the 64 × 128 pixel grid.

## Stages

1. **Screen.** Train the seven configurations at seed 6180.
2. **Freeze the choice.** `choose.py` ranks completed runs by validation masked MSE (ties go to fewer parameters) and writes `choice.json`. This happens before any held-out evaluation and cannot be rerun over an existing choice.
3. **Confirm.** Train the chosen configuration at seeds 6181 and 6182, then evaluate all three seeds on `test` and `test_extrap`.
4. **Ablation table.** After the choice is frozen, the other screening runs are also evaluated on both held-out splits, so the report can show what each change contributes. These scores do not change the choice.

The comparison of interest is the chosen DeepONet against the Round 4 single U-Net (2.54% test, 0.69% extrapolation over three seeds), on relative L2, edge and gradient error, and batch-one latency.

## Run on Explorer

From this directory, with `MICROSTRIP_PYTHON` set to a CUDA environment and `DEEPONET_ROOT` to an output folder on scratch:

```sh
sbatch run.sbatch train geometry                                # one screening run
sbatch --time=00:20:00 run.sbatch choose                        # after all seven finish
DEEPONET_SEED=6181 sbatch run.sbatch train <chosen>             # confirmation seeds
sbatch --time=00:30:00 run.sbatch evaluate <chosen> test        # held-out scoring
```

Outputs go to `$DEEPONET_ROOT/<config>-seed<seed>/` (config, history, `best.pt`, `last.pt`, `validation.json`, `complete.json`) and `$DEEPONET_ROOT/eval-<config>-<split>[-seed<seed>]/` (`metrics.json`, `per_design.json`, `examples.npz`). `DEEPONET_RESUME=1` continues a run that hit its time budget. The cap is cumulative across resumes (default 7 hours), so set `DEEPONET_MAX_HOURS` above the time already spent, for example `DEEPONET_RESUME=1 DEEPONET_MAX_HOURS=8`.

**Screening status.** In the first screen (jobs 12352131–12352142), `geometry-large` reached the 7-hour cap at epoch 491 of 500, and `choose.py` correctly refused to choose. The run is resumed for its last nine epochs before the choice is made.

## Round 5b: overfit first, then regularize

**What the first screen showed.** Every configuration with 0.5 M parameters or more overfits. The best validation epoch is 89–253 of 500. After it, the training loss keeps falling while validation MSE rises by 16–94% by epoch 500. Selection on validation acts as early stopping. The largest model overfits most, yet it has the best validation MSE (2.571e-5, below the U-Net's 2.663e-5). The small Experiment 2 network did the opposite: it was still improving at epoch 500. Experiment 2 reached its plateau only after 1,145 constant-LR epochs, so this network likely needs more updates, and possibly no 1/√rank output scale.

**Plan.** We follow the recipe of first showing that the model can overfit, then regularizing it back.

1. **Capacity ladder.** A plain-coordinate DeepONet at four sizes: small (128 × 4, rank 64), medium (256 × 4, 128), large (512 × 6, 256) and extra large (1024 × 4, 256). Every epoch now also scores 881 fixed training designs (`train_panel_mse`) in the same field units as validation, so the generalization gap is measured directly rather than inferred from the training loss.
2. **Regularize the large rung**, one change at a time:

| Config | Change from `5b-ladder-l` | Rationale |
|---|---|---|
| `5b-wd1e-3`, `5b-wd1e-2` | AdamW weight decay 1e-3 or 1e-2 (was 0) | standard capacity control |
| `5b-dropout` | dropout 0.1 after every branch hidden layer | the branch sees only 7,048 four-dimensional inputs, while the trunk sees millions of pixels, so the branch is where memorization can happen |
| `5b-short` | 150-epoch cosine horizon instead of 500 | the best epochs fall at 89–253 |
| `5b-symmetric` | mirror symmetry built in: in field units, E_y(−y) = −E_y(y) and E_z(−y) = E_z(y) | the trace is centred and the y grid is mirror-symmetric, so this halves the function space without new data. `train.py` records how far the training fields deviate from this symmetry (`training_field_mirror_residual`) and refuses to run if the y grids are not symmetric |

3. **Diagnostic.** `5b-small-unscaled` is `plain-small` without the 1/√rank output scale, trained on every pixel like the first screen.

**Sampled pixels.** To fit the large rungs in a job, every Round 5b ladder and regularization run computes the training loss on 2,048 of the 8,192 pixels per design and step, sampled uniformly with replacement, as Experiment 2 did with 1,024. Masked samples carry zero weight. Validation and the training panel always use every pixel. Comparing `5b-ladder-m` with the first screen's `plain` (identical network, every pixel) measures the effect of this sampling.

**Selection.** `choose.py --screen round5b` (or `sbatch run.sbatch choose round5b`) ranks the Round 5b runs by validation MSE and writes `choice-round5b.json`. Combinations of the helpful regularizers, and the confirmation seeds, follow from that ranking.

## Round 5c: confirmation and data efficiency

**First Round 5b results.** The training panel confirms the overfitting directly: by epoch 500 the large rung's validation MSE is 3.7 times its training-panel MSE. However, no regularizer improved the best validation MSE by more than a few percent (2.74–2.83e-5 for every large-rung variant). The medium rung matches the large one. Every model family, including the U-Net, stops near 2.6–2.8e-5. Separately, the training fields are not exactly mirror-symmetric, although the geometry is: about 2.2% of each channel's norm breaks the symmetry, comparable to the models' 2.9% relative error. One hypothesis is that the data carry an error floor that no model can learn away.

**Confirmation (A).** `check_choice.py` takes the two frozen screen choices and names the one with the lower validation MSE as the overall DeepONet. The confirmation runs depend on it (`sbatch run.sbatch check CONFIG`). If the frozen choices do not support the configuration, the check fails and the dependent jobs never start. The chosen configuration is trained at seeds 6181 and 6182, and all three seeds are scored on both held-out splits.

**Data efficiency (C).** If the error floor comes from the data rather than the models, the error should flatten as training data grows. The chosen DeepONet and the Round 4 single U-Net are therefore retrained on fixed nested subsets of 25% and 50% of the training designs (`DEEPONET_FRACTION`, or `RESIDUAL_FRACTION` in Round 4). Every run keeps the full-data update budget of 220,500 updates, so a smaller subset gets proportionally more epochs. Validation runs every round(1 / fraction) epochs, giving every run the same number of validation checks. Normalization statistics come from the subset only. The subsets come from one fixed permutation (seed 2026), so the 25% subset lies inside the 50% subset.

## Symmetry analysis: is there a data floor?

The geometry is mirror-symmetric, so the exact field has E_y odd and E_z even in y. The stored fields break this symmetry by about 2.2% of each channel's norm. Every DeepONet variant and the U-Net reach 2.7–2.9% test relative L2. Two further observations point to a floor in the data: cutting the training set to 10% raises the U-Net's test error by only 15%, and the built-in symmetric DeepONet has the lowest extrapolation error of all DeepONets.

`symmetry.py` tests this hypothesis without training anything. It splits every field into its mirror-symmetric and antisymmetric parts and reports the following for each split:

- **How large the antisymmetric part is.** The symmetrized truth, scored against the truth with the original metrics, gives the exact error of the best possible mirror-symmetric predictor. That is a lower bound for `5b-symmetric`.
- **How each model's error divides** between the two parts.
- **How much of the truth's antisymmetric part each model predicts.** A value near 0 means the asymmetry cannot be learned from the four design inputs. A value near 1 means it is systematic.
- **The score of each model's symmetrized prediction.** This is a free test-time projection.
- **The rank correlation across designs** between model error and data asymmetry.

It reads only completed runs, with the same checks as `evaluate.py`, and writes one JSON file. `symmetry.sbatch` runs it on CPU for the three `geometry-large` seeds, `5b-ladder-l`, `5b-symmetric`, `plain`, `pod` and the three Round 4 single U-Net seeds.

## Tests

```sh
python -m unittest test_deeponet.py test_symmetry.py -v
```

The tests run on CPU with a synthetic fixture. They check that the input scaling inverts correctly, that the coordinate grid matches the field layout, that the geometry features locate the trace edges, corners and substrate, that POD modes are orthonormal, and that every configuration trains, validates and evaluates end to end. They also check that smoke runs are rejected for reporting and selection, that resume works, and that training cannot read test targets.

## References

- Lu, Jin, Pang, Zhang & Karniadakis. Learning nonlinear operators via DeepONet. *Nature Machine Intelligence*, 2021.
- Lu, Meng, Cai, Mao, Goswami, Zhang & Karniadakis. A comprehensive and fair comparison of two neural operators (with practical extensions) based on FAIR data. *CMAME*, 2022 (POD-DeepONet).
- Wang, Wang & Perdikaris. Improved architectures and training algorithms for deep operator networks. *Journal of Scientific Computing*, 2022 (modified DeepONet).
