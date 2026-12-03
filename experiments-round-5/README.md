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

## Tests

```sh
python -m unittest test_deeponet.py -v
```

The tests run on CPU with a synthetic fixture. They check that the input scaling inverts correctly, that the coordinate grid matches the field layout, that the geometry features locate the trace edges, corners and substrate, that POD modes are orthonormal, and that every configuration trains, validates and evaluates end to end. They also check that smoke runs are rejected for reporting and selection, that resume works, and that training cannot read test targets.

## References

- Lu, Jin, Pang, Zhang & Karniadakis. Learning nonlinear operators via DeepONet. *Nature Machine Intelligence*, 2021.
- Lu, Meng, Cai, Mao, Goswami, Zhang & Karniadakis. A comprehensive and fair comparison of two neural operators (with practical extensions) based on FAIR data. *CMAME*, 2022 (POD-DeepONet).
- Wang, Wang & Perdikaris. Improved architectures and training algorithms for deep operator networks. *Journal of Scientific Computing*, 2022 (modified DeepONet).
