# Round 5: DeepONet under the Round 4 training protocol

Code, design and motivation: [experiments-round-5/](../../experiments-round-5/README.md). Every DeepONet was trained with the Round 4 protocol (220,500 AdamW updates, warmup + cosine, EMA 0.999) on one V100-SXM2 per run, and its checkpoint was chosen on validation MSE only. Held-out splits were scored once per trained model, with the same metric code as every earlier round. Results were frozen on 2026-12-08 at 12:00.

## Selection

The choice was frozen before any held-out score was computed.

- [choice.json](choice.json): Round 5 screen, seed 6180. Chosen: `geometry-large` (validation MSE 2.571e-5).
- [choice-round5b.json](choice-round5b.json): Round 5b screen, seed 6180. Chosen: `5b-ladder-xl` (2.717e-5).
- [choice-overall.json](choice-overall.json): the lower of the two frozen choices, `geometry-large`. It was then trained at seeds 6181 and 6182.

`5b-ladder-l` and `5b-symmetric` were also trained at three seeds, to pair the symmetric model with its unconstrained counterpart seed by seed. Their held-out scores did not change the choice.

## All runs

Validation MSE and best epoch are for seed 6180. Held-out errors are means over the seeds scored; "edge" is the relative L2 within 3 pixels of the trace.

| Screen | Config | Parameters | Best epoch | Validation MSE | Seeds scored | Test rel. L2 | Test edge | Extrap. rel. L2 | Extrap. edge |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | `plain-small` | 67,074 | 500 | 1.094e-04 | 1 | 9.25% | 18.70% | 8.97% | 18.52% |
| 5 | `plain` | 528,386 | 135 | 2.792e-05 | 1 | 2.76% | 4.38% | 0.94% | 1.43% |
| 5 | `fourier` | 593,922 | 156 | 2.825e-05 | 1 | 2.71% | 4.16% | 0.96% | 1.25% |
| 5 | `geometry` | 530,690 | 185 | 3.131e-05 | 1 | 3.14% | 4.31% | 1.30% | 1.33% |
| 5 | `geometry-modified` | 535,042 | 204 | 2.848e-05 | 1 | 3.12% | 4.40% | 1.33% | 1.35% |
| 5 | `geometry-large` | 3,160,578 | 253 | 2.571e-05 | 3 | 2.88% | 4.15% | 1.03% | 1.10% |
| 5 | `pod` | 264,448 | 89 | 2.727e-05 | 1 | 2.71% | 4.18% | 0.86% | 1.09% |
| 5b | `5b-ladder-s` | 133,122 | 182 | 2.946e-05 | 1 | 3.06% | 5.27% | 1.40% | 2.66% |
| 5b | `5b-ladder-m` | 528,386 | 313 | 2.748e-05 | 1 | 2.76% | 4.32% | 0.75% | 1.10% |
| 5b | `5b-ladder-l` | 3,155,970 | 128 | 2.780e-05 | 3 | 2.73% | 4.29% | 0.90% | 1.32% |
| 5b | `5b-ladder-xl` | 7,355,394 | 155 | 2.717e-05 | 1 | 2.72% | 4.26% | 0.94% | 1.34% |
| 5b | `5b-wd1e-3` | 3,155,970 | 98 | 2.828e-05 | 1 | 2.77% | 4.32% | 0.94% | 1.33% |
| 5b | `5b-wd1e-2` | 3,155,970 | 197 | 2.738e-05 | 1 | 2.72% | 4.21% | 0.82% | 1.17% |
| 5b | `5b-dropout` | 3,155,970 | 285 | 2.788e-05 | 1 | 2.84% | 4.36% | 1.06% | 1.39% |
| 5b | `5b-short` | 3,155,970 | 99 | 2.815e-05 | 1 | 2.65% | 4.20% | 0.79% | 1.17% |
| 5b | `5b-symmetric` | 3,155,970 | 316 | 2.762e-05 | 3 | 2.68% | 4.18% | 0.68% | 0.93% |
| 5b | `5b-small-unscaled` | 67,074 | 500 | 1.091e-04 | 1 | 9.37% | 18.82% | 9.20% | 18.81% |

**Reading the table.**

- **Protocol and capacity.** The Experiment 2 network (`plain-small`, 67K) underfits under this protocol: its best epoch is the last one, and removing the 1/√rank output scale (`5b-small-unscaled`) does not help. Most networks with 0.5M parameters or more reach 2.65–2.88% on test (Round 4 U-Net: 2.54%); the two 0.5M geometry-trunk variants reach 3.1%.
- **Overfitting.** Every network with 0.5M parameters or more reaches its best validation epoch well before epoch 500. By epoch 500 the validation MSE of `5b-ladder-l` is 3.7 times its MSE on 881 fixed training designs (`train_panel_mse` in `history.jsonl`).
- **Regularization.** Weight decay, dropout and a shorter cosine schedule change the best validation MSE by only a few percent (2.74–2.83e-5), and so does going from 0.5M to 7.4M parameters.
- **Symmetry.** Building in the mirror symmetry lowers the extrapolation error from 0.90% to 0.68% over three paired seeds, and the edge error from 1.32% to 0.93%. Test error barely changes (2.73% → 2.68%).

Round 5b runs computed the training loss on 2,048 of the 8,192 pixels per design and step. Validation and the training panel always use every pixel.

## Data efficiency

Fixed nested subsets of the 7,048 training designs (one permutation, seed 2026); every run gets the same 220,500 updates. The U-Net counterpart is in [results/round4](../round4/) (`single-f*` and `single-symmetric-f0.5`).

| Model | Training designs | Seeds | Test rel. L2 | Extrap. rel. L2 |
|---|---:|---:|---:|---:|
| DeepONet, geometry trunk | 10% | 1 | 3.35% | 1.71% |
| DeepONet, geometry trunk | 25% | 1 | 3.15% | 1.40% |
| DeepONet, geometry trunk | 50% | 1 | 2.93% | 1.15% |
| DeepONet, geometry trunk | 100% | 3 | 2.88% | 1.03% |
| DeepONet, symmetric | 25% | 2 | 2.91% | 1.06% |
| DeepONet, symmetric | 50% | 2 | 2.80% | 0.91% |
| DeepONet, symmetric | 100% | 3 | 2.68% | 0.68% |

## Symmetry analysis

[symmetry.json](symmetry.json) is the output of `experiments-round-5/symmetry.py`, run on CPU (job 12452405) for the three `geometry-large` seeds, `5b-ladder-l`, `5b-symmetric`, `plain`, `pod` and the three Round 4 single U-Net seeds. For every split it reports the size of the antisymmetric part of the stored fields, how each model's error splits into symmetric and antisymmetric parts, how much of the antisymmetric part each model predicts, the score of each model's symmetrized prediction, and per-design values for rank correlations.

On test, the stored fields break the mirror symmetry by 1.24% of their norm (validation 1.30%, extrapolation 0.21%). No model predicts more than about 6% of that part, and the U-Net's per-design error has a Spearman correlation of 0.96 with it.

## Files

- `<config>-seed<N>/`: `config.json`, `history.jsonl` (per-epoch training loss, validation MSE and, from Round 5b on, `train_panel_mse`), `validation.json` and `complete.json`. Checkpoints are not in Git; they stay on Explorer at `/scratch/lyu.haor/round5/`.
- `eval-<config>-<split>[-seed<N>]/`: `metrics.json`, with per-design records in `per_design.json`. Seed 6180 has no seed suffix.
- `gpu-*.txt`: `nvidia-smi` output of each job.
