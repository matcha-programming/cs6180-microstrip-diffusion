# Round 3 confirmed held-out evaluation

The frozen [confirmation plan](../11802771/confirmation-plan.json) compared warmup + cosine and constant at training seeds 6180–6182. `choose.py confirm` verified all six checkpoint hashes and selected **warmup + cosine with DDIM-20**. The [selection record](confirmed/confirmed-selection.json) has SHA-256 `8b04206a…8164332`. The [per-seed manifests](confirmed/) were then evaluated once on `test` and `test_extrap`.

| Split | Report | Relative L2 (mean ± sd over 3 seeds) | Edge relative L2 | Gradient relative L2 | Masked MSE |
|---|---|---:|---:|---:|---:|
| test | Single draw (sampling seed 6180) | 4.81% ± 0.19 | 6.35% | 42.0% | 6.16e-5 |
| test | Single-draw average, 3 draws | 4.83% ± 0.20 | 6.48% | 42.4% | 5.73e-5 |
| test | Ensemble of 3 draws | **4.15% ± 0.15** | 5.61% | 37.8% | 4.17e-5 |
| test_extrap | Single draw (sampling seed 6180) | 2.51% ± 0.22 | 2.58% | 18.9% | 1.33e-5 |
| test_extrap | Single-draw average, 3 draws | 2.54% ± 0.23 | 2.62% | 19.0% | 1.36e-5 |
| test_extrap | Ensemble of 3 draws | **2.19% ± 0.20** | 2.24% | 17.5% | 1.06e-5 |

Test has 881 designs and test_extrap has 979. The [summary CSV](summary.csv) lists every training seed.

| Training seed | Best-field epoch | Checkpoint SHA-256 | Test ensemble | Extrap ensemble |
|---:|---:|---|---:|---:|
| 6180 | 460 | `20cf28fc…ad2430` | 3.98% | 1.97% |
| 6181 | 480 | `9957521f…f7e29a` | 4.19% | 2.23% |
| 6182 | 500 | `1d686c4a…649409` | 4.28% | 2.36% |

Seed 6180 is the screening run, and it is the best of the three on every metric. Report the three-seed mean rather than seed 6180 alone.

## Comparison

| Method | Test | Extrap |
|---|---:|---:|
| 4R U-Net (deterministic) | **2.87%** | **1.15%** |
| PCA-32 + GP (deterministic) | 3.67% | 2.51% |
| Round 3 warmup + cosine, 3-draw ensemble, 3-seed mean | 4.15% | 2.19% |
| R2-B paired-long, 3-draw ensemble, seed 6180 | 4.07% | 2.15% |
| Original direct diffusion, 3-draw ensemble | 4.95% | 3.28% |

Values for the other methods come from [comparison.csv](../../comparison.csv). Round 3 is a clear improvement over the original direct and paired diffusion runs. It matches R2-B paired-long within seed-to-seed spread, so the LR schedule change itself did not move held-out error. Diffusion still trails 4R on both splits and trails PCA-GP on test. The 3-draw ensemble beats PCA-GP on test_extrap.

## Provenance

- Code: experiments-round-3 at commit `71d47b123b33b2fc303168056857adbd339bcf8e`, using a sparse checkout on Explorer. Later commits change `report.py`, which fails the source hash check.
- Data: `/courses/CS6180.202710/shared/final_proj_emfield/em2d_task.h5`, SHA-256 `7670297…0215af2`. This matches the plan's `data_sha256`.
- Seed 6180 runs were copied from `/scratch/he.zit/round3/screen/`, keeping the originals, and their hashes were verified. Seeds 6181 and 6182 come from `/scratch/lyu.haor/round3/confirm/` (job 12143806).
- Slurm: `choose.py confirm` ran as srun job 12311569 on `courses`, taking 1:05. The [evaluation array](evaluate.sbatch) ran as job 12311626 on one Tesla V100-SXM2-32GB on node d1004, with each task taking 1:38–2:18. See [accounting.txt](accounting.txt) and [logs/](logs/).
- Checksums: [sha256sums.txt](sha256sums.txt) covers every output file. All files copied here were verified against it after transfer. Per-design JSON files ([per-design-sha256sums.txt](per-design-sha256sums.txt)) and `fixed_examples.npz` ([npz-sha256sums.txt](npz-sha256sums.txt)) were not copied into the repo. They stay at `/scratch/chen.chang2/round3-final/final/`.
