# Round 3 confirmation runs (training seeds 6181 and 6182)

Status: **complete.** These are the four runs listed in the [frozen confirmation plan](../11802771/confirmation-plan.json): constant and warmup + cosine, each at training seeds 6181 and 6182. The formal selection and held-out evaluation, which combine these runs with the seed-6180 screening runs, are in [final-12311626](../final-12311626/). `choose.py confirm` selected warmup + cosine with DDIM-20. The three-seed summary below was computed by hand from the validation files before that selection. It agrees with the official `choose.py` output.

## Runs

Slurm array job **12143806** ran on a Tesla V100-SXM2-32GB (node `d1004`), FP32, from 2026-11-25 17:29 to 2026-11-26 00:33. All four tasks reached `COMPLETED` with 220,500 of 220,500 updates. Each took about 3.5 h of wall time and 3.39 h of recorded training time. See [accounting.txt](accounting.txt).

| Run | Best-field epoch | DDIM-20 rel. L2 | DDIM-20 MSE | DDIM-50 rel. L2 | DDIM-50 MSE | best-field.pt SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| constant, seed 6181 | 500 | 5.091% | 5.933e-5 | 5.253% | 6.275e-5 | `bc5a7f0a788441a9…` |
| constant, seed 6182 | 500 | 5.328% | 6.165e-5 | 5.483% | 6.507e-5 | `542c3e0dffe3b9a7…` |
| warmup + cosine, seed 6181 | 480 | 5.073% | 6.032e-5 | 5.211% | 6.377e-5 | `9957521f45575768…` |
| warmup + cosine, seed 6182 | 500 | 5.243% | 6.169e-5 | 5.382% | 6.525e-5 | `1d686c4a9e126716…` |

All scores are on the full 881-design validation split. Each is the mean of three single draws (sampling seeds 6180–6182). MSE is the global masked MSE used for selection. Full hashes and per-step metrics are in each run's `validation.json`.

## Three-seed summary

This summary adds the seed-6180 screening results recorded in the [confirmation plan](../11802771/confirmation-plan.json). Values are mean ± sample standard deviation across the three training seeds.

| Schedule | DDIM-20 MSE | DDIM-20 rel. L2 | Edge rel. L2 | Gradient rel. L2 |
|---|---:|---:|---:|---:|
| constant | 6.040e-5 ± 1.17e-6 | 5.227% ± 0.122 | 7.04% | 44.9% |
| warmup + cosine | 5.983e-5 ± 2.15e-6 | 5.063% ± 0.185 | 6.82% | 43.2% |

DDIM-20 beats DDIM-50 for all six runs.

- At one seed, warmup + cosine had 4.6% lower MSE than constant. Over three seeds the gap is about 1%, which is smaller than the seed-to-seed standard deviation.
- Cosine is worse than constant at seed 6181 by MSE, and the two are nearly equal at seed 6182.
- Under the predeclared rule (lower three-seed mean MSE), cosine would still be selected. However, the data do not show a meaningful schedule effect at this budget.
- Five of six runs selected their best checkpoint at epoch 480 or later, so none of them has clearly converged.
- Validation error is about 5.1–5.2%. That is still well above the deterministic U-Net (4R, 2.87% on test).

## Provenance and deviations from the original commands

- **Source.** Training ran from a detached worktree at commit **71d47b1**. All 19 source files in the plan's `source_sha256` match at that commit. The later commit 0f634de edited `experiments-round-3/report.py`, which would make `choose.py` reject the runs as a source-version mismatch. No source file was modified. Each run's `config.json` matches all 15 protocol fields of the plan.
- **Data path.** Course staff moved the dataset on 2026-11-25 from `/courses/CS6180.202710/shared/final_proj/` to `/courses/CS6180.202710/shared/final_proj_emfield/em2d_task.h5`. `run.sbatch` cannot pass `--data`, so a wrapper, [run_confirm.sbatch](run_confirm.sbatch), calls the unchanged `run.py` with the new path. `run.py` verified the dataset SHA-256 (`7670297…af2`) before training.
- **Environment.** Python 3.11 with torch 2.5.1+cu124 and numpy 2.2.6, matching the screening provenance.
- **Earlier attempts.** Job 12143663 failed in one second because the dataset was missing at the old path. Job 12143724 was cancelled after a few minutes because it ran from the newest commit, with the mismatched `report.py`. Neither produced results used here.

## Files

- `R3-*/config.json`, `validation.json`, `complete.json`, `history.jsonl`: per-run configuration, full validation at DDIM-20/50, budget completion, and per-epoch history.
- `R3-*.log`, `slurm-12143806_*.log`: training and scheduler logs.
- `gpu-confirm-12143806-*.txt`: `nvidia-smi` captured at job start.
- `run_confirm.sbatch`: the submitted wrapper (`sbatch --array=0-3%2 run_confirm.sbatch`).

Checkpoints (`best-field.pt`, `best-noise.pt`, `last.pt`) are not in Git. They are on Explorer at `/scratch/lyu.haor/round3/confirm/` and backed up to `/courses/CS6180.202710/students/lyu.haor/round3-confirm-checkpoints/`.

## Follow-up

All three steps that were pending here are done; see [final-12311626](../final-12311626/).

- **Screening runs.** The seed-6180 screening runs were copied from the original screening output, and their hashes were verified.
- **Selection.** `choose.py confirm` ran with all six runs, from the 71d47b1 source.
- **Evaluation.** The three warmup + cosine models were evaluated once on `test` and `test_extrap`.
