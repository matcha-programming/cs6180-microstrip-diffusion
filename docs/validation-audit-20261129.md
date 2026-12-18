# Audit: why the diffusion validation loss looks smooth

Date: 2026-11-29. Scope: the direct-DDPM training and validation code used in Rounds 1–3 ([experiments-round-3/train.py](../experiments-round-3/train.py), [experiments-round-2/support.py](../experiments-round-2/support.py), [experiments/remaining/models.py](../experiments/remaining/models.py)). The meeting notes from 11/07 asked whether the validation pipeline has a bug, because the validation loss curve is suspiciously smooth.

**Conclusion: no bug found.** The smooth curve follows from how validation is designed. There is no train/validation leakage, and the masks are handled consistently. One sampler detail is worth knowing (item 5).

## 1. The validation noise loss uses the same randomness every epoch

`noise_validation` creates a new generator seeded with 9137 on every call ([train.py:33](../experiments-round-3/train.py:33)). Every epoch therefore draws the same timestep and the same Gaussian noise for each of the 881 validation designs. The only thing that changes between epochs is the model, so the curve has no sampling noise. Round 1 and Round 2 use the same design ([experiments/remaining/diffusion.py:27](../experiments/remaining/diffusion.py:27), [experiments-round-2/train.py:31](../experiments-round-2/train.py:31)).

The training loss is different: it draws new timesteps and noise for every minibatch ([train.py:221-222](../experiments-round-3/train.py:221)), so it is noisy.

## 2. Validation scores the EMA weights

Both validation losses evaluate the exponential moving average of the weights, with decay 0.999 ([train.py:240-241](../experiments-round-3/train.py:240), [train.py:265](../experiments-round-3/train.py:265)). One epoch is 441 updates, so the EMA averages over roughly the last 2–3 epochs. This smooths the curve further, and it also explains why the validation loss is often *lower* than the training loss: the training loss is computed on the raw weights, mid-epoch.

## 3. Measured on the four confirmation runs

Results for epochs 100–500 from `results/round3/confirm-12143806/*/history.jsonl`. "Jitter" is the standard deviation of the epoch-to-epoch change, divided by the mean.

| Run | Train noise MSE | Train jitter | Val noise MSE | Val jitter | Epochs with val < train |
|---|---:|---:|---:|---:|---:|
| constant, 6181 | 0.00143 | 0.080 | 0.00138 | 0.001 | 295 / 401 |
| constant, 6182 | 0.00145 | 0.093 | 0.00139 | 0.002 | 268 / 401 |
| cosine, 6181 | 0.00131 | 0.077 | 0.00137 | 0.001 | 122 / 401 |
| cosine, 6182 | 0.00131 | 0.089 | 0.00137 | 0.002 | 121 / 401 |

The validation curve is 40–80 times smoother than the training curve, which matches items 1 and 2. Train and validation noise MSE stay close throughout, so there is no sign of overfitting. With cosine decay, the training loss ends slightly below the validation loss, which is the usual effect of a decaying learning rate.

The validation *noise* MSE is almost the same for all four runs (0.00137–0.00139), yet the generated-field MSE differs between them. This supports the protocol's choice to select checkpoints by generated-field error rather than by noise loss.

## 4. Checks that passed

- **Normalization.** Channel mean and standard deviation come from the training split only, over valid pixels ([support.py:145-158](../experiments-round-2/support.py:145)).
- **Data separation.** Training data loads only the train and validation splits ([support.py:108](../experiments-round-2/support.py:108)). Each epoch shuffles only the training indices ([train.py:211](../experiments-round-3/train.py:211)). Validation rows come from the validation split only ([support.py:164-169](../experiments-round-2/support.py:164)).
- **Masks.** Masked pixels are zeroed in the noised input, the loss and the noise target during training. During sampling they are zeroed in the initial noise and after every DDIM step, and the metrics exclude them ([support.py:190-198](../experiments-round-2/support.py:190), [models.py:84](../experiments/remaining/models.py:84), [support.py:229-243](../experiments-round-2/support.py:229)).
- **Field validation.** It uses deterministic DDIM (eta = 0) with initial noise keyed by sample ID and seed ([support.py:218-225](../experiments-round-2/support.py:218)). Checkpoint selection is therefore reproducible and identical across schedules.

## 5. A sampler detail (not a bug)

The DDIM step clips the predicted clean field to the known range [-1, 1], but then reuses the network's original noise estimate for the next step ([models.py:80-84](../experiments/remaining/models.py:80), [support.py:236-242](../experiments-round-2/support.py:236)). Many implementations recompute the noise estimate from the clipped field so that the two stay consistent. When clipping is active, the current version mixes a clipped clean estimate with an unclipped noise estimate. This could add a little noise to samples, which is relevant to the speckle we see in diffusion outputs. Testing it would mean changing the sampler, which is frozen code for Rounds 2–3, so this is noted only as a possible future ablation.

## 6. Other observations

- Field MSE on the 128-design validation panel is still falling at epoch 500 in all four runs, for example 7.59e-5 → 7.11e-5 between epochs 420 and 500 for constant, seed 6181. Five of six Round 3 runs selected epoch 480 or later. The diffusion results are budget-limited, not converged.
- The best checkpoint is chosen every 20 epochs on a 128-design panel with one sampling seed, and only then scored on all 881 designs with three sampling seeds. This is coarse but unbiased with respect to the test splits.
