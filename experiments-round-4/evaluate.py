"""Score a trained residual run, the frozen 4R base, and a zero residual on one held-out split.

The checkpoint and the DDIM step count are read from the run's validation.json; nothing on
the held-out split is used to choose them. Diffusion is scored for each of K draws and for
nested ensembles of the first 1, 3 and K draws, with unbiased per-design sample variance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from common import (DEFAULT_DATA, METRICS, Residual, ResidualData, dump, legacy, predict_regression, provenance,
                    records, sample_residual, setup, sha, summarize, sync, tensors)


def choose_steps(validation):
    scores = validation["checkpoints"]["best-field"]["scores"]
    numeric = sorted(int(s) for s in scores if s.isdigit())
    return min(numeric, key=lambda s: (scores[str(s)]["masked_mse_global"], s))


def mean_scores(recs):
    return {k: float(np.mean([r[k] for r in recs])) for k in METRICS}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="A completed train.py output directory")
    parser.add_argument("--split", choices=["test", "test_extrap"], required=True)
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--base-predictions", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--allow-smoke", action="store_true")
    args = parser.parse_args(argv)
    config = json.loads((args.run / "config.json").read_text())
    validation = json.loads((args.run / "validation.json").read_text())
    complete = json.loads((args.run / "complete.json").read_text())
    if (config["smoke_test_only"] or complete["smoke_test_only"]) and not args.allow_smoke:
        parser.error("Smoke runs cannot produce reported results")
    if complete["status"] != "complete" and not args.allow_smoke:
        parser.error("The run did not finish its update budget")
    checkpoint_path = args.run / "best-field.pt"
    if sha(checkpoint_path) != validation["checkpoints"]["best-field"]["sha256"]:
        parser.error("best-field.pt changed after validation")
    if sha(args.base_predictions) != config["base_predictions_sha256"]:
        parser.error("Base predictions differ from those used in training")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Refusing to overwrite an existing evaluation")
    args.output.mkdir(parents=True, exist_ok=True)

    device = setup(6180, args.device)
    data = ResidualData(args.data, args.base_predictions, allowed=(args.split,))
    rows = data.splits[args.split]
    transform = Residual(*tensors(np.array(config["field_mean"], np.float32), np.array(config["field_std"], np.float32), device),
                         *tensors(np.array(config["residual_mean"], np.float32), np.array(config["residual_std"], np.float32), device))
    model = legacy.ConditionalUNet(residual=True, base=config["base"]).to(device)
    chosen = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(chosen["model"])
    model.eval()
    alpha = legacy.schedule(device)
    arm = config["arm"]
    steps = choose_steps(validation) if arm == "diffusion" else None
    draws = args.draws if arm == "diffusion" else 1
    if arm == "diffusion" and draws < 3:
        parser.error("Use at least three draws for the diffusion arm")
    seeds = list(range(6180, 6180 + draws))

    base_pred, zero_pred, preds = [], [], [[] for _ in seeds]
    begin = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            ids = rows[start:start + args.batch_size]
            batch = data.batch(ids, device)
            base_pred.append(batch["base"].cpu().numpy())
            zero_pred.append(transform.field((0 - transform.mean) / transform.std * torch.ones_like(batch["base"]), batch).cpu().numpy())
            for j, seed in enumerate(seeds):
                p = (sample_residual(model, batch, data.sample_ids[ids], seed, transform, alpha, steps) if arm == "diffusion"
                     else predict_regression(model, batch, transform))
                preds[j].append(p.cpu().numpy())
    sync(device)
    seconds = time.perf_counter() - begin
    base_pred, zero_pred = np.concatenate(base_pred), np.concatenate(zero_pred)
    preds = np.stack([np.concatenate(p) for p in preds])

    base_records = records(base_pred, rows, data)
    zero_records = records(zero_pred, rows, data)
    zero_gap = max(abs(z[k] - b[k]) for z, b in zip(zero_records, base_records) for k in METRICS)
    if zero_gap > 1e-5:
        raise SystemExit(f"Zero-residual check failed: differs from 4R by {zero_gap}")

    result = {"run": str(args.run), "arm": arm, "split": args.split, "designs": len(rows),
              "checkpoint_epoch": chosen["epoch"], "checkpoint_sha256": validation["checkpoints"]["best-field"]["sha256"],
              "ddim_steps": steps, "draw_seeds": seeds, "smoke_test_only": config["smoke_test_only"],
              "base_4r": summarize(base_records), "zero_residual_max_abs_metric_gap": zero_gap,
              "sampling_seconds_all_draws": seconds}
    per_design = {"row_index": [int(r) for r in rows], "base_4r": base_records}
    single = [records(p, rows, data) for p in preds]
    result["single_draws"] = [summarize(r) for r in single]
    result["single_draw_mean"] = {k: float(np.mean([mean_scores(r)[k] for r in single])) for k in METRICS}
    per_design["draw_" + str(seeds[0])] = single[0]
    if arm == "diffusion":
        valid = ~data.arrays["mask"][data.local(rows)][:, None]
        result["ensembles"] = {}
        for k in sorted({1, 3, draws}):
            ens = records(preds[:k].mean(axis=0), rows, data)
            result["ensembles"][str(k)] = summarize(ens)
            per_design[f"ensemble_{k}"] = ens
            if k >= 2:
                variance = preds[:k].var(axis=0, ddof=1)
                result["ensembles"][str(k)]["mean_valid_pixel_sample_variance"] = float(
                    variance[np.broadcast_to(valid, variance.shape)].mean())
        # Batch-one latency for one draw on this device, after warmup.
        one = data.batch(rows[:1], device)
        call = lambda: sample_residual(model, one, data.sample_ids[rows[:1]], 6180, transform, alpha, steps)
    else:
        one = data.batch(rows[:1], device)
        call = lambda: predict_regression(model, one, transform)
    for _ in range(2):
        call()
    sync(device)
    t0 = time.perf_counter()
    for _ in range(5):
        call()
    sync(device)
    result["batch_one_seconds_per_draw_excluding_base"] = (time.perf_counter() - t0) / 5
    result["note_latency"] = "Excludes the 4R forward pass (precomputed); add 4R latency for a new design."
    result.update(provenance(device))
    dump(args.output / "metrics.json", result)
    dump(args.output / "per_design.json", per_design)
    first = slice(0, 4)
    np.savez_compressed(args.output / "examples.npz", row_indices=rows[first], truth=data.arrays["u"][data.local(rows[first])],
                        base_4r=base_pred[first], predictions=preds[:, first], mask=data.arrays["mask"][data.local(rows[first])])
    print("RESIDUAL_EVALUATED", json.dumps({k: result[k] for k in ("arm", "split", "ddim_steps", "single_draw_mean")}), flush=True)


if __name__ == "__main__":
    main()
