"""Score a trained DeepONet run on one held-out split with the original metric functions.

The checkpoint is the run's best.pt, chosen on validation only. Output files follow the Round 4
layout: metrics.json (mean/median/std per metric and batch-one latency), per_design.json and
examples.npz with four fixed designs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from common import (DEFAULT_DATA, GridData, build, dump, full_scores, predict_standardized, provenance, setup, sha,
                    summarize, sync, tensors, to_field)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="A completed train.py output directory")
    parser.add_argument("--split", choices=["test", "test_extrap"], required=True)
    parser.add_argument("--data", default=DEFAULT_DATA)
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
    checkpoint_path = args.run / "best.pt"
    if sha(checkpoint_path) != validation["best_sha256"]:
        parser.error("best.pt changed after validation")
    if sha(args.data) != config["data_sha256"]:
        parser.error("Dataset differs from the one used in training")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Refusing to overwrite an existing evaluation")
    args.output.mkdir(parents=True, exist_ok=True)

    device = setup(6180, args.device)
    data = GridData(args.data, (args.split,), device)
    rows = data.splits[args.split]
    mean, std = tensors(np.array(config["field_mean"], np.float32), np.array(config["field_std"], np.float32), device)
    model = build(config["network"], seed=config["seed"], mean=config["field_mean"], std=config["field_std"]).to(device)
    chosen = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(chosen["model"])
    model.eval()

    sync(device)
    begin = time.perf_counter()
    scores, recs, prediction = full_scores(model, data, rows, mean, std, args.batch_size)
    sync(device)
    seconds = time.perf_counter() - begin

    one = data.batch(rows[:1])
    with torch.inference_mode():
        call = lambda: to_field(predict_standardized(model, one), one, mean, std)
        for _ in range(3):
            call()
        sync(device)
        t0 = time.perf_counter()
        for _ in range(20):
            call()
        sync(device)
    latency = (time.perf_counter() - t0) / 20

    result = {"run": str(args.run), "arm": "deeponet-" + config["config"], "config": config["config"],
              "network": config["network"], "parameters": config["parameters"], "training_seed": config["seed"],
              "split": args.split, "designs": len(rows), "checkpoint_epoch": chosen["epoch"],
              "checkpoint_sha256": validation["best_sha256"], "smoke_test_only": config["smoke_test_only"],
              "summary": summarize(recs), "single_draw_mean": {k: scores[k] for k in
                                                               ("relative_l2", "edge_relative_l2", "gradient_relative_l2", "masked_mse")},
              "masked_mse_global": scores["masked_mse_global"], "scoring_seconds": seconds,
              "batch_one_seconds_per_prediction": latency,
              "note_latency": "Complete 64 x 128 prediction for one design, model only, warmed up and synchronized."}
    result.update(provenance(device))
    dump(args.output / "metrics.json", result)
    dump(args.output / "per_design.json", {"row_index": [int(r) for r in rows], "deterministic": recs})
    first = slice(0, 4)
    np.savez_compressed(args.output / "examples.npz", row_indices=rows[first],
                        truth=data.arrays["u"][data.local(rows[first])], predictions=prediction[first],
                        mask=data.arrays["mask"][data.local(rows[first])])
    print("DEEPONET_EVALUATED", json.dumps({k: result[k] for k in ("arm", "split", "single_draw_mean")}), flush=True)


if __name__ == "__main__":
    main()
