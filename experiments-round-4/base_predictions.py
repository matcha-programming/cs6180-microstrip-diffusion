"""Write the frozen 4R prediction for every design, and check it against the published 4R scores."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from common import (DEFAULT_BASE_CHECKPOINT, DEFAULT_DATA, METRICS, dump, load_base_model, metrics, predict_base,
                    provenance, setup, sha, summarize)

PUBLISHED_4R = Path(__file__).resolve().parents[1] / "results/unet_regression/11604740/regression-metrics.json"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_BASE_CHECKPOINT)
    parser.add_argument("--output", type=Path, required=True, help="HDF5 file to create")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--smoke", action="store_true", help="CPU fixture run; skips the published-score check")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Refusing to overwrite existing base predictions")
    device = setup(6180, args.device)
    model, mean, std, checkpoint = load_base_model(args.checkpoint, device)

    with h5py.File(args.data, "r") as f:
        x = f["x"][:].astype(np.float32)
        mask = f["mask"][:].astype(bool)
        u = f["u"][:]
        coords = {k: f[k][:] for k in ("y_over_h", "z_over_h")}
        splits = {s: f[f"split/{s}"][:].astype(np.int64) for s in ("train", "val", "test", "test_extrap")}

    base = np.empty_like(u, dtype=np.float32)
    for start in range(0, len(x), args.batch_size):
        rows = slice(start, start + args.batch_size)
        base[rows] = predict_base(model, torch.as_tensor(x[rows], device=device),
                                  torch.as_tensor(mask[rows], device=device), mean, std).cpu().numpy()

    summary = {}
    for split, rows in splits.items():
        recs = [metrics.design_metrics(base[r], u[r], mask[r], coords["y_over_h"][r], coords["z_over_h"][r]) for r in rows]
        scores = {k: float(np.mean([rec[k] for rec in recs])) for k in METRICS}
        residual = (u[rows] - base[rows])[np.broadcast_to(~mask[rows][:, None], u[rows].shape)]
        scores["residual_rms"] = float(np.sqrt(np.mean(residual.astype(np.float64) ** 2)))
        summary[split] = scores

    check = None
    if not args.smoke:
        published = json.loads(PUBLISHED_4R.read_text())
        check = {}
        for split in ("test", "test_extrap"):
            want = published[split]["relative_l2"]["mean"]
            got = summary[split]["relative_l2"]
            check[split] = {"published_relative_l2": want, "reproduced_relative_l2": got, "abs_difference": abs(got - want)}
            if abs(got - want) > 1e-4:
                raise SystemExit(f"4R reproduction failed on {split}: {got} vs published {want}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.output, "w") as f:
        f.create_dataset("u_base", data=base, compression="lzf", chunks=(1, 2, 64, 128))
        f.attrs["data_sha256"] = sha(args.data)
        f.attrs["checkpoint_sha256"] = sha(args.checkpoint)
        f.attrs["checkpoint_epoch"] = int(checkpoint["epoch"])
        f.attrs["transform"] = "4R: zero field planes, t=0, output*std+mean, clip [-1,1], masked pixels 0"
    report = {"output": str(args.output), "output_sha256": sha(args.output), "checkpoint": str(args.checkpoint),
              "checkpoint_sha256": sha(args.checkpoint), "data_sha256": sha(args.data), "smoke_test_only": args.smoke,
              "per_split": summary, "published_check": check, **provenance(device)}
    dump(args.output.with_suffix(".json"), report)
    print("BASE_PREDICTIONS", json.dumps({k: report[k] for k in ("output", "per_split", "published_check")}), flush=True)


if __name__ == "__main__":
    main()
