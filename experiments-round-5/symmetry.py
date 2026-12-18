"""Does the mirror asymmetry of the stored fields set an error floor?

The trace is centred and every y grid is mirror-symmetric, so the exact field obeys
E_y(-y) = -E_y(y) and E_z(-y) = E_z(y). The stored fields do not: about 2.2% of each training channel's
norm breaks this symmetry, close to the models' 2.7-2.9% test relative L2. Write M for the mirror in
field units. Every field splits orthogonally into a symmetric part S u = (u + M u) / 2 and an
antisymmetric part A u = (u - M u) / 2.

For each split the script reports:

- Data. The relative size ||A u|| / ||u|| per design, and the original metrics of the symmetrized truth
  S u scored against u. The second is exactly the error of the best possible mirror-symmetric predictor,
  so it is a lower bound for 5b-symmetric.
- Models. The original metrics of each model's prediction p and of its symmetrized prediction S p (a free
  test-time projection). The error is split into its symmetric and antisymmetric parts, ||S(p - u)|| and
  ||A(p - u)||, relative to ||u||. The script also reports the fraction of the truth's antisymmetric part
  that the model predicts, 1 - sum ||A p - A u||^2 / sum ||A u||^2, pooled over designs. Near 0 means the
  asymmetry cannot be learned from the design inputs (noise-like). Near 1 means it is a systematic,
  learnable feature of the data. A built-in symmetric model scores exactly 0. Finally, the script reports
  the rank correlation across designs between the model's relative L2 and the data asymmetry.

Norms are taken over valid pixels, as in metric_utils.relative_norm. Designs whose mask or y grid is not
mirror-symmetric are counted and left out of every statistic. The script only reads completed runs (the
same checks as evaluate.py) and writes one JSON file. Checkpoints come from validation alone, so nothing
here feeds back into any choice.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import torch

from common import ROOT, DEFAULT_DATA, GridData, build, dump, metrics, predict_rows, setup, sha, tensors
from support import load_module, make_model

round4 = load_module("round4_common", ROOT / "experiments-round-4/common.py")

SPLITS = ("train", "val", "test", "test_extrap")
PARITY = np.array([-1., 1.], dtype=np.float64)[:, None, None]  # E_y is odd in y, E_z is even
METRIC_NAMES = ("relative_l2", "edge_relative_l2", "gradient_relative_l2")


def mirror(u):
    """M u for fields (..., 2, 64, 128) on a mirror-symmetric y grid."""
    return np.flip(u, -1) * PARITY


def symmetric_part(u):
    return (u + mirror(u)) / 2


def antisymmetric_part(u):
    return (u - mirror(u)) / 2


def mirror_symmetric_designs(mask, y, tolerance=1e-4):
    """Boolean per design: mask and y grid both mirror-symmetric."""
    return (mask == mask[..., ::-1]).all(axis=(1, 2)) & (np.abs(y + y[:, ::-1]).max(axis=1) <= tolerance)


def _norm(a, valid):
    return float(np.linalg.norm(a[:, valid]))


def _finite(value):
    """JSON-safe float; a correlation over too few or constant designs is undefined (None)."""
    value = float(value)
    return value if np.isfinite(value) else None


def describe(values):
    values = np.asarray(values, dtype=np.float64)
    return {"mean": float(values.mean()), "median": float(np.median(values)), "std": float(values.std())}


def data_report(u, mask, y, z):
    """Asymmetry of the stored fields and the scores of the symmetrized truth, per design."""
    u = u.astype(np.float64)
    ratio, by_channel, oracle = [], {"E_y": [], "E_z": []}, []
    broken, total = 0., 0.
    for i in range(len(u)):
        valid = ~mask[i]
        a = antisymmetric_part(u[i])
        ratio.append(_norm(a, valid) / max(_norm(u[i], valid), 1e-12))
        for c, name in enumerate(by_channel):
            by_channel[name].append(float(np.linalg.norm(a[c][valid]) / max(np.linalg.norm(u[i, c][valid]), 1e-12)))
        broken += _norm(a, valid) ** 2
        total += _norm(u[i], valid) ** 2
        oracle.append(metrics.design_metrics(symmetric_part(u[i]), u[i], mask[i], y[i], z[i]))
    return {"designs": len(u),
            "antisymmetric_relative_norm": describe(ratio),
            "antisymmetric_relative_norm_by_channel": {k: describe(v) for k, v in by_channel.items()},
            "antisymmetric_relative_norm_pooled": (broken / total) ** .5,
            "symmetrized_truth": {k: describe([o[k] for o in oracle]) for k in METRIC_NAMES}}, np.array(ratio)


def model_report(prediction, u, mask, y, z, asymmetry):
    """Scores of p and of S p, the symmetric/antisymmetric error split, and the learnable asymmetry."""
    p, u = prediction.astype(np.float64), u.astype(np.float64)
    raw, projected, error_sym, error_anti = [], [], [], []
    anti_error, anti_truth = 0., 0.
    for i in range(len(u)):
        valid = ~mask[i]
        raw.append(metrics.design_metrics(p[i], u[i], mask[i], y[i], z[i]))
        projected.append(metrics.design_metrics(symmetric_part(p[i]), u[i], mask[i], y[i], z[i]))
        error = p[i] - u[i]
        scale = max(_norm(u[i], valid), 1e-12)
        error_sym.append(_norm(symmetric_part(error), valid) / scale)
        error_anti.append(_norm(antisymmetric_part(error), valid) / scale)
        anti_error += _norm(antisymmetric_part(error), valid) ** 2
        anti_truth += _norm(antisymmetric_part(u[i]), valid) ** 2
    relative = np.array([r["relative_l2"] for r in raw])
    rho, p_value = spearmanr(relative, asymmetry)[:2]
    return {"prediction": {k: describe([r[k] for r in raw]) for k in METRIC_NAMES},
            "symmetrized_prediction": {k: describe([r[k] for r in projected]) for k in METRIC_NAMES},
            "error_symmetric_relative_norm": describe(error_sym),
            "error_antisymmetric_relative_norm": describe(error_anti),
            "antisymmetric_part_explained": 1 - anti_error / max(anti_truth, 1e-300),
            "spearman_relative_l2_vs_data_asymmetry": {"rho": _finite(rho), "p_value": _finite(p_value)}}, relative


def _checked(run, checkpoint, expected_sha, config, complete, data_path, allow_smoke):
    if (config["smoke_test_only"] or complete["smoke_test_only"]) and not allow_smoke:
        raise SystemExit(f"{run}: smoke runs cannot produce reported results")
    if complete["status"] != "complete" and not allow_smoke:
        raise SystemExit(f"{run}: the run did not finish its update budget")
    if sha(checkpoint) != expected_sha:
        raise SystemExit(f"{checkpoint} changed after validation")
    if "data_sha256" in config and config["data_sha256"] != sha(data_path):
        raise SystemExit(f"{run}: dataset differs from the one used in training")
    return torch.load(checkpoint, map_location="cpu", weights_only=False)


def deeponet_predictor(run, data_path, device, allow_smoke):
    config = json.loads((run / "config.json").read_text())
    validation = json.loads((run / "validation.json").read_text())
    complete = json.loads((run / "complete.json").read_text())
    chosen = _checked(run, run / "best.pt", validation["best_sha256"], config, complete, data_path, allow_smoke)
    model = build(config["network"], seed=config["seed"], mean=config["field_mean"], std=config["field_std"]).to(device)
    model.load_state_dict(chosen["model"])
    mean, std = tensors(np.array(config["field_mean"], np.float32), np.array(config["field_std"], np.float32), device)

    def predict(data, rows):
        return predict_rows(model, data, rows, mean, std).cpu().numpy()
    return predict, {"family": "deeponet", "config": config["config"], "seed": config["seed"],
                     "checkpoint_epoch": chosen["epoch"]}


def unet_predictor(run, data_path, device, allow_smoke, batch_size=32):
    """The Round 4 single U-Net (no 4R base), predicted exactly as experiments-round-4/evaluate.py does."""
    config = json.loads((run / "config.json").read_text())
    validation = json.loads((run / "validation.json").read_text())
    complete = json.loads((run / "complete.json").read_text())
    if config["arm"] != "single":
        raise SystemExit(f"{run}: only the single-network arm is deterministic and base-free")
    best = validation["checkpoints"]["best-field"]
    chosen = _checked(run, run / "best-field.pt", best["sha256"], config, complete, data_path, allow_smoke)
    model = make_model("paired", config["base"]).to(device)
    model.load_state_dict(chosen["model"])
    model.eval()
    mean, std = tensors(np.array(config["field_mean"], np.float32), np.array(config["field_std"], np.float32), device)

    @torch.inference_mode()
    def predict(data, rows):
        out = []
        for start in range(0, len(rows), batch_size):
            batch = data.batch(rows[start:start + batch_size])
            batch["base"] = torch.zeros_like(batch["u"])  # predict_single reads only its shape
            out.append(round4.predict_single(model, batch, mean, std).cpu().numpy())
        return np.concatenate(out)
    return predict, {"family": "unet-single", "seed": config["seed"], "checkpoint_epoch": chosen["epoch"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=DEFAULT_DATA)
    parser.add_argument("--deeponet", type=Path, nargs="*", default=[], help="Completed Round 5 run directories")
    parser.add_argument("--unet", type=Path, nargs="*", default=[], help="Completed Round 4 single-arm run directories")
    parser.add_argument("--model-splits", nargs="+", choices=SPLITS[1:], default=list(SPLITS[1:]))
    parser.add_argument("--output", type=Path, required=True, help="JSON file to write")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--allow-smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Refusing to overwrite an existing analysis")
    device = setup(6180, args.device)
    data = GridData(args.data, SPLITS, device)
    a = data.arrays

    predictors = {}
    for run in args.deeponet:
        predictors["deeponet/" + run.name] = deeponet_predictor(run, args.data, device, args.allow_smoke)
    for run in args.unet:
        predictors["unet/" + run.name] = unet_predictor(run, args.data, device, args.allow_smoke)

    result = {"data_sha256": sha(args.data), "runs": {k: {"path": str(r), **v[1]} for (k, v), r in
                                                      zip(predictors.items(), [*args.deeponet, *args.unet])},
              "splits": {}}
    per_design = {}
    for split in SPLITS:
        rows = data.splits[split]
        local = data.local(rows)
        keep = mirror_symmetric_designs(a["mask"][local], a["y_over_h"][local])
        rows, local = rows[keep], local[keep]
        u, mask, y, z = (a[k][local] for k in ("u", "mask", "y_over_h", "z_over_h"))
        report, asymmetry = data_report(u, mask, y, z)
        entry = {"excluded_not_mirror_symmetric": int((~keep).sum()), "data": report, "models": {}}
        per_design[split] = {"row_index": [int(r) for r in rows], "data_asymmetry": asymmetry.tolist()}
        if split in args.model_splits:
            for name, (predict, _) in predictors.items():
                entry["models"][name], relative = model_report(predict(data, rows), u, mask, y, z, asymmetry)
                per_design[split][name] = relative.tolist()
                print(split, name, json.dumps({k: round(v["mean"], 5) for k, v in entry["models"][name]["prediction"].items()}),
                      "explained", round(entry["models"][name]["antisymmetric_part_explained"], 4), flush=True)
        result["splits"][split] = entry
        print(split, "data", json.dumps(report["antisymmetric_relative_norm"]),
              json.dumps(report["symmetrized_truth"]["relative_l2"]), flush=True)
    result["per_design"] = per_design
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dump(args.output, result)
    print("SYMMETRY_ANALYZED", args.output, flush=True)


if __name__ == "__main__":
    main()
