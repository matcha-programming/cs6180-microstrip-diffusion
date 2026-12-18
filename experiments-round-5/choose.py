"""Freeze the screening choice from validation only, before any held-out evaluation.

Reads ROOT/<config>-seed6180/validation.json for every configuration of one screen, ranks them by
global validation masked MSE, and writes ROOT/choice.json (round5) or ROOT/choice-<screen>.json
with the ranking and checkpoint hashes.
Incomplete or missing runs are listed but cannot be chosen. Ties go to fewer parameters.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import SCREENS, dump, sha


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=6180)
    parser.add_argument("--screen", choices=sorted(SCREENS), default="round5")
    parser.add_argument("--allow-missing", action="store_true", help="Choose among the completed runs only")
    args = parser.parse_args(argv)
    output = args.root / ("choice.json" if args.screen == "round5" else f"choice-{args.screen}.json")
    if output.exists():
        parser.error(f"{output.name} already exists; the choice is frozen")
    rows, missing = [], []
    for name in SCREENS[args.screen]:
        run = args.root / f"{name}-seed{args.seed}"
        try:
            complete = json.loads((run / "complete.json").read_text())
            validation = json.loads((run / "validation.json").read_text())
            config = json.loads((run / "config.json").read_text())
        except FileNotFoundError:
            missing.append(name)
            continue
        if complete["status"] != "complete" or complete["smoke_test_only"]:
            missing.append(name)
            continue
        if sha(run / "best.pt") != validation["best_sha256"]:
            raise SystemExit(f"{name}: best.pt changed after validation")
        rows.append({"config": name, "parameters": config["parameters"], "best_epoch": validation["best_epoch"],
                     "best_sha256": validation["best_sha256"], "train_seconds": validation["total_train_seconds"],
                     **{f"validation_{k}": v for k, v in validation["scores"].items()}})
    if missing and not args.allow_missing:
        raise SystemExit(f"Incomplete or missing runs: {missing}")
    if not rows:
        raise SystemExit("No completed runs")
    rows.sort(key=lambda r: (r["validation_masked_mse_global"], r["parameters"]))
    for r in rows:
        print(f"{r['config']:18s} params {r['parameters']:>9,d}  val MSE {r['validation_masked_mse_global']:.4e}  "
              f"rel {100 * r['validation_relative_l2']:.3f}%  edge {100 * r['validation_edge_relative_l2']:.3f}%  "
              f"grad {100 * r['validation_gradient_relative_l2']:.2f}%")
    dump(output, {"screen": args.screen, "chosen": rows[0]["config"], "criterion": "global validation masked MSE",
                  "seed": args.seed, "ranking": rows, "missing": missing})
    print("CHOSEN", rows[0]["config"])


if __name__ == "__main__":
    main()
