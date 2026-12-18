"""Collect every Round 4 evaluation into summary.csv and print three-seed mean ± sd tables.

Run from the repository root:  python results/round4/summarize.py
Reads only the committed eval-*/metrics.json files. Output: results/round4/summary.csv
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import statistics

HERE = Path(__file__).resolve().parent
ARMS = ("regression", "single", "diffusion", "flow")
SEEDS = (6180, 6181, 6182)
SPLITS = ("test", "test_extrap")
METRICS = ("relative_l2", "edge_relative_l2", "gradient_relative_l2", "masked_mse")


def eval_dir(arm, split, seed=6180, variant=""):
    return HERE / f"eval-{arm}-{split}{'' if seed == 6180 else f'-seed{seed}'}{variant}"


def mean_of(block, key):
    value = block[key]
    return value["mean"] if isinstance(value, dict) else value


def rows_for(path, seed, variant):
    m = json.loads((path / "metrics.json").read_text())
    base_mse = mean_of(m["base_4r"], "masked_mse")
    common = {"arm": m["arm"], "split": m["split"], "training_seed": seed, "variant": variant or "main",
              "designs": m["designs"], "checkpoint_epoch": m["checkpoint_epoch"], "sampler": m.get("sampler") or ("original" if m["arm"] == "diffusion" else ""),
              "steps": m["ddim_steps"] or "", "batch_one_ms_per_draw_excluding_4r":
              round(m["batch_one_seconds_per_draw_excluding_base"] * 1e3, 3)}
    reports = [("single-draw mean" if m["arm"] in ("diffusion", "flow") else "deterministic", m["single_draw_mean"], "")]
    for k, block in sorted(m.get("ensembles", {}).items(), key=lambda kv: int(kv[0])):
        reports.append((f"ensemble of {k}", {key: mean_of(block, key) for key in METRICS},
                        block.get("mean_valid_pixel_sample_variance", "")))
    out = []
    for report, scores, variance in reports:
        row = dict(common, report=report)
        row.update({key: scores[key] for key in METRICS})
        row["mse_ratio_vs_4r"] = scores["masked_mse"] / base_mse
        row["mean_valid_pixel_sample_variance"] = variance
        out.append(row)
    return out


def main():
    rows = []
    for arm in ARMS:
        for split in SPLITS:
            for seed in SEEDS:
                rows += rows_for(eval_dir(arm, split, seed), seed, "")
    for variant in ("-recompute-eps", "-steps100"):
        for split in SPLITS:
            rows += rows_for(eval_dir("diffusion", split, 6180, variant), 6180, variant[1:])
    fields = list(rows[0])
    with (HERE / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    def fmt(values, scale):
        return f"{statistics.mean(values) * scale:.3f} ± {statistics.stdev(values) * scale:.3f}"

    for split in SPLITS:
        print(f"\n{split}: mean ± sd over training seeds {SEEDS}")
        for arm in ARMS:
            for report in dict.fromkeys(r["report"] for r in rows if r["arm"] == arm and r["variant"] == "main"):
                sel = [r for r in rows if (r["arm"], r["split"], r["report"], r["variant"]) == (arm, split, report, "main")]
                assert len(sel) == len(SEEDS)
                print(f"  {arm:10s} {report:16s} rel {fmt([r['relative_l2'] for r in sel], 100)}%  "
                      f"edge {fmt([r['edge_relative_l2'] for r in sel], 100)}%  "
                      f"grad {fmt([r['gradient_relative_l2'] for r in sel], 100)}%  "
                      f"MSE/4R {fmt([r['mse_ratio_vs_4r'] for r in sel], 1)}")
    print(f"\nwrote {HERE / 'summary.csv'} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
