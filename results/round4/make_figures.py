"""Make the Round 4 figures from the committed metrics files only.

Run from the repository root:  python results/round4/make_figures.py
Outputs: results/round4/figures/{ensemble_mse_vs_inverse_k,accuracy_vs_cost}.png
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
REGRESSION, DIFFUSION, NEUTRAL = "#2a78d6", "#eb6834", "#8a8984"   # categorical slots 1, 2 + neutral baseline

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 11, "axes.titlesize": 12,
    "axes.titleweight": "bold", "lines.linewidth": 2,
})


def load(name):
    return json.loads((HERE / name / "metrics.json").read_text())


def ensemble_figure():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
    for ax, split, title in zip(axes, ("test", "test_extrap"), ("Test (881 designs)", "Extrapolation (979 designs)")):
        d, r = load(f"eval-diffusion-{split}"), load(f"eval-regression-{split}")
        ks = np.array([1, 3, 8], dtype=float)
        mse = np.array([d["ensembles"][str(int(k))]["masked_mse"]["mean"] for k in ks])
        a, b = np.linalg.lstsq(np.c_[np.ones(3), 1 / ks], mse, rcond=None)[0]
        scale = 1e5 if split == "test" else 1e7
        unit = "×10⁻⁵" if split == "test" else "×10⁻⁷"
        x = np.linspace(0, 1, 50)
        ax.plot(x, (a + b * x) * scale, color=DIFFUSION, lw=1.5, ls=(0, (4, 3)))
        ax.scatter(1 / ks, mse * scale, s=64, color=DIFFUSION, edgecolor=SURFACE, linewidth=2, zorder=3)
        base = d["base_4r"]["masked_mse"]["mean"] * scale
        reg = r["single_draw_mean"]["masked_mse"] * scale
        ax.axhline(base, color=NEUTRAL, lw=1.5, ls=(0, (1, 2)))
        ax.axhline(reg, color=REGRESSION, lw=2)
        ax.text(1.0, base, "4R base", color=INK_2, ha="right", va="bottom", fontsize=10)
        ax.text(0.62, reg, "Residual U-Net (arm B)", color=INK_2, ha="left", va="bottom", fontsize=10)
        low, high = min(reg, mse.min() * scale), max(base, mse.max() * scale)
        ax.set_ylim(low - 0.08 * (high - low), high + 0.10 * (high - low))
        ax.text(0.02, (a + b * 0.55) * scale, f"Residual DDPM (arm A)\nfit: {a*scale:.2f} + {b*scale:.2f}/K",
                color=INK_2, fontsize=10, va="bottom")
        ax.set_xlim(-0.02, 1.05)
        ax.set_xticks([0, 1 / 8, 1 / 3, 1])
        ax.set_xticklabels(["0\n(K→∞)", "1/8", "1/3", "1"])
        ax.set_xlabel("1 / K   (K = number of averaged diffusion draws)")
        ax.set_ylabel(f"Masked MSE ({unit})")
        ax.set_title(title, loc="left")
    fig.suptitle("Averaging diffusion draws converges to the regression answer", x=0.01, ha="left", fontweight="bold")
    fig.savefig(OUT / "ensemble_mse_vs_inverse_k.png", dpi=300)
    plt.close(fig)


def accuracy_cost_figure():
    rows = list(csv.DictReader((ROOT / "results/comparison.csv").open()))

    def pick(method, report, steps=""):
        r = next(r for r in rows if r["split"] == "test" and r["method"] == method and r["report"] == report and r["steps"] == steps)
        return float(r["relative_l2"]) * 100, float(r["prediction_seconds"]) * 1e3

    d, rr = load("eval-diffusion-test"), load("eval-regression-test")
    base_ms = pick("4R U-Net", "deterministic")[1]          # 4R forward pass, needed by both residual arms
    a_ms = d["batch_one_seconds_per_draw_excluding_base"] * 1e3
    points = [  # (label, rel L2 %, ms, family)
        ("PCA-32 + GP (baseline, CPU)", *pick("PCA-32 + GP", "deterministic"), "baseline"),
        ("Fourier DeepONet", *pick("Fourier DeepONet", "deterministic"), "regression"),
        ("U-Net, 4R", *pick("4R U-Net", "deterministic"), "regression"),
        ("Residual U-Net on 4R (arm B)", rr["single_draw_mean"]["relative_l2"] * 100,
         base_ms + rr["batch_one_seconds_per_draw_excluding_base"] * 1e3, "regression"),
        ("Direct DDPM, DDIM-20", *pick("Original direct diffusion", "single-draw average", "20"), "diffusion"),
        ("DDPM on 4R's U-Net, DDIM-50", *pick("Paired diffusion", "single-draw average", "50"), "diffusion"),
        ("Residual DDPM on DeepONet (Exp. 6)", *pick("Residual diffusion", "single-draw average", "50"), "diffusion"),
        ("Residual DDPM on 4R, 1 draw", d["single_draw_mean"]["relative_l2"] * 100, base_ms + a_ms, "diffusion"),
        ("Residual DDPM on 4R, mean of 8", d["ensembles"]["8"]["relative_l2"]["mean"] * 100, base_ms + 8 * a_ms, "diffusion"),
    ]
    colors = {"regression": REGRESSION, "diffusion": DIFFUSION, "baseline": NEUTRAL}
    fig, ax = plt.subplots(figsize=(9, 5.2), constrained_layout=True)
    offsets = {"Residual DDPM on 4R, 1 draw": (-8, 6, "right"), "Residual U-Net on 4R (arm B)": (8, -14, "left")}
    for label, err, ms, family in points:
        ax.scatter(ms, err, s=70, color=colors[family], edgecolor=SURFACE, linewidth=2, zorder=3)
        dx, dy, ha = offsets.get(label, (8, 4, "left"))
        ax.annotate(label, (ms, err), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=9.5, color=INK_2)
    ax.set_xscale("log")
    ax.set_xlabel("Time per prediction, batch 1 (ms, log scale)")
    ax.set_ylabel("Test relative L2 error (%)")
    ax.set_ylim(0, 9)
    ax.set_xlim(0.2, 6000)
    handles = [plt.Line2D([], [], marker="o", ls="", markersize=8, color=colors[f], label=l)
               for f, l in (("regression", "Regression"), ("diffusion", "Diffusion (single draw unless noted)"),
                            ("baseline", "Course baseline"))]
    ax.legend(handles=handles, loc="upper left", frameon=False)
    ax.set_title("Accuracy vs. cost on the test split (lower-left is better)", loc="left")
    ax.text(0.99, 0.02, "Timings mix CPU, P100 and V100; only 4R and its matched DDPM share a GPU.\n"
                        "Residual models include one 4R forward pass (10 ms, P100).",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color=INK_2)
    fig.savefig(OUT / "accuracy_vs_cost.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ensemble_figure()
    accuracy_cost_figure()
    print("wrote", *sorted(p.name for p in OUT.glob("*.png")))
