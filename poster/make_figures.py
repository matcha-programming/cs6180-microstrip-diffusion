"""Poster figures from the frozen evaluation files (results frozen 2026-12-08 12:00).

Inputs: results/round4/eval-*/metrics.json, results/round5/eval-*/metrics.json,
results/round5/symmetry.json and the Experiment 2 DeepONet in results/deeponet_plateau. The task
figure crops one stored field from results/pca_gp/11601747/dataset-examples.png. Every number is a
held-out score already computed by the evaluation scripts; nothing is refitted here.

Encoding used in every figure: hue = model family (blue: U-Net family, orange: DeepONet family);
filled marker / solid line = mirror symmetry built in; hollow marker / dashed line = unconstrained.
Writes poster/figures/*.pdf (vector, for the poster), *.png (previews) and numbers.md (every
plotted value, as a table).
"""
from __future__ import annotations

import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "results"
OUT = HERE / "figures"
EXPERIMENT2 = HERE.parent / "results/deeponet_plateau/11638570/metrics.json"
SEEDS = (6180, 6181, 6182)

# Reference palette (dataviz skill, light mode; print only): categorical slots 1 and 2, text inks.
UNET, DEEPONET = "#257de0", "#f47230"
INK, INK2, GRID, FLOOR = "#191919", "#666666", "#e6e6e6", "#7a7a7a"

plt.rcParams.update({
    "font.size": 17, "axes.titlesize": 18, "axes.labelsize": 17, "xtick.labelsize": 15, "ytick.labelsize": 16,
    "legend.fontsize": 15, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True, "lines.linewidth": 2,
    "pdf.fonttype": 42, "savefig.dpi": 200, "font.family": "DejaVu Sans"})

METRICS = ("relative_l2", "edge_relative_l2", "gradient_relative_l2")
SPLIT_NAME = {"test": "Test (in range)", "test_extrap": "Extrapolation"}
rows_md = []


def score(path, key="single_draw_mean", ensemble=None):
    m = json.loads(path.read_text())
    if ensemble:
        return {k: m["ensembles"][ensemble][k]["mean"] for k in METRICS}
    if key == "base_4r":
        return {k: m["base_4r"][k]["mean"] for k in METRICS}
    d = m.get("single_draw_mean") or {k: v["mean"] for k, v in m["summary"].items() if k in METRICS}
    return {k: d[k] for k in METRICS}


def seeds(root, stem, split, tag="", seed_list=SEEDS, **kw):
    """Per-seed scores for eval-<stem><tag>-<split>[-seed<s>]; missing seeds are skipped."""
    out = []
    for s in seed_list:
        p = DATA / root / f"eval-{stem}{tag}-{split}{'' if s == 6180 else f'-seed{s}'}" / "metrics.json"
        if p.exists():
            out.append(score(p, **kw))
    return out


def pct(values, metric="relative_l2"):
    return [100 * v[metric] for v in values]


def record(figure, label, split, metric, values):
    rows_md.append((figure, label, split, metric, len(values), statistics.mean(values), min(values), max(values)))


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def marker(ax, x, y, color, symmetric, size=9, zorder=3):
    ax.plot(x, y, "o", ms=size, color=color, mfc=color if symmetric else "white", mew=2, zorder=zorder)


# ---------------------------------------------------------------- 1. model comparison
def model_comparison():
    exp2 = json.loads(EXPERIMENT2.read_text())
    models = [  # label, family, symmetric, {split: per-seed scores}
        ("DeepONet, Exp. 2 (67K)", DEEPONET, False,
         {s: [{k: exp2[s][k]["mean"] for k in METRICS}] for s in SPLIT_NAME}),
        ("DeepONet, geometry (3.2M)", DEEPONET, False, {s: seeds("round5", "geometry-large", s) for s in SPLIT_NAME}),
        ("DeepONet, plain (3.2M)", DEEPONET, False, {s: seeds("round5", "5b-ladder-l", s) for s in SPLIT_NAME}),
        ("DeepONet, symm. (3.2M)", DEEPONET, True, {s: seeds("round5", "5b-symmetric", s) for s in SPLIT_NAME}),
        ("4R U-Net (Exp. 4)", UNET, False, {s: [score(DATA / "round4" / f"eval-single-{s}" / "metrics.json", key="base_4r")]
                                           for s in SPLIT_NAME}),
        ("Flow on 4R, 8 draws", UNET, False, {s: seeds("round4", "flow", s, ensemble="8") for s in SPLIT_NAME}),
        ("U-Net (5.6M)", UNET, False, {s: seeds("round4", "single", s) for s in SPLIT_NAME}),
        ("U-Net, symm. (5.6M)", UNET, True, {s: seeds("round4", "single-symmetric", s) for s in SPLIT_NAME}),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 5.3), sharey=True, gridspec_kw={"wspace": .1})
    y = np.arange(len(models))[::-1]
    for ax, split in zip(axes, SPLIT_NAME):
        for yi, (label, color, sym, by_split) in zip(y, models):
            v = pct(by_split[split])
            record("model_comparison", label, split, "relative_l2", v)
            if len(v) > 1:
                ax.plot([min(v), max(v)], [yi, yi], color=color, lw=2, alpha=.45, solid_capstyle="round", zorder=2)
            marker(ax, statistics.mean(v), yi, color, sym, size=10)
            ax.annotate(f"{statistics.mean(v):.2f}", (statistics.mean(v), yi), xytext=(0, 10), textcoords="offset points",
                        ha="center", fontsize=14, color=INK2)
        ax.set_title(SPLIT_NAME[split], loc="left", fontweight="bold")
        ax.set_xlabel("Relative L2 error (%)")
        ax.set_xlim(0, None)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [m[0] for m in models])
    axes[0].set_ylim(-.6, len(models) - .3)
    handles = [Line2D([], [], ls="", marker="o", ms=10, color=UNET, mfc=UNET, label="U-Net family"),
               Line2D([], [], ls="", marker="o", ms=10, color=DEEPONET, mfc=DEEPONET, label="DeepONet family"),
               Line2D([], [], ls="", marker="o", ms=10, color=INK2, mfc="white", mew=2, label="unconstrained"),
               Line2D([], [], ls="", marker="o", ms=10, color=INK2, mfc=INK2, label="symmetry built in"),
               Line2D([], [], color=INK2, alpha=.45, lw=2, label="range over 3 seeds")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.45, .0), columnspacing=1.2, handletextpad=.3)
    save(fig, "1_model_comparison")


# ---------------------------------------------------------------- 2. symmetry, paired by seed
def symmetry_pairs():
    pairs = [("DeepONet", DEEPONET, "round5", "5b-ladder-l", "5b-symmetric"),
             ("U-Net", UNET, "round4", "single", "single-symmetric")]
    panels = [("test_extrap", "relative_l2", "Extrap.: rel. L2"),
              ("test_extrap", "edge_relative_l2", "Extrap.: edge"),
              ("test", "relative_l2", "Test: rel. L2")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.9), gridspec_kw={"wspace": .38})
    for ax, (split, metric, title) in zip(axes, panels):
        for i, (name, color, root, base, sym) in enumerate(pairs):
            a, b = pct(seeds(root, base, split), metric), pct(seeds(root, sym, split), metric)
            record("symmetry_pairs", name + " unconstrained", split, metric, a)
            record("symmetry_pairs", name + " symmetric", split, metric, b)
            x0, x1 = 2 * i, 2 * i + 1
            for va, vb in zip(a, b):
                ax.plot([x0, x1], [va, vb], color=color, lw=1.5, alpha=.55, zorder=2)
                marker(ax, x0, va, color, False, size=8)
                marker(ax, x1, vb, color, True, size=8)
            change = 100 * (statistics.mean(b) / statistics.mean(a) - 1)
            ax.annotate(f"{change:+.0f}%", ((x0 + x1) / 2, max(max(a), max(b))), xytext=(0, 10),
                        textcoords="offset points", ha="center", fontsize=16, fontweight="bold", color=INK)
        ax.set_xticks([.5, 2.5], ["DeepONet", "U-Net"], fontsize=15)
        ax.tick_params(axis="x", length=0)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        ax.set_xlim(-.5, 3.5)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(axis="x", visible=False)
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + .12 * (hi - lo))
    axes[0].set_ylabel("Error (%)")
    handles = [Line2D([], [], ls="", marker="o", ms=10, color=INK2, mfc="white", mew=2, label="unconstrained"),
               Line2D([], [], ls="", marker="o", ms=10, color=INK2, mfc=INK2, label="symmetry built in"),
               Line2D([], [], color=INK2, alpha=.55, lw=1.5, label="one seed")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, .03), columnspacing=1.2, handletextpad=.3)
    save(fig, "2_symmetry_pairs")


# ---------------------------------------------------------------- 3. data efficiency
def data_efficiency():
    series = [  # label, color, symmetric, root, stem, {fraction: tag}
        ("U-Net", UNET, False, "round4", "single", {.1: "-f0.1", .25: "-f0.25", .5: "-f0.5", 1: ""}),
        ("U-Net, sym.", UNET, True, "round4", "single-symmetric", {.5: "-f0.5", 1: ""}),
        ("DeepONet", DEEPONET, False, "round5", "geometry-large", {.1: "-f0.1", .25: "-f0.25", .5: "-f0.5", 1: ""}),
        ("DeepONet, sym.", DEEPONET, True, "round5", "5b-symmetric", {.25: "-f0.25", .5: "-f0.5", 1: ""}),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), gridspec_kw={"wspace": .32})
    for ax, split in zip(axes, SPLIT_NAME):
        for label, color, sym, root, stem, fractions in series:
            xs, means = [], []
            for f, tag in fractions.items():
                v = pct(seeds(root, stem, split, tag=tag))
                record("data_efficiency", f"{label} {int(100 * f)}%", split, "relative_l2", v)
                xs.append(100 * f)
                means.append(statistics.mean(v))
                if len(v) > 1:
                    ax.plot([100 * f] * 2, [min(v), max(v)], color=color, lw=2, alpha=.45, zorder=2)
            ax.plot(xs, means, color=color, ls="-" if sym else "--", lw=2, zorder=2)
            for x, m in zip(xs, means):
                marker(ax, x, m, color, sym, size=9)
        ax.set_xscale("log")
        ax.set_xticks([10, 25, 50, 100], ["10%", "25%", "50%", "100%"])
        ax.minorticks_off()
        ax.set_ylabel("Relative L2 error (%)")
        ax.set_title(SPLIT_NAME[split], loc="left", fontweight="bold")
    handles = [Line2D([], [], color=c, ls="-" if s else "--", marker="o", ms=9, mfc=c if s else "white", mew=2, label=l)
               for l, c, s, *_ in series]
    fig.supxlabel("Share of the 7,048 training designs used", y=-.07, fontsize=17)
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(.5, -.13), columnspacing=1.0, handletextpad=.3, handlelength=1.8)
    save(fig, "3_data_efficiency")


# ---------------------------------------------------------------- 4. the data floor
def error_floor():
    sym = json.loads((DATA / "round5" / "symmetry.json").read_text())
    test = sym["splits"]["test"]
    per = sym["per_design"]["test"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw={"width_ratios": [1, 1.1], "wspace": .85})

    asym = 100 * np.array(per["data_asymmetry"])
    err = 100 * np.array(per["unet/single-seed6180"])
    a.plot(asym, err, "o", ms=4, color=UNET, alpha=.35, mew=0)
    lim = [max(1e-2, asym.min() * .8), max(asym.max(), err.max()) * 1.3]
    a.plot(lim, lim, color=FLOOR, ls=":", lw=2, label="error = asymmetry")
    a.legend(loc="upper left", frameon=False, fontsize=15, handlelength=1.5)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(lim)
    a.set_ylim(.2, 300)
    a.set_xlabel("Data asymmetry (%)")
    a.set_ylabel("U-Net relative L2 error (%)")
    rho = spearmanr(err, asym)[0]
    a.set_title(f"881 test designs, ρ = {rho:.2f}", loc="left", fontweight="bold", fontsize=17)

    floor = 100 * test["data"]["antisymmetric_relative_norm"]["mean"]
    models = [("U-Net, seed 6180", "unet/single-seed6180", UNET, False),
              ("U-Net, seed 6181", "unet/single-seed6181", UNET, False),
              ("U-Net, seed 6182", "unet/single-seed6182", UNET, False),
              ("DeepONet, geometry", "deeponet/geometry-large-seed6180", DEEPONET, False),
              ("DeepONet, plain", "deeponet/5b-ladder-l-seed6180", DEEPONET, False),
              ("DeepONet, POD", "deeponet/pod-seed6180", DEEPONET, False),
              ("DeepONet, symm.", "deeponet/5b-symmetric-seed6180", DEEPONET, True)]
    y = np.arange(len(models))[::-1]
    for yi, (label, key, color, s) in zip(y, models):
        m = test["models"][key]
        es, ea = 100 * m["error_symmetric_relative_norm"]["mean"], 100 * m["error_antisymmetric_relative_norm"]["mean"]
        explained = 100 * m["antisymmetric_part_explained"]
        record("error_floor", label + " symmetric part", "test", "relative_norm", [es])
        record("error_floor", label + " antisymmetric part", "test", "relative_norm", [ea])
        b.plot([ea, es], [yi, yi], color=GRID, lw=6, solid_capstyle="round", zorder=1)
        b.plot(ea, yi, "D", ms=9, color=FLOOR, zorder=3)
        marker(b, es, yi, color, s, size=10)
        b.text(2.85, yi, f"{max(explained, 0):.0f}%", ha="center", va="center", fontsize=15, color=INK2)
    record("error_floor", "data asymmetry (floor)", "test", "relative_norm", [floor])
    b.axvline(floor, color=FLOOR, ls=":", lw=2, zorder=0)
    b.text(floor - .04, len(models) - .2, f"data\n{floor:.2f}%", ha="right", va="bottom", fontsize=15, color=INK2)
    b.text(2.85, len(models) - .2, "anti-sym.\nlearned", ha="center", va="bottom", fontsize=15, color=INK2)
    b.set_yticks(y, [m[0] for m in models])
    b.set_xlim(0, 3.1)
    b.set_xticks([0, 1, 2])
    b.set_ylim(-.6, len(models) + 1.1)
    b.set_xlabel("Error component (%)")
    b.grid(axis="y", visible=False)
    handles = [Line2D([], [], ls="", marker="D", ms=9, color=FLOOR, label="antisymmetric part"),
               Line2D([], [], ls="", marker="o", ms=10, color=INK2, mfc="white", mew=2, label="symmetric part")]
    b.legend(handles=handles, loc="upper center", bbox_to_anchor=(.3, -.16), ncol=2, frameon=False, columnspacing=1, handletextpad=.2)
    b.set_title("Error split (test)", loc="left", fontweight="bold", fontsize=17)
    save(fig, "4_error_floor")


# ---------------------------------------------------------------- 0. the task
def task_figure():
    """Schematic of the four design inputs, next to one stored target field (test row 5).

    The field panels are cropped from the dataset-examples figure of the PCA + GP run, so no data
    file is read here."""
    from PIL import Image
    examples = np.asarray(Image.open(HERE.parent / "results/pca_gp/11601747/dataset-examples.png").convert("RGB"))
    ey, ez = examples[71:345, 60:584], examples[71:345, 653:1177]  # plot areas of the first row (y/h, z/h axes)

    fig = plt.figure(figsize=(10, 4.4))
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1], wspace=.08, hspace=.32)
    ax = fig.add_subplot(grid[:, 0])
    copper, board, ground = "#b87333", "#dfe6d6", "#555555"
    ax.add_patch(plt.Rectangle((-5, -.25), 10, .25, color=ground))
    ax.add_patch(plt.Rectangle((-5, 0), 10, 1, color=board))
    ax.add_patch(plt.Rectangle((-1.2, 1), 2.4, .35, color=copper))
    ax.add_patch(plt.Rectangle((-5, -.25), 10, 4.1, fill=False, ls="--", lw=1.5, ec=INK2))
    arrow = dict(arrowstyle="<->", color=INK, lw=1.6, shrinkA=0, shrinkB=0)
    ax.annotate("", (-3.6, 0), (-3.6, 1), arrowprops=arrow)
    ax.text(-3.4, .5, "$h$", va="center", fontsize=18, style="italic")
    ax.annotate("", (-1.2, 1.75), (1.2, 1.75), arrowprops=arrow)
    ax.text(0, 1.9, "$w$", ha="center", va="bottom", fontsize=18, style="italic")
    ax.annotate("", (1.55, 1), (1.55, 1.35), arrowprops=dict(arrow, arrowstyle="-"))
    ax.text(1.75, 1.17, "$t$", va="center", fontsize=18, style="italic")
    ax.text(3.2, .5, r"$\varepsilon_r$", ha="center", va="center", fontsize=18, style="italic")
    ax.text(0, -.55, "ground plane", ha="center", va="top", fontsize=15, color=INK2)
    ax.text(-4.8, 3.6, "field window (y, z)\n64 × 128 grid", va="top", fontsize=15, color=INK2)
    ax.text(2.4, 2.4, "trace", fontsize=15, color=copper, fontweight="bold")
    ax.set_xlim(-5.3, 5.3)
    ax.set_ylim(-1.2, 4.1)
    ax.set_aspect("equal")
    ax.axis("off")
    for row, (img, name) in enumerate(((ey, "Ey: odd in y"), (ez, "Ez: even in y"))):
        a = fig.add_subplot(grid[row, 1])
        a.imshow(img, extent=(-7, 7, 0, 8), aspect="auto")
        a.set_xticks([])
        a.set_yticks([])
        a.grid(False)
        for spine in a.spines.values():
            spine.set_visible(True)
            spine.set_color(INK2)
        a.set_title(name, loc="left", fontsize=16, fontweight="bold")
    save(fig, "0_task")


# ---------------------------------------------------------------- 5. architectures
def architectures():
    """Schematics of the three model families, drawn from the code:
    U-Net: experiments/remaining/models.py ConditionalUNet (channels 36/72/144/144, attention at 8 x 16,
    design MLP added to the time embedding of every residual block); regression input planes from
    experiments-round-2/support.py PositionUNet. Residual generative arms: experiments-round-4.
    DeepONet: experiments-round-5/common.py (branch MLP on the 4 inputs, trunk MLP on pixel features,
    u_c = sum_k b_ck t_ck / sqrt(rank) + bias_c)."""
    blue, blue_l, orange, orange_l, grey_l = UNET, "#d9e8fb", DEEPONET, "#fde4d7", "#eeeeee"
    fig = plt.figure(figsize=(10, 5.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec=None, size=13, weight="normal"):
        ax.add_patch(matplotlib.patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                                       fc=fc, ec=ec or fc, lw=1.5))
        if text:
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, fontweight=weight,
                    linespacing=1.15)

    def arrow(x0, y0, x1, y1, style="-|>", ls="-", color=INK2):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle=style, color=color, lw=1.6, ls=ls,
                                                            shrinkA=0, shrinkB=0, mutation_scale=14))

    # (a) U-Net
    ax.text(0, 5.5, "(a) U-Net regression (5.6M): an image-to-image network", fontsize=16, fontweight="bold",
            va="center")
    box(0, 3.95, 1.25, 1.0, "4 input planes\n64 × 128\n(y, z position\n+ 2 zero planes)", grey_l, size=12)
    xs = [1.65, 2.35, 3.05, 3.75, 4.45, 5.15, 5.85]
    levels = [0, 1, 2, 3, 2, 1, 0]
    tops = [5.0 - .25 * l for l in levels]
    heights = [1.1 * .74 ** l for l in levels]
    for i, (x, t, h, l) in enumerate(zip(xs, tops, heights, levels)):
        box(x, t - h, .42, h, "", blue if l == 3 else blue_l, ec=blue)
        if i < 6:
            arrow(x + .42, t - h / 2, xs[i + 1], tops[i + 1] - heights[i + 1] / 2)
    for l in range(3):  # skip connections
        y = tops[l] + .1
        arrow(xs[l] + .21, tops[l], xs[l] + .21, y, style="-")
        arrow(xs[l] + .21, y, xs[6 - l] + .21, y, ls="--", color=blue)
        arrow(xs[6 - l] + .21, y, xs[6 - l] + .21, tops[6 - l])
    ax.text(6.35, 5.1, "skip\nconnections", ha="left", va="center", fontsize=12, color=blue)
    arrow(1.25, 4.45, xs[0], 4.45)
    ax.text(1.86, tops[0] - heights[0] - .06, "64×128, 36 ch", ha="center", va="top", fontsize=11, color=INK2)
    bottom = tops[3] - heights[3]
    ax.text(3.68, bottom - .06, "8×16, 144 ch\n+ self-attention", ha="right", va="top", fontsize=11, color=INK2)
    arrow(6.27, 4.4, 6.6, 4.4)
    box(6.6, 3.95, 1.05, .9, "$E_y, E_z$\n64 × 128", grey_l, size=13)
    box(7.95, 4.25, 2.05, .6, "design x =\n(h, w/h, t, $\\varepsilon_r$)", grey_l, size=12)
    ax.text(8.97, 4.12, "MLP → 144-d vector,\nadded in every\nresidual block", ha="center", va="top", fontsize=12,
            color=INK2)
    arrow(7.95, 4.55, 7.8, 4.55, style="-")
    arrow(7.8, 4.55, 7.8, 3.5, style="-", ls="--", color=blue)
    arrow(7.8, 3.5, 3.96, 3.5, style="-", ls="--", color=blue)
    arrow(3.96, 3.5, 3.96, bottom, color=blue)

    # (b) residual diffusion / flow matching
    ax.text(0, 3.05, "(b) Diffusion / flow matching: generate a correction r to the frozen 4R U-Net",
            fontsize=16, fontweight="bold", va="center")
    box(0, 2.0, .95, .65, "noise", grey_l)
    box(1.25, 1.95, 2.75, .75, "U-Net as in (a), input =\nnoisy r + 4R prediction", blue_l, ec=blue, size=12)
    ax.text(2.62, 1.88, "20 DDIM / Euler steps", ha="center", va="top", fontsize=12, color=INK2)
    box(4.3, 2.0, .55, .65, "r", grey_l)
    box(5.15, 2.0, 1.9, .65, "+ 4R prediction", grey_l, size=12)
    box(7.35, 2.0, 2.65, .65, "field u; mean of\nK = 8 draws", grey_l, size=12)
    for x0, x1 in ((.95, 1.25), (4.0, 4.3), (4.85, 5.15), (7.05, 7.35)):
        arrow(x0, 2.325, x1, 2.325)

    # (c) DeepONet
    ax.text(0, 1.35, "(c) DeepONet (3.2M): basis functions of (y, z), weighted by the design",
            fontsize=16, fontweight="bold", va="center")
    box(0, 0.45, 1.8, .6, "design x (4)", grey_l, size=12)
    box(2.1, 0.45, 1.75, .6, "branch MLP\n512 × 6", orange_l, ec=orange, size=12)
    box(4.15, 0.45, 1.3, .6, "$b_1 \\ldots b_{256}$", grey_l, size=13)
    box(0, -0.4, 1.8, .6, "pixel (y, z) or\n11 geometry features", grey_l, size=11)
    box(2.1, -0.4, 1.75, .6, "trunk MLP\n512 × 6", orange_l, ec=orange, size=12)
    box(4.15, -0.4, 1.3, .6, "$t_1 \\ldots t_{256}$", grey_l, size=13)
    for y in (.75, -.1):
        arrow(1.8, y, 2.1, y)
        arrow(3.85, y, 4.15, y)
        arrow(5.45, y, 5.8, .325)
    box(5.8, 0.02, 1.6, .6, "$\\sum_k b_k\\, t_k(y, z)$", orange_l, ec=orange, size=13)
    arrow(7.4, .325, 7.7, .325)
    box(7.7, 0.02, 2.3, .6, "$E_y, E_z$ at (y, z),\nfor all 8,192 pixels", grey_l, size=12)
    ax.set_ylim(-.45, 5.7)
    fig.set_size_inches(10, 6.15)
    save(fig, "5_architectures")


def write_numbers():
    lines = ["# Numbers behind the poster figures", "",
             "Relative errors in percent of the field norm (mean, min and max over the listed training seeds). "
             "Generated by `make_figures.py` from the frozen evaluation files.", "",
             "| Figure | Series | Split | Metric | Seeds | Mean | Min | Max |", "|---|---|---|---|---:|---:|---:|---:|"]
    for fig, label, split, metric, n, mean, lo, hi in rows_md:
        lines.append(f"| {fig} | {label} | {split} | {metric} | {n} | {mean:.3f} | {lo:.3f} | {hi:.3f} |")
    (OUT / "numbers.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    task_figure()
    model_comparison()
    symmetry_pairs()
    data_efficiency()
    error_floor()
    architectures()
    write_numbers()
    print("wrote", sorted(p.name for p in OUT.iterdir()))
