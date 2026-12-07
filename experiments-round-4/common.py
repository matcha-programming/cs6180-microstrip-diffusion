"""Shared helpers for residual learning on top of the frozen 4R U-Net.

Nothing here modifies frozen code: the Round 2 helpers, the legacy U-Net and the
metric implementation are imported unchanged.
"""
from __future__ import annotations

from pathlib import Path
import sys

import h5py
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT / "experiments-round-2", ROOT / "experiments-round-3"):
    if str(folder) not in sys.path:
        sys.path.append(str(folder))

from support import (FieldData, dump, initial_noise, legacy, make_model, masked_epsilon_objective,  # noqa: E402
                     metrics, provenance as round2_provenance, save_checkpoint, setup, sha, summarize,
                     sync, tensors, validation_rows)
from schedules import NAMES, Schedule, ScheduleSpec  # noqa: E402

DEFAULT_DATA = "/courses/CS6180.202710/shared/final_proj_emfield/em2d_task.h5"
DEFAULT_BASE_CHECKPOINT = ROOT / "results/unet_regression/11604740/best-regression.pt"
METRICS = ("relative_l2", "edge_relative_l2", "gradient_relative_l2", "masked_mse")


def provenance(device):
    result = round2_provenance(device)
    folder = Path(__file__).parent
    result["source_sha256"].update({str(p.relative_to(ROOT)): sha(p) for p in folder.glob("*.py")})
    result["source_sha256"]["experiments-round-3/schedules.py"] = sha(ROOT / "experiments-round-3/schedules.py")
    return result


def load_base_model(path, device):
    """Load the 4R EMA weights into the state-dict-compatible Round 2 position U-Net."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]
    if cfg.get("experiment") != "4R":
        raise ValueError("The base model must be the deterministic 4R U-Net")
    model = make_model("paired", cfg["base"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval().requires_grad_(False)
    mean, std = tensors(cfg["target_mean"], cfg["target_std"], device)
    return model, mean, std, checkpoint


@torch.inference_mode()
def predict_base(model, x, mask, mean, std):
    """Exactly the 4R evaluation transform: zero field planes, t = 0, clip to [-1, 1], zero masked pixels."""
    zeros = torch.zeros((len(x), 2, 64, 128), device=x.device)
    t = torch.zeros(len(x), device=x.device, dtype=torch.long)
    field = (model(zeros, t, x) * std + mean).clamp(-1, 1)
    return field.masked_fill(mask[:, None], 0)


class ResidualData:
    """FieldData plus the frozen 4R prediction for the same authorized rows."""

    def __init__(self, data_path, base_path, allowed=("train", "val"), check_data_hash=True):
        self.fields = FieldData(data_path, allowed)
        with h5py.File(base_path, "r") as f:
            if check_data_hash and f.attrs["data_sha256"] != sha(data_path):
                raise ValueError("Base predictions were made from a different dataset file")
            if f["u_base"].shape[0] != len(self.fields.sample_ids):
                raise ValueError("Base predictions must cover every design")
            self.base = f["u_base"][self.fields.rows].astype(np.float32)
            self.base_attrs = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in f.attrs.items()}
        self.base[np.broadcast_to(self.fields.arrays["mask"][:, None], self.base.shape)] = 0
        self.splits = self.fields.splits
        self.sample_ids = self.fields.sample_ids
        self.arrays = self.fields.arrays

    def local(self, rows):
        return self.fields.local(rows)

    def batch(self, rows, device):
        ids = self.local(rows)
        out = self.fields.batch(rows, device)
        out["base"] = torch.as_tensor(self.base[ids], device=device)
        return out

    def statistics(self, kind):
        """Per-channel mean/std over valid training pixels of the field ("field") or of u − u_base ("residual")."""
        total = np.zeros(2, dtype=np.float64)
        square = total.copy()
        count = 0
        for start in range(0, len(self.splits["train"]), 64):
            ids = self.local(self.splits["train"][start:start + 64])
            a = self.arrays["u"][ids].astype(np.float64)
            if kind == "residual":
                a = a - self.base[ids]
            elif kind != "field":
                raise ValueError(kind)
            valid = (~self.arrays["mask"][ids])[:, None]
            total += (a * valid).sum(axis=(0, 2, 3))
            square += (a * a * valid).sum(axis=(0, 2, 3))
            count += valid.sum()
        mean = total / count
        std = np.sqrt(np.maximum(square / count - mean * mean, 1e-12))
        return mean.astype(np.float32), std.astype(np.float32)


def records(predictions, rows, data):
    result = []
    for prediction, row, local in zip(predictions, rows, data.local(rows)):
        a = data.arrays
        result.append({"row_index": int(row), "sample_id": int(data.sample_ids[row]),
                       **metrics.design_metrics(prediction, a["u"][local], a["mask"][local],
                                                a["y_over_h"][local], a["z_over_h"][local])})
    return result


class Residual:
    """Maps between standardized residuals and fields for one frozen base and one set of statistics."""

    def __init__(self, field_mean, field_std, residual_mean, residual_std):
        self.field_mean, self.field_std = field_mean, field_std
        self.mean, self.std = residual_mean, residual_std

    def condition(self, batch):
        valid = (~batch["mask"])[:, None]
        return ((batch["base"] - self.field_mean) / self.field_std) * valid

    def target(self, batch):
        valid = (~batch["mask"])[:, None]
        return ((batch["u"] - batch["base"] - self.mean) / self.std) * valid

    def field(self, standardized, batch, clamp=True):
        field = standardized * self.std + self.mean + batch["base"]
        if clamp:
            field = field.clamp(-1, 1)
        return field.masked_fill(batch["mask"][:, None], 0)


class Direct:
    """The Residual interface for a model that never sees the 4R base.

    The condition planes are zero and the target is the standardized field itself, so a network
    trained through this transform learns the field from the design parameters alone.
    """

    def __init__(self, field_mean, field_std):
        self.field_mean, self.field_std = field_mean, field_std
        self.mean, self.std = field_mean, field_std

    def condition(self, batch):
        return torch.zeros_like(batch["u"])

    def target(self, batch):
        valid = (~batch["mask"])[:, None]
        return ((batch["u"] - self.mean) / self.std) * valid

    def field(self, standardized, batch, clamp=True):
        field = standardized * self.std + self.mean
        if clamp:
            field = field.clamp(-1, 1)
        return field.masked_fill(batch["mask"][:, None], 0)


SAMPLERS = ("original", "recompute-eps")


@torch.inference_mode()
def sample_residual(model, batch, sample_ids, seed, transform, alpha, steps, sampler="original"):
    """Deterministic DDIM (eta = 0) on the standardized residual, keyed by sample ID and seed.

    "original" is the frozen direct-diffusion sampler: masked pixels are reset to zero after
    every step, and the clean estimate is clipped so that base + residual stays in [-1, 1], but
    the next step reuses the network's unclipped noise estimate. "recompute-eps" is an
    evaluation-only ablation that re-derives the noise estimate from the clipped clean field
    (docs/validation-audit-20261129.md, item 5). Training is unaffected.
    """
    if sampler not in SAMPLERS:
        raise ValueError(f"Unknown sampler: {sampler}")
    model.eval()
    valid = (~batch["mask"])[:, None]
    condition = transform.condition(batch)
    noisy = initial_noise(sample_ids, seed, batch["x"].device) * valid
    grid = np.linspace(len(alpha) - 1, 0, steps, dtype=np.int64)
    if steps < 2 or steps > len(alpha) or len(np.unique(grid)) != steps:
        raise ValueError("DDIM steps must be between 2 and the number of training timesteps")

    def bounded_clean(clean):
        field = (clean * transform.std + transform.mean + batch["base"]).clamp(-1, 1)
        return (field - batch["base"] - transform.mean) / transform.std

    for i, timestep in enumerate(grid):
        t = torch.full((len(noisy),), int(timestep), device=noisy.device, dtype=torch.long)
        epsilon = model(noisy, t, batch["x"], condition)
        previous = alpha[int(grid[i + 1])] if i + 1 < steps else alpha.new_tensor(1.)
        current = alpha[int(timestep)]
        if sampler == "original":
            noisy = legacy.ddim_update(noisy, epsilon, current, previous, batch["mask"], bounded_clean)
        else:
            clean = bounded_clean((noisy - (1 - current).sqrt() * epsilon) / current.sqrt())
            epsilon = (noisy - current.sqrt() * clean) / (1 - current).sqrt()
            noisy = (previous.sqrt() * clean + (1 - previous).sqrt() * epsilon).masked_fill(batch["mask"][:, None], 0)
    return transform.field(noisy, batch, clamp=False)


@torch.inference_mode()
def sample_flow(model, batch, sample_ids, seed, transform, steps):
    """Residual flow matching: Euler integration of the learned velocity from noise (t=0) to data (t=1).

    Same keyed initial noise and mask handling as the DDPM sampler. The network's sinusoidal time
    embedding receives t * 999 so that its scale matches the DDPM timesteps it was designed for.
    """
    model.eval()
    if steps < 1:
        raise ValueError("Flow sampling needs at least one Euler step")
    valid = (~batch["mask"])[:, None]
    condition = transform.condition(batch)
    x = initial_noise(sample_ids, seed, batch["x"].device) * valid
    for i in range(steps):
        t = torch.full((len(x),), i / steps, device=x.device)
        x = (x + model(x, t * 999, batch["x"], condition) / steps) * valid
    return transform.field(x, batch)


PARITY = (-1., 1.)  # under y -> -y on the centred trace, E_y is odd and E_z is even


def mirror_symmetrize(field):
    """S f = (f + M f) / 2 in field units, where M flips the (mirror-symmetric) y grid and negates E_y."""
    parity = field.new_tensor(PARITY)[None, :, None, None]
    return (field + field.flip(-1) * parity) / 2


def mirror_symmetric_rows(data, rows, tolerance=1e-4):
    """True if every listed design has a mirror-symmetric y grid and mask."""
    ids = data.local(rows)
    y, mask = data.arrays["y_over_h"][ids], data.arrays["mask"][ids]
    return bool(np.abs(y + y[:, ::-1]).max() <= tolerance and (mask == mask[..., ::-1]).all())


def single_output(model, batch, field_mean, field_std, symmetric=False):
    """Unclamped field-unit output of the single-network control (zero field planes, t = 0)."""
    zeros = torch.zeros_like(batch["u"])
    t = torch.zeros(len(zeros), device=zeros.device, dtype=torch.long)
    field = model(zeros, t, batch["x"]) * field_std + field_mean
    return mirror_symmetrize(field) if symmetric else field


@torch.inference_mode()
def predict_single(model, batch, field_mean, field_std, symmetric=False):
    """Single-network control: the 4R recipe (position U-Net, zero field planes, t = 0), no base model.

    With symmetric=True the field is mirror-symmetrized before clamping (the single-symmetric arm).
    Clamping to [-1, 1] and the mirror-symmetric mask keep the symmetry.
    """
    model.eval()
    field = single_output(model, batch, field_mean, field_std, symmetric).clamp(-1, 1)
    return field.masked_fill(batch["mask"][:, None], 0)


@torch.inference_mode()
def predict_regression(model, batch, transform):
    """Arm B: the same network with zero noisy planes and t = 0, predicting the standardized residual."""
    model.eval()
    zeros = torch.zeros_like(batch["base"])
    t = torch.zeros(len(zeros), device=zeros.device, dtype=torch.long)
    return transform.field(model(zeros, t, batch["x"], transform.condition(batch)), batch)


@torch.inference_mode()
def field_scores(predict, data, rows, device, batch_size=16, seeds=(None,)):
    """Mean per-design metrics over seeds, plus the global masked MSE used for selection."""
    per_seed, squared_error, elements = [], 0., 0
    for seed in seeds:
        seed_records = []
        for start in range(0, len(rows), batch_size):
            ids = rows[start:start + batch_size]
            batch = data.batch(ids, device)
            prediction = predict(batch, data.sample_ids[ids], seed)
            valid = (~batch["mask"])[:, None]
            squared_error += float(((prediction - batch["u"]).square() * valid).double().sum())
            elements += int(valid.sum()) * 2
            seed_records.extend(records(prediction.cpu().numpy(), ids, data))
        per_seed.append(seed_records)
    result = {k: float(np.mean([summarize(r)[k]["mean"] for r in per_seed])) for k in METRICS}
    result["masked_mse_global"] = squared_error / elements
    result["designs"] = len(rows)
    return result
