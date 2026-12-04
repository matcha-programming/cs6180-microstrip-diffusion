"""DeepONet variants for the microstrip field task, trained under the Round 3/4 protocol.

Nothing here modifies frozen code: the Round 2 data loader and the original metric implementation
are imported unchanged, and the Round 3 learning-rate schedule is reused as is.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
for folder in (ROOT / "experiments-round-2", ROOT / "experiments-round-3"):
    if str(folder) not in sys.path:
        sys.path.append(str(folder))

from support import (FieldData, dump, metrics, provenance as round2_provenance, save_checkpoint, setup, sha,  # noqa: E402
                     summarize, sync, tensors)
from schedules import NAMES, Schedule, ScheduleSpec  # noqa: E402

DEFAULT_DATA = "/courses/CS6180.202710/shared/final_proj_emfield/em2d_task.h5"
METRICS = ("relative_l2", "edge_relative_l2", "gradient_relative_l2", "masked_mse")
# Scaling of the four design inputs, from the dataset attributes x_lo / x_hi (checked in train.py).
X_LO = (0.05, -0.69314718, 0.012, 2.8)
X_HI = (0.8, 1.09861229, 0.035, 4.5)
COORDINATE_SCALE = 8.0  # |y/h| <= 7.5 and 0 <= z/h <= 8 in this dataset

# Screening configurations. Width and depth refer to the hidden layers of each sub-network;
# rank is the number of basis functions per field channel.
CONFIGS = {
    # The executed Experiment 2 architecture, retrained under the Round 3/4 protocol.
    "plain-small": dict(features="plain", style="mlp", width=128, depth=2, rank=64),
    "plain": dict(features="plain", style="mlp", width=256, depth=4, rank=128),
    # Scale 2 was the validation choice (at the edge of its search grid) in job 11603443.
    "fourier": dict(features="fourier", style="mlp", width=256, depth=4, rank=128, fourier_scale=2.0),
    "geometry": dict(features="geometry", style="mlp", width=256, depth=4, rank=128),
    "geometry-modified": dict(features="geometry", style="modified", width=256, depth=4, rank=128),
    "geometry-large": dict(features="geometry", style="mlp", width=512, depth=6, rank=256),
    "pod": dict(features="none", style="pod", width=256, depth=4, rank=128),
}

# Round 5b: find where the plain DeepONet overfits (capacity ladder), then regularize the large
# rung. Training-loss pixels are sampled (2,048 of 8,192 per design and step, with replacement)
# so the large rungs fit in a job; validation always uses every pixel. Keys besides the network
# ones override train.py defaults: pixels, weight_decay, epochs.
_LADDER = dict(features="plain", style="mlp", pixels=2048)
_LARGE = dict(_LADDER, width=512, depth=6, rank=256)
CONFIGS.update({
    "5b-ladder-s": dict(_LADDER, width=128, depth=4, rank=64),
    "5b-ladder-m": dict(_LADDER, width=256, depth=4, rank=128),
    "5b-ladder-l": dict(_LARGE),
    "5b-ladder-xl": dict(_LADDER, width=1024, depth=4, rank=256),
    "5b-wd1e-3": dict(_LARGE, weight_decay=1e-3),
    "5b-wd1e-2": dict(_LARGE, weight_decay=1e-2),
    "5b-dropout": dict(_LARGE, branch_dropout=0.1),
    "5b-short": dict(_LARGE, epochs=150),
    "5b-symmetric": dict(_LARGE, symmetric=True),
    # Diagnostic for plain-small: the first-screen network without the 1/sqrt(rank) output scale.
    "5b-small-unscaled": dict(features="plain", style="mlp", width=128, depth=2, rank=64, rank_scale=False),
})
SCREENS = {"round5": ("plain-small", "plain", "fourier", "geometry", "geometry-modified", "geometry-large", "pod"),
           "round5b": tuple(k for k in CONFIGS if k.startswith("5b-"))}
TRAINING_KEYS = ("pixels", "weight_decay", "epochs")


def provenance(device):
    result = round2_provenance(device)
    folder = Path(__file__).parent
    result["source_sha256"].update({str(p.relative_to(ROOT)): sha(p) for p in folder.glob("*.py")})
    result["source_sha256"]["experiments-round-3/schedules.py"] = sha(ROOT / "experiments-round-3/schedules.py")
    return result


class GridData:
    """FieldData for the authorized splits, copied once to the device for full-grid training."""

    def __init__(self, path, allowed, device):
        self.fields = FieldData(path, allowed)
        self.splits, self.sample_ids, self.arrays = self.fields.splits, self.fields.sample_ids, self.fields.arrays
        self.device = torch.device(device)
        self.gpu = {k: torch.as_tensor(self.arrays[k], device=self.device)
                    for k in ("x", "u", "mask", "y_over_h", "z_over_h")}

    def local(self, rows):
        return self.fields.local(rows)

    def batch(self, rows):
        ids = torch.as_tensor(self.local(rows), device=self.device)
        return {k: v[ids] for k, v in self.gpu.items()}

    def statistics(self):
        return self.fields.statistics()

    def split_hashes(self):
        return self.fields.split_hashes()


def subset_rows(rows, fraction, seed=2026):
    """A fixed subset of the training rows. Subsets are nested: a smaller fraction is a prefix of the
    same permutation, so 25% of the designs are contained in the 50% subset. Same rule as Round 4."""
    if fraction >= 1:
        return rows
    order = np.random.default_rng(seed).permutation(rows)
    return np.sort(order[:max(1, math.ceil(fraction * len(rows)))])


def raw_design(x):
    """Undo the dataset's [-1, 1] scaling: returns h (mm), w/h, t (mm), eps_r."""
    lo, hi = x.new_tensor(X_LO), x.new_tensor(X_HI)
    v = lo + (x + 1) / 2 * (hi - lo)
    return v[:, 0], v[:, 1].exp(), v[:, 2], v[:, 3]


def grid_coordinates(batch):
    """(B, 64*128, 2) physical coordinates (y/h, z/h); row-major over (z, y) like the field arrays."""
    y, z = batch["y_over_h"], batch["z_over_h"]
    b = len(y)
    yy = y[:, None, :].expand(b, z.shape[1], y.shape[1])
    zz = z[:, :, None].expand(b, z.shape[1], y.shape[1])
    return torch.stack((yy, zz), dim=-1).reshape(b, -1, 2)


def geometry_features(coords, x):
    """Trace-relative coordinates for every pixel.

    The trace spans |y/h| <= w/(2h) and 1 <= z/h <= 1 + t/h (the substrate top is z/h = 1). The
    features are the signed horizontal distance to the nearest trace edge, heights relative to
    the substrate top and the trace top, an above-substrate indicator (the dielectric interface,
    where E_z jumps), and the log distance and direction to the nearest trace corner, where the
    field is singular. Everything is computed from the four design inputs and the coordinates.
    """
    h, w_over_h, t, _ = raw_design(x)
    half = (w_over_h / 2)[:, None]
    top = (1 + t / h)[:, None]
    y, z = coords[..., 0], coords[..., 1]
    ay = y.abs()
    dy = ay - half
    dz_bottom, dz_top = z - 1, z - top
    above = (z > 1).to(coords.dtype)
    corner_z = torch.where((z - 1).abs() <= (z - top).abs(), torch.ones_like(z), top.expand_as(z))
    rz = z - corner_z
    r = (dy.square() + rz.square()).sqrt().clamp_min(1e-4)
    s = COORDINATE_SCALE
    return torch.stack((y / s, z / s, dy / s, dz_bottom / s, dz_top / s, above, (r + 1e-3).log() / 4,
                        dy / r, rz / r, (y / s) * above, dy.clamp(max=0) / s), dim=-1)


GEOMETRY_FEATURES = 11


class Features(nn.Module):
    """Trunk input features: plain coordinates, Gaussian Fourier features, or trace geometry."""

    def __init__(self, kind, fourier_scale=1.0, fourier_count=128, seed=0):
        super().__init__()
        self.kind = kind
        if kind == "fourier":
            g = torch.Generator().manual_seed(seed)
            self.register_buffer("frequencies", torch.randn(fourier_count, 2, generator=g) * fourier_scale)
        self.size = {"plain": 2, "fourier": 2 + 2 * fourier_count, "geometry": GEOMETRY_FEATURES}[kind]

    def forward(self, coords, x):
        scaled = coords / COORDINATE_SCALE
        if self.kind == "plain":
            return scaled
        if self.kind == "fourier":
            phase = 2 * math.pi * scaled @ self.frequencies.T
            return torch.cat((scaled, phase.sin(), phase.cos()), dim=-1)
        return geometry_features(coords, x)


def mlp(inputs, width, depth, outputs, dropout=0.):
    """SiLU MLP. Dropout layers are only inserted when dropout > 0, so the state-dict keys of
    dropout-free networks are unchanged from the first Round 5 screen."""
    layers, size = [], inputs
    for _ in range(depth):
        layers += [nn.Linear(size, width), nn.SiLU()] + ([nn.Dropout(dropout)] if dropout else [])
        size = width
    return nn.Sequential(*layers, nn.Linear(size, outputs))


class DeepONet(nn.Module):
    """Unstacked DeepONet: u_c(y) = sum_k b_ck(x) t_ck(y) + bias_c, on the standardized field.

    style "mlp": independent branch and trunk MLPs (Lu et al. 2021).
    style "modified": the modified DeepONet of Wang, Wang & Perdikaris (2022). Two encoders,
    U from the branch input and V from the trunk input, gate every hidden layer of both
    networks: H <- (1 - Z) * U + Z * V with Z = tanh(W H + b), after a first plain tanh layer.
    Because V depends on the pixel, the branch is evaluated per pixel in this style.

    Round 5b options (defaults reproduce the first screen exactly):
    branch_dropout  dropout after every hidden layer of the branch ("mlp" style only).
    rank_scale      divide the branch-trunk dot product by sqrt(rank) (True in the first screen).
    symmetric       build the mirror symmetry of the microstrip into the output: in field units
                    E_y(-y, z) = -E_y(y, z) and E_z(-y, z) = E_z(y, z). The network is evaluated at
                    (y, z) and (-y, z) and the two outputs are combined. Needs the channel mean and
                    standard deviation (set_standardization), because the symmetry holds for the
                    field, not for the standardized field.
    """

    def __init__(self, features, style="mlp", width=256, depth=4, rank=128, fourier_scale=1.0, seed=0,
                 branch_dropout=0., rank_scale=True, symmetric=False):
        super().__init__()
        if style not in ("mlp", "modified"):
            raise ValueError(style)
        if branch_dropout and style != "mlp":
            raise ValueError("Branch dropout is implemented for the mlp style only")
        self.style, self.rank, self.rank_scale, self.symmetric = style, rank, rank_scale, symmetric
        self.features = Features(features, fourier_scale, seed=seed)
        n = self.features.size
        if symmetric:
            # Standardized E_y offset -mean/std (see forward); filled by set_standardization.
            self.register_buffer("symmetry_offset", torch.full((2,), float("nan")))
        if style == "mlp":
            self.branch = mlp(4, width, depth, 2 * rank, branch_dropout)
            self.trunk = mlp(n, width, depth, 2 * rank)
        else:
            self.encode_u = nn.Linear(4, width)
            self.encode_v = nn.Linear(n, width)
            self.branch_in, self.trunk_in = nn.Linear(4, width), nn.Linear(n, width)
            self.branch_hidden = nn.ModuleList(nn.Linear(width, width) for _ in range(depth - 1))
            self.trunk_hidden = nn.ModuleList(nn.Linear(width, width) for _ in range(depth - 1))
            self.branch_out, self.trunk_out = nn.Linear(width, 2 * rank), nn.Linear(width, 2 * rank)
        self.bias = nn.Parameter(torch.zeros(2))

    def set_standardization(self, mean, std):
        if self.symmetric:
            mean, std = torch.as_tensor(mean).reshape(2), torch.as_tensor(std).reshape(2)
            self.symmetry_offset.copy_(torch.stack((-mean[0] / std[0], torch.zeros_like(mean[0]))))

    def forward(self, x, coords):
        """x: (B, 4); coords: (B, P, 2) physical (y/h, z/h). Returns (B, 2, P) standardized field."""
        if not self.symmetric:
            return self.unconstrained(x, coords)
        if torch.isnan(self.symmetry_offset).any():
            raise RuntimeError("Call set_standardization before using a symmetric model")
        out = self.unconstrained(x, coords)
        mirrored = self.unconstrained(x, coords * coords.new_tensor([-1., 1.]))
        # Field p = o * s + m. Antisymmetric E_y: (p(y) - p(-y)) / 2 = s (o(y) - o(-y)) / 2, which in
        # standardized units is (o(y) - o(-y)) / 2 - m / s. Symmetric E_z: (o(y) + o(-y)) / 2.
        ey = (out[:, 0] - mirrored[:, 0]) / 2 + self.symmetry_offset[0]
        ez = (out[:, 1] + mirrored[:, 1]) / 2
        return torch.stack((ey, ez), dim=1)

    def unconstrained(self, x, coords):
        feats = self.features(coords, x)
        b, p = coords.shape[:2]
        if self.style == "mlp":
            branch = self.branch(x).reshape(b, 1, 2, self.rank)
            trunk = self.trunk(feats).reshape(b, p, 2, self.rank)
        else:
            act = torch.tanh  # as in the paper; the gate mixes U and V
            u = act(self.encode_u(x))[:, None]
            v = act(self.encode_v(feats))
            hb = act(self.branch_in(x))[:, None]
            ht = act(self.trunk_in(feats))
            for lb, lt in zip(self.branch_hidden, self.trunk_hidden):
                zb, zt = act(lb(hb)), act(lt(ht))
                hb, ht = (1 - zb) * u + zb * v, (1 - zt) * u + zt * v
            branch = self.branch_out(hb).reshape(b, p, 2, self.rank)
            trunk = self.trunk_out(ht).reshape(b, p, 2, self.rank)
        dot = (branch * trunk).sum(-1)
        if self.rank_scale:
            dot = dot / math.sqrt(self.rank)
        return dot.transpose(1, 2) + self.bias[None, :, None]


class PODDeepONet(nn.Module):
    """POD-DeepONet (Lu et al. 2022): the trunk is a fixed basis of training-field POD modes.

    u_c = mean_c + sum_k b_ck(x) phi_ck, with phi the leading right singular vectors of the
    standardized training fields per channel (masked pixels zero). The modes live on the 64 x 128
    pixel grid, so unlike the coordinate trunks this model is tied to the dataset grid.
    """

    def __init__(self, width=256, depth=4, rank=128, pixels=64 * 128):
        super().__init__()
        self.rank = rank
        self.branch = mlp(4, width, depth, 2 * rank)
        self.register_buffer("mean", torch.zeros(2, pixels))
        self.register_buffer("modes", torch.zeros(2, rank, pixels))
        self.register_buffer("scale", torch.ones(2, rank))

    @torch.no_grad()
    def fit_basis(self, fields):
        """fields: (N, 2, P) standardized training fields with masked pixels already zero."""
        fields = fields.double()
        if len(fields) < self.rank:
            raise ValueError("POD rank exceeds the number of training designs")
        for c in range(2):
            a = fields[:, c]
            mean = a.mean(0)
            centered = a - mean
            gram = centered @ centered.T
            values, vectors = torch.linalg.eigh(gram)
            order = values.argsort(descending=True)[:self.rank]
            values, vectors = values[order].clamp_min(1e-12), vectors[:, order]
            modes = (centered.T @ vectors) / values.sqrt()
            self.mean[c] = mean.float()
            self.modes[c] = modes.T.float()
            # Coefficient scale per mode, so the branch predicts O(1) numbers.
            self.scale[c] = (values / len(a)).sqrt().float()
        return self.scale

    def forward(self, x, coords=None):
        b = len(x)
        coefficients = self.branch(x).reshape(b, 2, self.rank) * self.scale
        return torch.einsum("bck,ckp->bcp", coefficients, self.modes) + self.mean


def build(config, seed=0, mean=None, std=None):
    """The network of one configuration. Symmetric models also need the field mean and std."""
    if config["style"] == "pod":
        if config.get("symmetric") or config.get("branch_dropout"):
            raise ValueError("POD configurations support neither symmetry nor dropout")
        return PODDeepONet(config["width"], config["depth"], config["rank"])
    model = DeepONet(config["features"], config["style"], config["width"], config["depth"], config["rank"],
                     config.get("fourier_scale", 1.0), seed=seed, branch_dropout=config.get("branch_dropout", 0.),
                     rank_scale=config.get("rank_scale", True), symmetric=config.get("symmetric", False))
    if model.symmetric:
        if mean is None:
            raise ValueError("A symmetric model needs the field mean and std")
        model.set_standardization(mean, std)
    return model


def predict_standardized(model, batch):
    """(B, 2, 64, 128) standardized prediction on every pixel of the design's grid."""
    b = len(batch["x"])
    out = model(batch["x"], grid_coordinates(batch))
    return out.reshape(b, 2, 64, 128)


def predict_pixels(model, batch, index):
    """(B, 2, P) standardized prediction at flat pixel indices index (B, P) of each design's grid."""
    if isinstance(model, PODDeepONet):
        return model(batch["x"]).gather(2, index[:, None].expand(-1, 2, -1))
    coords = grid_coordinates(batch).gather(1, index[..., None].expand(-1, -1, 2))
    return model(batch["x"], coords)


def to_field(standardized, batch, mean, std, clamp=True):
    field = standardized * std + mean
    if clamp:
        field = field.clamp(-1, 1)
    return field.masked_fill(batch["mask"][:, None], 0)


def records(predictions, rows, data):
    result = []
    for prediction, row, local in zip(predictions, rows, data.local(rows)):
        a = data.arrays
        result.append({"row_index": int(row), "sample_id": int(data.sample_ids[row]),
                       **metrics.design_metrics(prediction, a["u"][local], a["mask"][local],
                                                a["y_over_h"][local], a["z_over_h"][local])})
    return result


@torch.inference_mode()
def predict_rows(model, data, rows, mean, std, batch_size=32):
    model.eval()
    out = []
    for start in range(0, len(rows), batch_size):
        batch = data.batch(rows[start:start + batch_size])
        out.append(to_field(predict_standardized(model, batch), batch, mean, std))
    return torch.cat(out)


@torch.inference_mode()
def validation_mse(model, data, rows, mean, std, batch_size=32):
    """Global masked MSE in field units over all valid pixels of the given designs (selection metric)."""
    model.eval()
    squared, count = 0., 0
    for start in range(0, len(rows), batch_size):
        batch = data.batch(rows[start:start + batch_size])
        prediction = to_field(predict_standardized(model, batch), batch, mean, std)
        valid = (~batch["mask"])[:, None]
        squared += float(((prediction - batch["u"]).square() * valid).double().sum())
        count += int(valid.sum()) * 2
    return squared / count


def full_scores(model, data, rows, mean, std, batch_size=32):
    prediction = predict_rows(model, data, rows, mean, std, batch_size).cpu().numpy()
    recs = records(prediction, rows, data)
    result = {k: float(np.mean([r[k] for r in recs])) for k in METRICS}
    result["masked_mse_global"] = validation_mse(model, data, rows, mean, std, batch_size)
    result["designs"] = len(rows)
    return result, recs, prediction
