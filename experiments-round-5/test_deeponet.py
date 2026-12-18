"""CPU checks: geometry features, grid layout, POD basis, and an end-to-end smoke run of every configuration."""
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import torch

import choose
import evaluate
import train
from common import (CONFIGS, X_HI, X_LO, DeepONet, PODDeepONet, build, geometry_features, grid_coordinates,
                    predict_standardized, raw_design)

Z = np.concatenate([np.linspace(0, 1, 32) ** 1.5 * .97, 1.23 + (8 - 1.23) * np.sin(np.linspace(0, np.pi / 2, 32))])


def scaled(v):
    lo, hi = np.array(X_LO), np.array(X_HI)
    return 2 * (v - lo) / (hi - lo) - 1


def fixture(path, n=12):
    rng = np.random.default_rng(17)
    raw = np.stack([rng.uniform(.05, .8, n), np.exp(rng.uniform(-.69, 1.09, n)), rng.uniform(.012, .035, n),
                    rng.uniform(2.8, 4.5, n)], axis=1)
    x = scaled(np.stack([raw[:, 0], np.log(raw[:, 1]), raw[:, 2], raw[:, 3]], axis=1)).astype(np.float32)
    y = np.stack([np.linspace(-(w / 2 + 6), w / 2 + 6, 128) for w in raw[:, 1]]).astype(np.float32)
    mask = np.zeros((n, 64, 128), dtype=bool)
    for i in range(n):
        mask[i, 31:33] = np.abs(y[i]) <= raw[i, 1] / 2 + .1
    u = rng.normal(0, .1, (n, 2, 64, 128)).astype(np.float32)
    u[:, 0] += np.tanh(y)[:, None, :] * .3
    u = (u * ~mask[:, None]).clip(-1, 1)
    with h5py.File(path, "w") as f:
        f["x"], f["u"], f["mask"], f["y_over_h"] = x, u, mask, y
        f["z_over_h"] = np.tile(Z.astype(np.float32), (n, 1))
        f.attrs["x_lo"], f.attrs["x_hi"] = np.array(X_LO), np.array(X_HI)
        for name, rows in {"train": np.arange(4), "val": np.arange(4, 8), "test": np.arange(8, 10),
                           "test_extrap": np.arange(10, 12)}.items():
            f[f"split/{name}"] = rows
    return raw


class DeepONetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.data = cls.root / "data.h5"
        cls.raw = fixture(cls.data)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_raw_design_inverts_scaling(self):
        with h5py.File(self.data) as f:
            x = torch.as_tensor(f["x"][:])
        h, w, t, eps = raw_design(x)
        np.testing.assert_allclose(torch.stack((h, w, t, eps), 1).numpy(), self.raw, rtol=1e-4)

    def test_grid_coordinates_match_field_layout(self):
        with h5py.File(self.data) as f:
            batch = {k: torch.as_tensor(f[k][:2]) for k in ("y_over_h", "z_over_h")}
        coords = grid_coordinates(batch).reshape(2, 64, 128, 2)
        self.assertTrue(torch.equal(coords[1, 5, 7], torch.stack((batch["y_over_h"][1, 7], batch["z_over_h"][1, 5]))))

    def test_geometry_features_locate_the_trace(self):
        x = torch.as_tensor(scaled(np.array([[.5, np.log(2.), .025, 3.]])), dtype=torch.float32)
        top = 1 + .025 / .5
        points = torch.tensor([[[1., 1.], [1., top], [0., 4.], [3., .5]]])
        f = geometry_features(points, x)[0]
        self.assertAlmostEqual(float(f[0, 2]), 0., places=5)       # on the edge: dy = 0
        self.assertLess(float(f[0, 6]), -1.5)                      # log distance to corner is small
        self.assertLess(float(f[1, 6]), -1.5)                      # the top corner is a corner too
        self.assertLess(float(f[2, 2]), 0)                         # above the trace centre: dy < 0
        self.assertEqual(float(f[2, 5]), 1.)                       # above the substrate
        self.assertEqual(float(f[3, 5]), 0.)                       # inside the substrate
        self.assertAlmostEqual(float(f[3, 2]) * 8, 2., places=4)   # 2 h beyond the edge

    def test_pod_modes_are_orthonormal_and_reconstruct(self):
        torch.manual_seed(0)
        fields = torch.randn(10, 2, 50)
        model = PODDeepONet(width=8, depth=1, rank=9, pixels=50)
        model.fit_basis(fields)
        for c in range(2):
            gram = model.modes[c] @ model.modes[c].T
            self.assertTrue(torch.allclose(gram, torch.eye(9), atol=1e-4))
            centered = fields[:, c] - model.mean[c]
            recon = (centered @ model.modes[c].T) @ model.modes[c]
            self.assertTrue(torch.allclose(recon, centered, atol=1e-4))

    def test_models_return_one_value_per_pixel(self):
        with h5py.File(self.data) as f:
            batch = {k: torch.as_tensor(f[k][:3]) for k in ("x", "y_over_h", "z_over_h")}
        for style in ("mlp", "modified"):
            for features in ("plain", "fourier", "geometry"):
                model = DeepONet(features, style, width=8, depth=2, rank=4)
                self.assertEqual(tuple(predict_standardized(model, batch).shape), (3, 2, 64, 128))
        self.assertEqual(tuple(predict_standardized(PODDeepONet(8, 1, 2), batch).shape), (3, 2, 64, 128))

    def test_every_config_builds(self):
        for name, config in CONFIGS.items():
            model = build(config, mean=np.zeros(2), std=np.ones(2))
            self.assertGreater(sum(p.numel() for p in model.parameters()), 0, name)

    def test_first_screen_checkpoints_keep_their_layout(self):
        # Round 5b options must not rename parameters of the first-screen networks.
        model = build(CONFIGS["plain"])
        keys = set(model.state_dict())
        self.assertIn("branch.8.weight", keys)
        self.assertFalse(any("symmetry" in k for k in keys))
        self.assertEqual(keys, set(DeepONet("plain", width=256, depth=4, rank=128).state_dict()))

    def test_symmetric_model_obeys_the_mirror_symmetry_in_field_units(self):
        torch.manual_seed(1)
        mean, std = np.array([.03, -.2]), np.array([.05, .13])
        model = DeepONet("geometry", width=16, depth=2, rank=4, symmetric=True)
        model.set_standardization(mean, std)
        x = torch.rand(3, 4) * 2 - 1
        coords = torch.rand(3, 50, 2) * torch.tensor([12., 8.]) - torch.tensor([6., 0.])
        m, s = torch.tensor(mean, dtype=torch.float32)[:, None], torch.tensor(std, dtype=torch.float32)[:, None]
        field = model(x, coords) * s + m
        mirrored = model(x, coords * torch.tensor([-1., 1.])) * s + m
        self.assertTrue(torch.allclose(field[:, 0], -mirrored[:, 0], atol=1e-6))
        self.assertTrue(torch.allclose(field[:, 1], mirrored[:, 1], atol=1e-6))
        with self.assertRaises(RuntimeError):
            DeepONet("plain", width=8, depth=1, rank=2, symmetric=True)(x, coords)

    def test_rank_scale_and_dropout(self):
        torch.manual_seed(2)
        a = DeepONet("plain", width=8, depth=2, rank=16, branch_dropout=.5)
        b = DeepONet("plain", width=8, depth=2, rank=16, rank_scale=False)
        b.load_state_dict({k.replace("branch.6", "branch.4").replace("branch.3", "branch.2"): v
                           for k, v in a.state_dict().items()})
        x, coords = torch.rand(2, 4), torch.rand(2, 7, 2)
        a.eval()
        self.assertTrue(torch.equal(a(x, coords), a(x, coords)))  # dropout is off in eval mode
        bias = a.bias[None, :, None]
        self.assertTrue(torch.allclose((b(x, coords) - bias), (a(x, coords) - bias) * 4, atol=1e-5))

    def test_mirror_residual_detects_symmetric_fields(self):
        from train import mirror_residual
        from common import GridData
        path = self.root / "symmetric.h5"
        fixture(path)
        with h5py.File(path, "r+") as f:
            u = f["u"][:]
            u[:, 0] = (u[:, 0] - u[:, 0, :, ::-1]) / 2
            u[:, 1] = (u[:, 1] + u[:, 1, :, ::-1]) / 2
            f["u"][...] = u
        data = GridData(path, ("train", "val"), "cpu")
        residual = mirror_residual(data, data.splits["train"])
        self.assertLess(max(residual.values()), 1e-6)
        data = GridData(self.data, ("train", "val"), "cpu")
        self.assertGreater(min(mirror_residual(data, data.splits["train"]).values()), .1)

    def test_end_to_end_smoke_for_every_config(self):
        for name in CONFIGS:
            with self.subTest(config=name):
                run = self.root / f"{name}-seed6180"
                train.main(["--config", name, "--data", str(self.data), "--output", str(run), "--device", "cpu",
                            "--smoke"])
                validation = json.loads((run / "validation.json").read_text())
                self.assertEqual(json.loads((run / "complete.json").read_text())["status"], "complete")
                history = [json.loads(l) for l in (run / "history.jsonl").read_text().splitlines()]
                self.assertTrue(np.isfinite(history[-1]["train_panel_mse"]))
                config = json.loads((run / "config.json").read_text())
                self.assertEqual(config["pixels"], CONFIGS[name].get("pixels", 0))
                self.assertEqual(config["weight_decay"], CONFIGS[name].get("weight_decay", 0.))
                self.assertFalse(set(config["network"]) & {"pixels", "weight_decay", "epochs"})
                self.assertTrue(np.isfinite(validation["scores"]["masked_mse_global"]))
                out = self.root / f"eval-{name}"
                evaluate.main(["--run", str(run), "--split", "test_extrap", "--data", str(self.data),
                               "--output", str(out), "--device", "cpu", "--allow-smoke"])
                metrics = json.loads((out / "metrics.json").read_text())
                self.assertEqual(metrics["designs"], 2)
                self.assertTrue(metrics["smoke_test_only"])
                with self.assertRaises(SystemExit):  # smoke runs never produce reported results
                    evaluate.main(["--run", str(run), "--split", "test", "--data", str(self.data),
                                   "--output", str(self.root / f"eval2-{name}"), "--device", "cpu"])
        with self.assertRaises(SystemExit):  # smoke runs cannot be chosen
            choose.main(["--root", str(self.root), "--allow-missing"])

    def test_resume_continues_a_finished_run(self):
        run = self.root / "resume"
        train.main(["--config", "plain-small", "--data", str(self.data), "--output", str(run), "--device", "cpu", "--smoke"])
        before = json.loads((run / "validation.json").read_text())["best_sha256"]
        train.main(["--config", "plain-small", "--data", str(self.data), "--output", str(run), "--device", "cpu",
                    "--smoke", "--resume"])
        self.assertEqual(json.loads((run / "validation.json").read_text())["best_sha256"], before)

    def test_subsets_are_nested_and_fixed(self):
        from common import subset_rows
        rows = np.arange(100, 900)
        quarter, half = subset_rows(rows, .25), subset_rows(rows, .5)
        self.assertEqual((len(quarter), len(half)), (200, 400))
        self.assertTrue(np.isin(quarter, half).all())
        self.assertTrue(np.array_equal(quarter, subset_rows(rows, .25)))
        self.assertIs(subset_rows(rows, 1.), rows)

    def test_train_fraction_keeps_the_update_budget(self):
        run = self.root / "fraction"
        train.main(["--config", "plain-small", "--data", str(self.data), "--output", str(run), "--device", "cpu",
                    "--smoke", "--train-fraction", "0.5"])
        config = json.loads((run / "config.json").read_text())
        self.assertEqual(config["train_designs"], 2)
        self.assertEqual(config["validation_interval_epochs"], 2)
        self.assertEqual(config["max_updates"], 4)  # 4 training designs, batch 2, 2 epochs: unchanged
        rows = [json.loads(l) for l in (run / "history.jsonl").read_text().splitlines() if "updates" in l]
        self.assertEqual([r["epoch"] for r in rows], [2, 4])
        self.assertEqual(rows[-1]["updates"], 4)
        self.assertTrue(set(config["train_panel_rows"]) <= set(range(4)))
        self.assertEqual(json.loads((run / "complete.json").read_text())["status"], "complete")
        evaluate.main(["--run", str(run), "--split", "test", "--data", str(self.data), "--output",
                       str(self.root / "eval-fraction"), "--device", "cpu", "--allow-smoke"])

    def test_check_choice_confirms_only_the_overall_winner(self):
        import check_choice
        root = self.root / "choices"
        root.mkdir()
        def write(name, config, mse):
            row = {"config": config, "parameters": 10, "validation_masked_mse_global": mse, "validation_relative_l2": .03}
            (root / name).write_text(json.dumps({"chosen": config, "ranking": [row]}))
        write("choice.json", "geometry-large", 2.571e-5)
        write("choice-round5b.json", "5b-wd1e-2", 2.738e-5)
        check_choice.main(["--root", str(root), "--expect", "geometry-large"])
        self.assertEqual(json.loads((root / "choice-overall.json").read_text())["chosen"], "geometry-large")
        with self.assertRaises(SystemExit):
            check_choice.main(["--root", str(root), "--expect", "5b-wd1e-2"])

    def test_training_never_loads_held_out_targets(self):
        run = self.root / "split-check"
        train.main(["--config", "plain-small", "--data", str(self.data), "--output", str(run), "--device", "cpu", "--smoke"])
        from common import GridData
        data = GridData(self.data, ("train", "val"), "cpu")
        with self.assertRaises(ValueError):
            data.local(data.splits["test"])


if __name__ == "__main__":
    unittest.main()
