"""CPU checks: residual transform, deterministic sampling, and an end-to-end smoke run of both arms."""
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import torch

import base_predictions
import evaluate
import train
from common import Direct, Residual, ResidualData, legacy, make_model, sample_flow, sample_residual, tensors


def fixture(path):
    rng = np.random.default_rng(17)
    n = 12
    mask = np.zeros((n, 64, 128), dtype=bool)
    mask[:, 31:34, 60:68] = True
    with h5py.File(path, "w") as f:
        f["x"] = rng.uniform(-1, 1, (n, 4)).astype(np.float32)
        f["u"] = (rng.normal(0, .1, (n, 2, 64, 128)).astype(np.float32) * (~mask[:, None])).clip(-1, 1)
        f["mask"] = mask
        f["y_over_h"] = np.tile(np.linspace(-6, 6, 128, dtype=np.float32), (n, 1))
        f["z_over_h"] = np.tile(np.linspace(0, 1, 64, dtype=np.float32) ** 2 * 8, (n, 1))
        for name, rows in {"train": np.arange(4), "val": np.arange(4, 8), "test": np.arange(8, 10),
                           "test_extrap": np.arange(10, 12)}.items():
            f[f"split/{name}"] = rows


def fake_4r(path):
    torch.manual_seed(3)
    model = make_model("paired", 8)
    with torch.no_grad():
        model.output[-1].weight.normal_(0, .05)
    torch.save({"model": model.state_dict(), "epoch": 1, "validation_masked_mse": 0.,
                "config": {"experiment": "4R", "base": 8, "target_mean": [0., 0.], "target_std": [.1, .1]}}, path)


class ResidualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.data, cls.ckpt, cls.base = root / "data.h5", root / "4r.pt", root / "base.h5"
        fixture(cls.data)
        fake_4r(cls.ckpt)
        base_predictions.main(["--data", str(cls.data), "--checkpoint", str(cls.ckpt), "--output", str(cls.base),
                               "--device", "cpu", "--smoke"])
        cls.root = root

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_base_predictions_are_bounded_and_masked(self):
        with h5py.File(self.base) as f, h5py.File(self.data) as d:
            base, mask = f["u_base"][:], d["mask"][:]
        self.assertTrue(np.isfinite(base).all() and np.abs(base).max() <= 1)
        self.assertTrue((base[np.broadcast_to(mask[:, None], base.shape)] == 0).all())
        self.assertGreater(np.abs(base).max(), 0)

    def test_residual_transform_round_trip(self):
        data = ResidualData(self.data, self.base)
        fm, fs = data.statistics("field")
        rm, rs = data.statistics("residual")
        transform = Residual(*tensors(fm, fs, "cpu"), *tensors(rm, rs, "cpu"))
        batch = data.batch(data.splits["val"], "cpu")
        recovered = transform.field(transform.target(batch), batch)
        self.assertLess(float((recovered - batch["u"]).abs().max()), 1e-5)

    def test_sampling_is_deterministic_and_masked(self):
        data = ResidualData(self.data, self.base)
        transform = Residual(*tensors(*data.statistics("field"), "cpu"), *tensors(*data.statistics("residual"), "cpu"))
        model = legacy.ConditionalUNet(residual=True, base=8)
        batch = data.batch(data.splits["val"], "cpu")
        ids = data.sample_ids[data.splits["val"]]
        alpha = legacy.schedule("cpu")
        a = sample_residual(model, batch, ids, 6180, transform, alpha, 3)
        b = sample_residual(model, batch, ids, 6180, transform, alpha, 3)
        self.assertTrue(torch.equal(a, b))
        self.assertTrue((a.masked_select(batch["mask"][:, None].expand_as(a)) == 0).all())

    def test_both_arms_train_and_evaluate(self):
        for arm in ("diffusion", "regression"):
            run = self.root / f"run-{arm}"
            train.main(["--arm", arm, "--data", str(self.data), "--base-predictions", str(self.base),
                        "--output", str(run), "--device", "cpu", "--smoke"])
            validation = json.loads((run / "validation.json").read_text())
            self.assertIn("best-field", validation["checkpoints"])
            self.assertEqual(json.loads((run / "complete.json").read_text())["status"], "complete")
            out = self.root / f"eval-{arm}"
            evaluate.main(["--run", str(run), "--split", "test", "--data", str(self.data), "--base-predictions",
                           str(self.base), "--draws", "3", "--output", str(out), "--device", "cpu", "--allow-smoke"])
            metrics = json.loads((out / "metrics.json").read_text())
            self.assertLess(metrics["zero_residual_max_abs_metric_gap"], 1e-5)
            if arm == "diffusion":
                self.assertEqual(sorted(metrics["ensembles"]), ["1", "3"])
                self.assertIn("mean_valid_pixel_sample_variance", metrics["ensembles"]["3"])

    def test_recompute_eps_sampler_is_deterministic_masked_and_bounded(self):
        data = ResidualData(self.data, self.base)
        transform = Residual(*tensors(*data.statistics("field"), "cpu"), *tensors(*data.statistics("residual"), "cpu"))
        model = legacy.ConditionalUNet(residual=True, base=8)
        batch = data.batch(data.splits["val"], "cpu")
        ids = data.sample_ids[data.splits["val"]]
        alpha = legacy.schedule("cpu")
        a = sample_residual(model, batch, ids, 6180, transform, alpha, 3, "recompute-eps")
        b = sample_residual(model, batch, ids, 6180, transform, alpha, 3, "recompute-eps")
        original = sample_residual(model, batch, ids, 6180, transform, alpha, 3)
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.isfinite(a).all() and float(a.abs().max()) <= 1 + 1e-6)
        self.assertTrue((a.masked_select(batch["mask"][:, None].expand_as(a)) == 0).all())
        self.assertFalse(torch.equal(a, original))  # clipping is active for an untrained model
        with self.assertRaises(ValueError):
            sample_residual(model, batch, ids, 6180, transform, alpha, 3, "unknown")

    def test_sampler_ablation_end_to_end_and_regression_refusal(self):
        run = self.root / "run-sampler"
        train.main(["--arm", "diffusion", "--data", str(self.data), "--base-predictions", str(self.base),
                    "--output", str(run), "--device", "cpu", "--smoke"])
        out = self.root / "eval-sampler"
        evaluate.main(["--run", str(run), "--split", "test", "--data", str(self.data), "--base-predictions",
                       str(self.base), "--draws", "3", "--output", str(out), "--device", "cpu", "--allow-smoke",
                       "--sampler", "recompute-eps"])
        self.assertEqual(json.loads((out / "metrics.json").read_text())["sampler"], "recompute-eps")
        reg = self.root / "run-sampler-reg"
        train.main(["--arm", "regression", "--data", str(self.data), "--base-predictions", str(self.base),
                    "--output", str(reg), "--device", "cpu", "--smoke"])
        with self.assertRaises(SystemExit):
            evaluate.main(["--run", str(reg), "--split", "test", "--data", str(self.data), "--base-predictions",
                           str(self.base), "--output", str(self.root / "eval-sampler-reg"), "--device", "cpu",
                           "--allow-smoke", "--sampler", "recompute-eps"])

    def test_direct_flow_ignores_the_base(self):
        data = ResidualData(self.data, self.base)
        direct = Direct(*tensors(*data.statistics("field"), "cpu"))
        model = legacy.ConditionalUNet(residual=True, base=8)
        batch = data.batch(data.splits["val"], "cpu")
        ids = data.sample_ids[data.splits["val"]]
        target = direct.target(batch)
        self.assertLess(float((direct.field(target, batch, clamp=False) - batch["u"]).abs().max()), 1e-5)
        a = sample_flow(model, batch, ids, 6180, direct, 3)
        shifted = dict(batch, base=batch["base"] + 0.5)
        self.assertTrue(torch.equal(a, sample_flow(model, shifted, ids, 6180, direct, 3)))
        self.assertTrue((a.masked_select(batch["mask"][:, None].expand_as(a)) == 0).all())

    def test_flow_and_single_arms_train_and_evaluate(self):
        for arm in ("flow", "flow-direct", "single", "single-symmetric"):
            run = self.root / f"run-{arm}"
            train.main(["--arm", arm, "--data", str(self.data), "--base-predictions", str(self.base),
                        "--output", str(run), "--device", "cpu", "--smoke"])
            config = json.loads((run / "config.json").read_text())
            self.assertEqual(config["arm"], arm)
            validation = json.loads((run / "validation.json").read_text())
            scores = validation["checkpoints"]["best-field"]["scores"]
            self.assertEqual(sorted(scores), ["deterministic"] if arm.startswith("single") else ["2", "3"])
            out = self.root / f"eval-{arm}"
            evaluate.main(["--run", str(run), "--split", "test", "--data", str(self.data), "--base-predictions",
                           str(self.base), "--draws", "3", "--output", str(out), "--device", "cpu", "--allow-smoke"])
            metrics = json.loads((out / "metrics.json").read_text())
            self.assertTrue(np.isfinite(metrics["single_draw_mean"]["relative_l2"]))
            self.assertEqual("ensembles" in metrics, not arm.startswith("single"))
        # The single-network control has 4R's backbone and parameter count at the same width.
        self.assertEqual(json.loads((self.root / "run-single/config.json").read_text())["parameters"],
                         sum(p.numel() for p in make_model("paired", 8).parameters()))

    def test_single_symmetric_predictions_obey_the_mirror_symmetry(self):
        from common import mirror_symmetrize, predict_single
        torch.manual_seed(5)
        model = make_model("paired", 8)
        with torch.no_grad():
            model.output[-1].weight.normal_(0, .05)
        data = ResidualData(self.data, self.base, allowed=("val",))
        batch = data.batch(data.splits["val"], "cpu")
        mean, std = tensors(np.array([.01, -.05], np.float32), np.array([.05, .13], np.float32), "cpu")
        field = predict_single(model, batch, mean, std, symmetric=True)
        self.assertTrue(torch.allclose(field[:, 0], -field[:, 0].flip(-1), atol=1e-6))
        self.assertTrue(torch.allclose(field[:, 1], field[:, 1].flip(-1), atol=1e-6))
        plain = predict_single(model, batch, mean, std)
        self.assertFalse(torch.allclose(plain[:, 0], -plain[:, 0].flip(-1), atol=1e-6))
        f = torch.randn(2, 2, 4, 6)
        self.assertTrue(torch.allclose(mirror_symmetrize(mirror_symmetrize(f)), mirror_symmetrize(f)))
        # The single arm's prediction is unchanged by the new option's default.
        zeros = torch.zeros_like(batch["u"])
        t = torch.zeros(len(zeros), dtype=torch.long)
        with torch.inference_mode():  # as predict_single runs
            expected = (model(zeros, t, batch["x"]) * std + mean).clamp(-1, 1).masked_fill(batch["mask"][:, None], 0)
        self.assertTrue(torch.equal(plain, expected))

    def test_train_fraction_keeps_the_update_budget(self):
        run = self.root / "run-single-half"
        train.main(["--arm", "single", "--data", str(self.data), "--base-predictions", str(self.base),
                    "--output", str(run), "--device", "cpu", "--smoke", "--train-fraction", "0.5"])
        config = json.loads((run / "config.json").read_text())
        self.assertEqual((config["train_designs"], config["validation_interval_epochs"], config["max_updates"]), (2, 2, 4))
        rows = [json.loads(l) for l in (run / "history.jsonl").read_text().splitlines() if "updates" in l]
        self.assertEqual([r["epoch"] for r in rows], [1, 2, 3, 4])
        self.assertEqual([r["field"] is not None for r in rows], [False, True, False, True])
        self.assertEqual(json.loads((run / "complete.json").read_text())["status"], "complete")
        self.assertEqual(train.subset_rows(np.arange(8), .5).tolist(), sorted(train.subset_rows(np.arange(8), .5)))

    def test_steps_override_is_recorded_and_restricted(self):
        run = self.root / "run-steps"
        train.main(["--arm", "diffusion", "--data", str(self.data), "--base-predictions", str(self.base),
                    "--output", str(run), "--device", "cpu", "--smoke"])
        out = self.root / "eval-steps"
        evaluate.main(["--run", str(run), "--split", "test", "--data", str(self.data), "--base-predictions",
                       str(self.base), "--draws", "3", "--output", str(out), "--device", "cpu", "--allow-smoke",
                       "--steps", "4"])
        metrics = json.loads((out / "metrics.json").read_text())
        self.assertEqual((metrics["sampler_steps"], metrics["steps_source"]), (4, "override (ablation)"))
        reg = self.root / "run-steps-reg"
        train.main(["--arm", "regression", "--data", str(self.data), "--base-predictions", str(self.base),
                    "--output", str(reg), "--device", "cpu", "--smoke"])
        with self.assertRaises(SystemExit):
            evaluate.main(["--run", str(reg), "--split", "test", "--data", str(self.data), "--base-predictions",
                           str(self.base), "--output", str(self.root / "eval-steps-reg"), "--device", "cpu",
                           "--allow-smoke", "--steps", "4"])

    def test_evaluate_refuses_smoke_runs_without_flag(self):
        run = self.root / "run-refuse"
        train.main(["--arm", "regression", "--data", str(self.data), "--base-predictions", str(self.base),
                    "--output", str(run), "--device", "cpu", "--smoke"])
        with self.assertRaises(SystemExit):
            evaluate.main(["--run", str(run), "--split", "test", "--data", str(self.data), "--base-predictions",
                           str(self.base), "--output", str(self.root / "eval-refuse"), "--device", "cpu"])


if __name__ == "__main__":
    unittest.main()
