"""CPU checks for symmetry.py: the mirror decomposition, the floor of a symmetric predictor, and an end-to-end run."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import symmetry
import train
from common import sha
from support import make_model
from test_deeponet import fixture


def symmetric_field(rng, n=3):
    u = rng.normal(0, .1, (n, 2, 64, 128))
    return symmetry.symmetric_part(u)


class SymmetryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.data = cls.root / "data.h5"
        fixture(cls.data)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def grid(self, n):
        y = np.tile(np.linspace(-6, 6, 128), (n, 1))
        z = np.tile(np.linspace(0, 8, 64), (n, 1))
        mask = np.zeros((n, 64, 128), dtype=bool)
        mask[:, 30:32, 60:68] = True
        return mask, y, z

    def test_mirror_parts_are_orthogonal_and_reconstruct(self):
        rng = np.random.default_rng(0)
        u = rng.normal(size=(2, 2, 64, 128))
        s, a = symmetry.symmetric_part(u), symmetry.antisymmetric_part(u)
        np.testing.assert_allclose(s + a, u)
        np.testing.assert_allclose(symmetry.mirror(s), s)
        np.testing.assert_allclose(symmetry.mirror(a), -a)
        self.assertAlmostEqual(float((s * a).sum()), 0., places=8)
        # E_y is odd: its symmetric part changes sign under the flip.
        np.testing.assert_allclose(s[:, 0], -s[:, 0, :, ::-1])
        np.testing.assert_allclose(s[:, 1], s[:, 1, :, ::-1])

    def test_symmetric_data_has_no_floor(self):
        rng = np.random.default_rng(1)
        mask, y, z = self.grid(3)
        u = symmetric_field(rng) * ~mask[:, None]
        report, ratio = symmetry.data_report(u, mask, y, z)
        self.assertLess(ratio.max(), 1e-12)
        self.assertLess(report["symmetrized_truth"]["relative_l2"]["mean"], 1e-12)

    def test_floor_equals_the_antisymmetric_size(self):
        rng = np.random.default_rng(2)
        mask, y, z = self.grid(3)
        s = symmetric_field(rng)
        noise = symmetry.antisymmetric_part(rng.normal(0, .01, s.shape))
        u = (s + noise) * ~mask[:, None]
        report, ratio = symmetry.data_report(u, mask, y, z)
        # The best symmetric predictor misses exactly the antisymmetric part.
        np.testing.assert_allclose(report["symmetrized_truth"]["relative_l2"]["mean"], ratio.mean(), rtol=1e-10)
        self.assertGreater(ratio.min(), .01)

    def test_model_report_separates_learnable_from_unlearnable_asymmetry(self):
        rng = np.random.default_rng(3)
        mask, y, z = self.grid(4)
        u = (symmetric_field(rng, 4) + symmetry.antisymmetric_part(rng.normal(0, .02, (4, 2, 64, 128)))) * ~mask[:, None]
        _, ratio = symmetry.data_report(u, mask, y, z)
        perfect, _ = symmetry.model_report(u, u, mask, y, z, ratio)
        self.assertAlmostEqual(perfect["antisymmetric_part_explained"], 1.)
        symmetric_model, _ = symmetry.model_report(symmetry.symmetric_part(u), u, mask, y, z, ratio)
        self.assertAlmostEqual(symmetric_model["antisymmetric_part_explained"], 0., places=10)
        # The error splits orthogonally: |e|^2 = |S e|^2 + |A e|^2, design by design.
        p = u + rng.normal(0, .01, u.shape) * ~mask[:, None]
        report, relative = symmetry.model_report(p, u, mask, y, z, ratio)
        self.assertGreater(report["error_symmetric_relative_norm"]["mean"], 0)
        for i in range(4):
            valid = ~mask[i]
            e, scale = p[i] - u[i], np.linalg.norm(u[i][:, valid])
            parts = (np.linalg.norm(symmetry.symmetric_part(e)[:, valid]) ** 2
                     + np.linalg.norm(symmetry.antisymmetric_part(e)[:, valid]) ** 2)
            self.assertAlmostEqual(relative[i], parts ** .5 / scale, places=10)

    def test_asymmetric_designs_are_detected(self):
        mask, y, z = self.grid(3)
        mask[1, 0, 0] = True
        y[2] += .01
        np.testing.assert_array_equal(symmetry.mirror_symmetric_designs(mask, y), [True, False, False])

    def test_end_to_end_on_smoke_runs(self):
        runs = []
        for name in ("plain-small", "5b-symmetric"):
            run = self.root / f"{name}-seed6180"
            train.main(["--config", name, "--data", str(self.data), "--output", str(run), "--device", "cpu", "--smoke"])
            runs.append(run)
        unet = self.root / "single-seed6180"
        unet.mkdir()
        torch.manual_seed(0)
        model = make_model("paired", 8)
        torch.nn.init.normal_(model.output[-1].weight, std=.01)
        torch.save({"model": model.state_dict(), "epoch": 1}, unet / "best-field.pt")
        (unet / "config.json").write_text(json.dumps({"arm": "single", "base": 8, "seed": 6180, "smoke_test_only": True,
                                                      "field_mean": [0., -.05], "field_std": [.05, .13]}))
        (unet / "complete.json").write_text(json.dumps({"status": "complete", "smoke_test_only": True}))
        (unet / "validation.json").write_text(json.dumps({"checkpoints": {"best-field": {"sha256": sha(unet / "best-field.pt")}}}))
        out = self.root / "symmetry.json"
        symmetry.main(["--data", str(self.data), "--deeponet", *map(str, runs), "--unet", str(unet),
                       "--output", str(out), "--allow-smoke"])
        result = json.loads(out.read_text())
        self.assertEqual(set(result["splits"]), {"train", "val", "test", "test_extrap"})
        self.assertEqual(result["splits"]["train"]["models"], {})
        test = result["splits"]["test"]
        self.assertEqual(test["excluded_not_mirror_symmetric"], 0)
        self.assertEqual(set(test["models"]), {"deeponet/plain-small-seed6180", "deeponet/5b-symmetric-seed6180",
                                               "unet/single-seed6180"})
        # A built-in symmetric model cannot predict any of the antisymmetric part.
        self.assertAlmostEqual(test["models"]["deeponet/5b-symmetric-seed6180"]["antisymmetric_part_explained"], 0., places=5)
        self.assertEqual(len(result["per_design"]["test"]["unet/single-seed6180"]), 2)
        with self.assertRaises(SystemExit):  # smoke runs are refused without --allow-smoke
            symmetry.main(["--data", str(self.data), "--deeponet", str(runs[0]), "--output", str(self.root / "x.json")])
        with self.assertRaises(SystemExit):  # never overwrite
            symmetry.main(["--data", str(self.data), "--output", str(out), "--allow-smoke"])


if __name__ == "__main__":
    unittest.main()
