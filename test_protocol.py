"""Offline protocol checks. Run with python -B -m unittest test_protocol.
离线自检只读公开清单，其余输入由代码合成。测试不下载模型，不生成训练文件。
"""

import unittest

import numpy as np
import torch
from Data_PublicSampleDatabase import correct, manifest, split
from Metrics_core import (
    field_bootstrap,
    metrics,
    moisture_errors,
    paired_backbones,
    summarize,
)
from Spatial_validation import krige, moran, neighbors, surface, withheld
from Train_config import build_model, experiments
from Train_optimizer import Schedule, optimizer_for


class ValidationTests(unittest.TestCase):
    def test_splits(self):
        rows = manifest()
        ids = set(range(len(rows)))
        for lofo, count in ((False, 8), (True, 7)):
            seen = set()
            for j in range(1, count + 1):
                part = split(rows, j, lofo)
                t, v, s = map(set, (part.train, part.validation, part.test))
                self.assertEqual(t | v | s, ids)
                self.assertEqual(len(t) + len(v) + len(s), len(ids))
                self.assertTrue(seen.isdisjoint(s))
                seen.update(s)
                if lofo:
                    self.assertEqual(len(v), round(0.25 * (len(v) + len(t))))
                    self.assertTrue(all(rows[i].field != part.held_out for i in t | v))
                else:
                    self.assertTrue(all(rows[i].fold == j % 8 + 1 for i in v))
            self.assertEqual(seen, ids)

    def test_bias(self):
        y = np.arange(1.0, 15.0)
        p = y + 1
        out = metrics(y, p)
        self.assertLess(out["R2"], out["EV_percent"] / 100)
        self.assertAlmostEqual(out["bias"], 1.0)
        self.assertAlmostEqual(out["R2"], 1 - 1 / y.var())
        self.assertIsNone(metrics([0, 1], [0, 1])["MAPE_percent"])
        self.assertEqual(moisture_errors(y, p, y)["both_high"]["n"], 4)

    def test_pairing(self):
        y = np.arange(1.0, 15.0)
        f = np.repeat(list("ABCDEFG"), 2)
        for exact in (True, False):
            result = field_bootstrap(y, y + 1, y, f, exact=exact, draws=64)
            self.assertAlmostEqual(result["RMSE"]["reduction"], 1.0)
        self.assertEqual(paired_backbones(y, y, {"other": y + 1}, f, 64)["other"]["mean"], 1.0)
        r = summarize(y, y + np.arange(len(y)), f)
        self.assertNotAlmostEqual(r["group_mean"]["RMSE"], r["pooled"]["RMSE"])

    def test_plateau(self):
        opt = type("Optimizer", (), {"param_groups": [dict(lr=1.0)]})()
        schedule = Schedule()
        schedule.step(1.0, opt)
        for i in range(20):
            self.assertFalse(schedule.step(2.0, opt)[1])
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 0.04)
        schedule.step(0.99, opt)
        self.assertEqual((schedule.waiting, schedule.drops), (0, 0))
        for i in range(29):
            self.assertFalse(schedule.step(2.0, opt)[1])
        self.assertTrue(schedule.step(2.0, opt)[1])

    def test_spatial(self):
        xy = np.array([(x, y) for y in range(4) for x in range(4)], float)
        z = xy[:, 0] + xy[:, 1] + 1.0
        g = neighbors(xy, 1)
        self.assertTrue(np.allclose(g.toarray(), g.toarray().T))
        self.assertEqual(g[0].sum(), 2)
        np.testing.assert_allclose(krige(xy, z, xy), z)
        np.testing.assert_allclose(surface(xy, z, np.ones((4, 4), bool)).ravel(), z)
        self.assertEqual(len(moran(xy, z, z + xy[:, 1], ["A"] * len(z), permutations=15)), 2)
        self.assertEqual(withheld(xy, z, z + 1, ["A"] * len(z), runs=1)["strip"]["n"], len(z))

    def test_calibration(self):
        np.testing.assert_allclose(correct([3.0], [5.0], [1.0]), [0.5])
        self.assertTrue(np.isfinite(correct([1.0], [1.0], [1.0])).all())


class ModelTests(unittest.TestCase):
    def test_menus(self):
        items = experiments()
        self.assertEqual(
            {name: len(menu) for name, menu in items.items()},
            {"main": 4, "backbones": 24, "inputs": 7, "lofo": 18, "pca": 5, "lofo-inputs": 3},
        )
        self.assertEqual(items["inputs"]["3HF"], items["backbones"]["3HF"])
        self.assertEqual(items["lofo"]["3HF"], items["lofo-inputs"]["3HF"])

    def test_train_only(self):
        from Data_FitFoldPcaPriors import fit_fold_pca_priors

        class Images:
            def __getitem__(self, i):
                if i not in (0, 2):
                    raise AssertionError("Held-out specimen read during fitting")
                gen = torch.Generator().manual_seed(i)
                base = torch.randn((2, 256, 256), generator=gen)
                return {"image": base.repeat(4, 1, 1)}

        prior = fit_fold_pca_priors(Images(), [0, 2], "1HF", paired_high3=True)
        self.assertEqual(prior["high3"]["total_candidate_vectors"], 2 * 256**2)
        sizes = set()
        for group, spec in experiments()["pca"].items():
            model = build_model(spec, prior)
            sizes.add(sum(t.numel() for t in model.parameters()))
            self.assertEqual(
                model.image_branch.high3_prior.pca.proj.weight.requires_grad, group in ("A", "B")
            )
            opt = optimizer_for(model, spec)
            self.assertEqual(
                {id(x) for g in opt.param_groups for x in g["params"]},
                {id(x) for x in model.parameters() if x.requires_grad},
            )
        self.assertEqual(len(sizes), 1)
        ref = build_model(experiments()["main"]["1HF"], prior)
        chosen = build_model(experiments()["pca"]["D"], prior)
        self.assertEqual(
            ref.image_branch.high3_pcase.branch_dims, chosen.image_branch.high3_pcase.branch_dims
        )


if __name__ == "__main__":
    unittest.main()
