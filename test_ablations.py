"""Offline checks for the ablation launchers, paired effects and fold-level timing.
使用临时合成数组验证边界情况，不保存图像、传感样本或训练记录。
"""

import csv
import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
from Figure11 import (
    LABELS,
    PANELS,
    analyze,
    distribution_rows,
    load_predictions,
    validate_dir,
)
from Metrics_PcaAblation import fold_record, report
from Train_config import experiments
from Train_main import arguments, compare


class PairTests(unittest.TestCase):
    def test_sign_ties_and_shared_bins(self):
        # Equal-magnitude changes with opposite signs overlap in the same bin.
        # 正负变化共用幅度分箱。完全不变的样本计入改善率分母。
        y = np.zeros(4)
        data = {key: y.copy() for key in LABELS}
        data["spectrum"] = np.array([1.0, 0.0, 1.0, 2.0])
        data["spectrum-swir"] = np.array([0.0, 1.0, 1.0, 1.0])
        rows, edges, hist = analyze(y, data)
        self.assertEqual([r["panel"] for r in rows], list("abcdefghi"))
        self.assertEqual((rows[0]["improved"], rows[0]["worsened"], rows[0]["unchanged"]), (2, 1, 1))
        self.assertEqual(rows[0]["improved_pct"], 50.0)
        self.assertEqual(rows[0]["mean_signed_delta_g_kg"], 0.25)
        bins = list(distribution_rows(edges, hist))
        counts = [v for v in bins if v["panel"] == "a" and v["shared"]]
        self.assertEqual(len(counts), 1)
        self.assertEqual(
            (counts[0]["shared"], counts[0]["net_improved"], counts[0]["net_worsened"]), (1, 1, 0)
        )
        for row in rows:
            self.assertAlmostEqual(
                row["baseline_mae_g_kg"] - row["candidate_mae_g_kg"], row["mean_signed_delta_g_kg"]
            )

    def test_tail_kept_in_summary(self):
        y = np.zeros(200)
        data = {k: y.copy() for k in LABELS}
        data["image"][0] = 10.0
        summaries, edges, _ = analyze(y, data)
        f = summaries[5]
        self.assertEqual((f["baseline"], f["candidate"]), ("image", "3HF"))
        self.assertEqual(f["above_display_improved"], 1)
        self.assertEqual(f["mean_signed_delta_g_kg"], 0.05)
        self.assertIsNone(f["mean_worsened_magnitude_g_kg"])
        np.testing.assert_allclose(np.diff(edges), 0.1)

    def test_pair_order(self):
        self.assertEqual(
            [(a, b) for _, a, b in PANELS],
            [
                ("spectrum", "spectrum-swir"),
                ("image", "spectrum-swir"),
                ("spectrum", "image-spectrum"),
                ("image", "image-swir"),
                ("image", "image-spectrum"),
                ("image", "3HF"),
                ("spectrum-swir", "3HF"),
                ("image-swir", "3HF"),
                ("image-spectrum", "3HF"),
            ],
        )

    def test_csv_integrity(self):
        with TemporaryDirectory() as directory:
            file = Path(directory) / "pairs.csv"
            header = ["Sample ID", "Field", "Test group", "SOC_g_kg", *LABELS]

            def save(rows):
                with file.open("w", encoding="utf-8", newline="") as stream:
                    wr = csv.writer(stream)
                    wr.writerow(header)
                    wr.writerows(rows)

            rows = [[f"example{n}", "A", n, n, *([n] * len(LABELS))] for n in range(1, 9)]
            save(rows)
            y, p = load_predictions(file)
            self.assertEqual(len(y), len(rows))
            self.assertEqual(set(p), set(LABELS))
            for invalid in (rows[:-1], rows + rows[:1], rows[:-1] + [rows[-1][:-1] + [np.nan]]):
                save(invalid)
                with self.assertRaises(ValueError):
                    load_predictions(file)

    def test_output_is_external(self):
        with self.assertRaises(ValueError):
            validate_dir(Path(__file__).parent / "plots")


class TimingTests(unittest.TestCase):
    @staticmethod
    def record(name, kept, n):
        prior = {
            "high3": {"total_candidate_vectors": n, "effective_vector_count": kept},
            "unscreened_high3": {"effective_vector_count": n},
            "paired_fit_seconds": {
                "joint_total": 8.0,
                "high3_all_only": 1.0,
                "high3_screen_only": 2.0,
                "high3_screen_and_fit_only": 3.0,
            },
        }
        return fold_record(SimpleNamespace(held_out=name, train=range(2)), prior)

    def test_shared_cost_and_weights(self):
        a = self.record("first", 1, 2)
        b = self.record("second", 2, 8)
        self.assertEqual(a["shared_s"], 4.0)
        self.assertEqual(a["extra_s"], 2.0)
        result = report([a, b])
        self.assertEqual(result["fold_summary"]["retention_pct"]["mean"], 37.5)
        self.assertEqual(result["pooled_retention_pct"], 30.0)
        self.assertIsNone(report([a])["fold_summary"]["joint_s"]["sample_sd"])
        with self.assertRaises(ValueError):
            report([a, a])
        with self.assertRaises(ValueError):
            report([a], Path(__file__).parent / "metrics.csv")

    def test_paired_controls(self):
        y = np.arange(1.0, 17.0)
        samples = [SimpleNamespace(fold=i % 8, field="A") for i in range(len(y))]
        p = {g: y + offset for g, offset in zip("ABCDE", [4, 3, 2, 1, 2], strict=True)}
        results = compare(samples, y, p, "pca")
        self.assertEqual(set(results), {"A_to_B", "B_to_C", "C_to_D", "D_to_E", "A_to_E"})
        self.assertEqual(results["C_to_D"]["folds_lower_rmse"], 8)
        self.assertLess(results["D_to_E"]["RMSE"], 0)

    def test_fixed_entrypoints(self):
        for menu in experiments():
            args = arguments(["--dry-run"], preset=menu)
            self.assertEqual((args.menu, args.model), (menu, "all"))
        h = arguments(["--dry-run"], preset="main", masking=True)
        self.assertEqual((h.mask, h.model), (True, "3HF"))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            arguments(["--dry-run", "--round", "1", "--figure11-dir", "figures"], preset="inputs")


if __name__ == "__main__":
    unittest.main()
