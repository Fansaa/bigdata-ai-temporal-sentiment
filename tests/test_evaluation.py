import unittest

import numpy as np
import pandas as pd

from temporal_sentiment import evaluation


def frame(label, score, product=None):
    label = np.asarray(label)
    return pd.DataFrame({"label": label, "score": score, "parent_asin": range(len(label)) if product is None else product})


class CellScoreTest(unittest.TestCase):
    def test_macro_f1_by_hand(self):
        # Negatif: 3 dari 4 benar. Positif: 2 dari 4 benar.
        rows = frame([0, 0, 0, 0, 1, 1, 1, 1], [0.1, 0.2, 0.3, 0.9, 0.8, 0.7, 0.2, 0.1])
        result = evaluation.cell_score(rows, repeats=200, seed=1)
        negative, positive = 2 * 3 / (4 + 5), 2 * 2 / (4 + 3)
        self.assertAlmostEqual(result["macro_f1"], (negative + positive) / 2)
        self.assertAlmostEqual(result["recall_negative"], 0.75)
        self.assertAlmostEqual(result["recall_positive"], 0.5)
        self.assertEqual(result["reviews"], 8)

    def test_interval_contains_the_estimate(self):
        rng = np.random.default_rng(0)
        label = np.tile([0, 1], 1000)
        rows = frame(label, np.where(rng.random(2000) < 0.85, label, 1 - label))
        result = evaluation.cell_score(rows, repeats=500, seed=1)
        self.assertLess(result["ci_low"], result["macro_f1"])
        self.assertGreater(result["ci_high"], result["macro_f1"])
        self.assertLess(result["ci_high"] - result["ci_low"], 0.05)

    def test_interval_widens_when_errors_cluster_in_a_few_products(self):
        label = np.tile([0, 1], 1000)
        product = np.repeat(np.arange(20), 100)
        wrong = product < 3
        score = np.where(wrong, 1 - label, label).astype(float)
        spread = evaluation.cell_score(frame(label, score), 500, 1)
        clustered = evaluation.cell_score(frame(label, score, product), 500, 1)
        self.assertGreater(clustered["ci_high"] - clustered["ci_low"], 3 * (spread["ci_high"] - spread["ci_low"]))


class DifferenceTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.label = np.tile([0, 1], 1500)
        self.good, self.weak = (np.where(rng.random(3000) < share, self.label, 1 - self.label).astype(float) for share in (0.9, 0.8))

    def test_same_model_gives_zero(self):
        rows = frame(self.label, self.good)
        self.assertEqual(evaluation.difference(rows, rows, 200, 1), {"difference": 0.0, "ci_low": 0.0, "ci_high": 0.0})

    def test_better_model_is_positive(self):
        result = evaluation.difference(frame(self.label, self.good), frame(self.label, self.weak), 500, 1)
        self.assertGreater(result["ci_low"], 0.05)
        self.assertLess(result["ci_high"], 0.15)

    def test_shared_products_are_resampled_together(self):
        # Kesulitan tiap produk sama di kedua tahun, jadi selisihnya nol berapa pun produk yang terambil.
        product = np.repeat(np.arange(20), 50)
        label = np.tile([0, 1], 500)
        rows = frame(label, np.where(product < 5, 1 - label, label).astype(float), product)
        later = pd.concat([rows, rows], ignore_index=True)
        self.assertEqual(evaluation.difference(later, rows, 200, 1), {"difference": 0.0, "ci_low": 0.0, "ci_high": 0.0})

    def test_groups_with_different_products(self):
        first, second = frame(self.label, self.good), frame(self.label, self.weak, np.arange(3000) + 5000)
        result = evaluation.difference(first, second, 500, 1)
        self.assertLess(result["ci_low"], result["difference"])
        self.assertGreater(result["ci_low"], 0.05)


class DeclineGapTest(unittest.TestCase):
    def test_smaller_drop_is_positive(self):
        # Turun dari 0,95 ke 0,90 dibanding turun dari 0,90 ke 0,75, jadi selisihnya sekitar 0,10.
        rng = np.random.default_rng(5)
        label = np.tile([0, 1], 2000)
        steady, weak = ([frame(label, np.where(rng.random(4000) < share, label, 1 - label).astype(float)) for share in shares]
                        for shares in ((0.90, 0.95), (0.75, 0.90)))
        result = evaluation.decline_gap(steady, weak, 500, 1)
        drops = [evaluation.difference(last, base, 1)["difference"] for last, base in (steady, weak)]
        self.assertAlmostEqual(result["difference"], drops[0] - drops[1])
        self.assertGreater(result["ci_low"], 0.05)
        self.assertLess(result["ci_high"], 0.15)


class ScoreTableTest(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame({"review_id": range(8), "label": [0, 1] * 4, "parent_asin": list("aabbccdd")})
        self.cells = pd.DataFrame({"period": "p2013", "cell": "year", "year": [2014] * 4 + [2015] * 4, "review_id": range(8)})
        self.predictions = pd.DataFrame({"review_id": range(8), "model": "lr", "period": "p2013", "seed": 0,
                                         "score": [0.1, 0.9, 0.1, 0.9, 0.9, 0.9, 0.1, 0.9]})

    def test_one_line_per_cell(self):
        table = evaluation.score_table(self.predictions, self.cells, self.rows, repeats=50)
        self.assertEqual(table["year"].tolist(), [2014, 2015])
        self.assertEqual(table["macro_f1"].tolist()[0], 1.0)
        self.assertLess(table["macro_f1"].tolist()[1], 1.0)

    def test_missing_predictions_are_reported(self):
        with self.assertRaisesRegex(ValueError, "belum punya prediksi"):
            evaluation.score_table(self.predictions.iloc[:-1], self.cells, self.rows, repeats=50)

    def test_seeds_are_scored_separately_then_averaged(self):
        second = self.predictions.assign(seed=1, score=[0.1, 0.9, 0.1, 0.9, 0.1, 0.9, 0.1, 0.9])
        one = evaluation.score_table(self.predictions, self.cells, self.rows, repeats=50)
        both = evaluation.score_table(pd.concat([self.predictions, second]), self.cells, self.rows, repeats=50)
        self.assertEqual(both["seeds"].tolist(), [2, 2])
        self.assertAlmostEqual(both["macro_f1"][1], (one["macro_f1"][1] + 1.0) / 2)


if __name__ == "__main__":
    unittest.main()
