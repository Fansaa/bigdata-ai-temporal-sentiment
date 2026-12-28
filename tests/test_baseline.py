import unittest

from temporal_sentiment import baseline
from tests.spark_case import SparkCase

POSITIVE = ["great game", "love it, works great", "really good fun", "good controller", "great price and good quality"]
NEGATIVE = ["not good", "broken on arrival", "not good at all, broken", "waste of money", "stopped working, not good"]


class BaselineTest(SparkCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.cfg["baseline"] = {"vocabulary": 200, "min_documents": 1, "max_iterations": 10, "tolerance": 1e-4,
                               "regularization": [1e-3, 1e-1]}
        texts = [(text, 1) for text in POSITIVE] + [(text, 0) for text in NEGATIVE]
        cls.rows = cls.spark.createDataFrame([(n, text, label) for n, (text, label) in enumerate(texts * 4)],
                                             "review_id long, text string, label int").cache()
        cls.model, cls.validation = baseline.fit_logistic(cls.rows, cls.rows, cls.cfg)
        cls.words = baseline.word_weights(cls.model)

    def test_words_and_pairs_become_terms(self):
        self.assertIn("not good", self.words.index)
        self.assertLess(self.words["not good"], 0)
        self.assertLess(self.words["broken"], 0)
        self.assertGreater(self.words["great"], 0)

    def test_strongest_words_start_from_the_strongest(self):
        words = baseline.strongest_words(self.model, 3).set_index(["side", "rank"])
        self.assertEqual(words.loc[("negatif", 1), "weight"], self.words.min())
        self.assertEqual(words.loc[("positif", 1), "weight"], self.words.max())
        self.assertEqual(len(words), 6)

    def test_scores_are_probability_of_positive(self):
        scores = baseline.predict(self.model, self.rows).toPandas().set_index("review_id")["score"]
        self.assertEqual(len(scores), 40)
        self.assertGreater(scores[0], 0.5)
        self.assertLess(scores[5], 0.5)

    def test_text_without_known_words_still_gets_a_score(self):
        rows = self.spark.createDataFrame([(1, "zzz"), (2, "\U0001F44D")], "review_id long, text string")
        self.assertEqual(baseline.predict(self.model, rows).count(), 2)

    def test_best_regularization_comes_from_validation(self):
        self.assertEqual(self.validation["regularization"].tolist(), [1e-3, 1e-1])
        self.assertEqual(self.validation["chosen"].sum(), 1)
        best = self.validation.loc[self.validation["macro_f1"].idxmax()]
        self.assertTrue(best["chosen"])

    def test_weights_balance_the_labels(self):
        rows = self.spark.createDataFrame([(1, 1), (2, 1), (3, 1), (4, 0)], "review_id long, label int")
        weights = {r.review_id: r.weight for r in baseline.add_weights(rows).collect()}
        self.assertAlmostEqual(weights[4], 2.0)
        self.assertAlmostEqual(weights[1] + weights[2] + weights[3], 2.0)


if __name__ == "__main__":
    unittest.main()
