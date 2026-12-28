import unittest
from collections import Counter

from pyspark.sql import functions as F

from temporal_sentiment import sampling
from tests.spark_case import SparkCase

SCHEMA = ("review_id long, parent_asin string, year int, label int, text string, "
          "repeated boolean, spanish boolean, first_year int")
SETTINGS = {"seed": 7, "last_year": 2015, "train_per_label": 60, "test_per_label": 25, "val_per_label": 10,
            "unseen_products": 20, "val_reviews": 10, "base_reviews": 20}


def synthetic():
    """Produk a* sudah ada sejak 2012 dan terus diulas, produk n* baru muncul di 2014."""
    rows, number = [], 0
    for product in range(40):
        for year in (2012, 2013, 2014, 2015):
            for copy in range(10):
                number += 1
                rows.append((number, f"a{product}", year, int(copy >= 4), "teks", False, False, 2012))
    for product in range(20):
        for year in (2014, 2015):
            for copy in range(10):
                number += 1
                # Tahun 2015 hanya punya sedikit ulasan negatif di produk baru.
                label = int(copy >= 4) if year == 2014 else int(not (copy == 0 and product < 7))
                rows.append((number, f"n{product}", year, label, "teks", False, False, 2014))
    unusable = [(None, "teks", False, False), (1, "", False, False), (1, "teks", True, False), (1, "teks", False, True)]
    for label, text, repeated, spanish in unusable:
        number += 1
        rows.append((number, "a0", 2014, label, text, repeated, spanish, 2012))
    return rows


class SamplingTest(SparkCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.cfg = cls.cfg | {"sampling": SETTINGS, "periods": {"p2013": [2012, 2013]}}
        cls.rows = synthetic()
        cls.unusable = {row[0] for row in cls.rows[-4:]}
        cls.reviews = cls.spark.createDataFrame(cls.rows, SCHEMA)
        cls.roles = sampling.assign_roles(cls.reviews, "p2013", cls.cfg).cache()
        cls.sample = sampling.training_sample(cls.roles, cls.cfg).toPandas()
        cls.cells = sampling.test_cells(cls.reviews, cls.roles, "p2013", cls.cfg).toPandas()
        cls.role_table = cls.roles.toPandas()
        cls.product = {row[0]: row[1] for row in cls.rows}
        cls.label = {row[0]: row[3] for row in cls.rows}

    def ids(self, cell, year=None):
        rows = self.cells[self.cells["cell"] == cell]
        return set((rows if year is None else rows[rows["year"] == year])["review_id"])

    def products_with_role(self, role):
        return set(self.role_table.loc[self.role_table["role"] == role, "parent_asin"])

    def test_only_usable_reviews(self):
        used = set(self.cells["review_id"]) | set(self.role_table["review_id"])
        self.assertFalse(used & self.unusable)

    def test_unseen_products_never_reach_training(self):
        self.assertTrue(self.products_with_role("base_unseen"))
        self.assertFalse(self.products_with_role("base_unseen") & self.products_with_role("train"))

    def test_training_sample_is_balanced_and_from_the_pool(self):
        pool = set(self.role_table.loc[self.role_table["role"] == "train", "review_id"])
        chosen = self.sample[self.sample["part"] == "train"]
        self.assertTrue(set(chosen["review_id"]) <= pool)
        self.assertEqual(Counter(chosen["label"]), {0: 60, 1: 60})

    def test_new_products_appear_after_the_period(self):
        self.assertTrue(self.ids("new"))
        self.assertTrue(all(self.product[i].startswith("n") for i in self.ids("new")))

    def test_held_out_products_are_neither_known_nor_new(self):
        held_out = self.products_with_role("base_unseen")
        seen_later = {self.product[i] for i in self.ids("known") | self.ids("new")}
        self.assertFalse(seen_later & held_out)

    def test_every_cell_is_balanced(self):
        for (cell, year), rows in self.cells.groupby(["cell", "year"]):
            with self.subTest(cell=cell, year=year):
                counts = Counter(self.label[i] for i in rows["review_id"])
                self.assertEqual(counts[0], counts[1])
                self.assertLessEqual(counts[0], SETTINGS["test_per_label"])

    def test_few_negatives_shrink_the_positives(self):
        self.assertEqual(len(self.ids("new", 2015)), 14)

    def test_future_cells_start_after_the_period(self):
        future = self.cells[self.cells["cell"].isin(["year", "known", "new"])]
        self.assertEqual(set(future["year"]), {2014, 2015})

    def test_row_order_does_not_matter(self):
        shuffled = self.spark.createDataFrame(self.rows[::-1], SCHEMA).repartition(3)
        roles = sampling.assign_roles(shuffled, "p2013", self.cfg)
        cells = sampling.test_cells(shuffled, roles, "p2013", self.cfg).toPandas()
        as_set = lambda table: set(table[["review_id", "cell", "year"]].itertuples(index=False, name=None))
        self.assertEqual(as_set(cells), as_set(self.cells))

    def test_year_cell_is_shared_between_periods(self):
        cfg = self.cfg | {"periods": {"p2013": [2012, 2013], "p2012": [2012, 2012]}}
        roles = sampling.assign_roles(self.reviews, "p2012", cfg)
        cells = sampling.test_cells(self.reviews, roles, "p2012", cfg).toPandas()
        other = set(cells[(cells["cell"] == "year") & (cells["year"] == 2015)]["review_id"])
        self.assertEqual(other, self.ids("year", 2015))

    def test_model_data_has_text_for_every_review(self):
        extra = {"title": "judul", "words": 1, "platform": "PC", "price": 9.5, "available_year": 2012}
        reviews = self.reviews.withColumns({name: F.lit(value) for name, value in extra.items()})
        tables = {name: table.toPandas() for name, table in sampling.model_data(reviews, self.cfg).items()}
        self.assertEqual(sorted(tables["samples"]["review_id"]), sorted(self.sample["review_id"]))
        self.assertEqual(set(tables["tests"]["review_id"]), set(self.cells["review_id"]))
        self.assertTrue(tables["tests"]["review_id"].is_unique)
        self.assertEqual(set(tables["samples"]["text"]) | set(tables["tests"]["text"]), {"teks"})

    def test_training_pool_is_everything_marked_for_training(self):
        reviews = self.reviews.withColumn("title", F.lit("judul"))
        pool = {r.review_id for r in sampling.training_pool(reviews, "p2013", self.cfg).collect()}
        self.assertEqual(pool, set(self.role_table.loc[self.role_table["role"] == "train", "review_id"]))


if __name__ == "__main__":
    unittest.main()
