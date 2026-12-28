import unittest
from datetime import datetime, timezone

from pyspark.sql import functions as F

from temporal_sentiment import data
from tests.spark_case import SparkCase


def review(user, product, year, rating, text, title="Judul", month=6, day=15, hour=0):
    moment = datetime(year, month, day, hour, tzinfo=timezone.utc)
    return (float(rating), title, text, product, user, int(moment.timestamp() * 1000), 0, True)


CLEANED = {
    "Great<br />game &#34;yes&#34; don\u2019t": 'great game "yes" don\'t',
    # Hanya tag, tautan, atau sebutan bintang
    "5 stars": "", "Five Stars!": "", "\u2b50\ufe0f\u2b50\ufe0f": "", "[[VIDEOID:abc123]]": "",
    "https://a.co/b1": "", "<br />": "", "!!!": "", None: "",
    # Sebutan bintang di tengah kalimat
    "I give it 4 out of 5 stars overall": "i give it overall", "solid 4/5 from me": "solid from me",
    "4.5 stars, nice": ", nice",
    # Mirip nilai, tetapi bukan
    "two star wars games": "two star wars games", "bought 4/5/2014": "bought 4/5/2014",
    "10/10 would play": "10/10 would play", "i <3 this": "i <3 this", "playstation all-stars": "playstation all-stars",
    "Better than [[ASIN:B000123 Halo 3]] by far": "better than halo 3 by far",
}


class CleanTextTest(SparkCase):
    def test_clean_text(self):
        rows = self.spark.createDataFrame(list(enumerate(CLEANED)), "i int, t string")
        cleaned = [r.t for r in rows.select("i", data.clean_text(F.col("t")).alias("t")).orderBy("i").collect()]
        for raw, expected, result in zip(CLEANED, CLEANED.values(), cleaned, strict=True):
            with self.subTest(raw=raw):
                self.assertEqual(result, expected)


class CleanReviewsTest(SparkCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        rows = [
            # Duplikat persis, lalu ulasan yang sama dengan bintang berbeda
            review("dup", "a", 2015, 5, "Fun game"), review("dup", "a", 2014, 5, "Fun game"), review("dup", "a", 2014, 1, "Fun game"),
            review("rep1", "a", 2014, 5, "Good!"), review("rep1", "b", 2015, 5, "good"), review("rep2", "c", 2015, 5, "good"),
            *[review("lab", str(n), 2014, n, f"text {n}") for n in range(1, 6)],
            review("cnt", "a", 2014, 5, "<br />Really  good<br />game"), review("cnt", "b", 2014, 5, "5 stars"),
            review("spa", "a", 2021, 5, "Muy buen juego, a mi hijo le encanta"), review("spa", "b", 2021, 5, "Excelente"),
            review("spa", "c", 2021, 5, "Los Santos is a big city and the missions are fun"),
            review("spa", "d", 2021, 5, "Great game for my son"),
            review("utc", "a", 2013, 5, "x", month=12, day=31, hour=23),
        ]
        cls.table = data.clean_reviews(cls.spark.createDataFrame(rows, data.REVIEW_SCHEMA)).toPandas()

    def of(self, user, sort="parent_asin"):
        return self.table[self.table["user_id"] == user].sort_values(sort)

    def test_exact_duplicate_keeps_the_earliest(self):
        rows = self.of("dup", "rating")
        self.assertEqual(rows["rating"].tolist(), [1, 5])
        self.assertEqual(rows["year"].tolist(), [2014, 2014])

    def test_repeated_text_is_per_user(self):
        self.assertEqual(self.of("rep1")["repeated"].tolist(), [False, True])
        self.assertEqual(self.of("rep2")["repeated"].tolist(), [False])

    def test_labels(self):
        labels = self.of("lab")["label"].astype("object")
        self.assertEqual([None if value != value else int(value) for value in labels], [0, 0, None, 1, 1])

    def test_word_count_ignores_noise(self):
        self.assertEqual(self.of("cnt")["words"].tolist(), [3, 0])

    def test_spanish_is_flagged(self):
        self.assertEqual(self.of("spa")["spanish"].tolist(), [True, True, False, False])

    def test_year_uses_utc(self):
        self.assertEqual(self.of("utc")["year"].tolist(), [2013])

    def test_review_id_is_unique(self):
        self.assertTrue(self.table["review_id"].is_unique)


class ProductTableTest(SparkCase):
    def test_first_year_counts_every_rating(self):
        reviews = self.spark.createDataFrame([("a", 2011, 3), ("a", 2015, 5), ("b", 2015, 5)],
                                             "parent_asin string, year int, rating int")
        products = self.spark.createDataFrame([("a", "PC", 9.5, 2010)],
                                              "parent_asin string, platform string, price double, available_year int")
        rows = data.product_table(reviews, products).orderBy("parent_asin").collect()
        self.assertEqual([(r.parent_asin, r.first_year, r.reviews, r.platform) for r in rows],
                         [("a", 2011, 2, "PC"), ("b", 2015, 1, None)])


if __name__ == "__main__":
    unittest.main()
