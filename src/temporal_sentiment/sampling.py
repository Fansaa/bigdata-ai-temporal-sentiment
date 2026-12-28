"""Pemilihan data latih, validasi, dan sel uji. Pemilihannya memakai hash, jadi hasilnya sama setiap dijalankan.

Sel uji tiap model:
- base_known  : masa yang sama dengan data latih, produknya dikenal model
- base_unseen : masa yang sama, tetapi produknya sengaja disisihkan dari data latih
- year        : semua ulasan di satu tahun sesudah periode latih
- known, new  : bagian dari tahun itu untuk produk yang dikenal model dan produk yang baru muncul
"""
from functools import reduce

from pyspark.sql import Window
from pyspark.sql import functions as F

from .config import processed_path

ROLE_COLUMNS = ["review_id", "parent_asin", "year", "label", "role"]
TEST_COLUMNS = ["review_id", "label", "parent_asin", "year", "words", "platform", "price", "first_year",
                "available_year", "title", "text"]


def usable(reviews):
    """Ulasan yang boleh dipakai model."""
    return reviews.where("label IS NOT NULL AND text != '' AND NOT repeated AND NOT spanish")


def bucket(column, seed, name):
    """Angka 0 sampai 99 yang selalu sama untuk nilai yang sama."""
    return F.pmod(F.xxhash64(F.col(column), F.lit(f"{seed}-{name}")), F.lit(100))


def balanced(rows, limit, by, seed):
    """Ambil sampai limit ulasan per label di setiap kelompok, selalu sama banyak untuk kedua label."""
    shuffled = Window.partitionBy(*by, "label").orderBy(F.xxhash64("review_id", F.lit(f"{seed}-order")), "review_id")
    sizes = rows.groupBy(*by).agg(
        F.least(F.count_if(F.col("label") == 0), F.count_if(F.col("label") == 1), F.lit(limit)).alias("size"))
    return (rows.withColumn("rank", F.row_number().over(shuffled)).join(F.broadcast(sizes), by)
            .where("rank <= size").drop("rank", "size"))


def assign_roles(reviews, period, cfg):
    """Bagi ulasan di periode latih menjadi train, val, base_known, dan base_unseen."""
    (start, end), options = cfg["periods"][period], cfg["sampling"]
    product, review = (bucket(name, options["seed"], name) for name in ("parent_asin", "review_id"))
    role = (F.when(product < options["unseen_products"], "base_unseen")
            .when(review < options["val_reviews"], "val")
            .when(review < options["val_reviews"] + options["base_reviews"], "base_known")
            .otherwise("train"))
    return usable(reviews).where(F.col("year").between(start, end)).withColumn("role", role)


def training_sample(roles, cfg):
    """Data latih dan validasi yang seimbang. Dipakai bersama oleh Logistic Regression dan DistilBERT."""
    options = cfg["sampling"]
    train, val = (balanced(roles.where(F.col("role") == part), options[f"{part}_per_label"], ["role"], options["seed"])
                  for part in ("train", "val"))
    return train.unionByName(val).select("review_id", "label", F.col("role").alias("part"))


def test_cells(reviews, roles, period, cfg):
    """Daftar ulasan uji. Satu ulasan bisa masuk lebih dari satu sel, misalnya year dan new."""
    (_, end), options = cfg["periods"][period], cfg["sampling"]
    trained = roles.where("role = 'train'").select("parent_asin").distinct().withColumn("trained", F.lit(True))
    base = (roles.where("role IN ('base_known', 'base_unseen')").join(trained, "parent_asin", "left")
            .where("role = 'base_unseen' OR trained")
            .select("review_id", "label", F.lit(end).alias("year"), F.col("role").alias("cell")))
    status = F.when(F.col("trained"), "known").when(F.col("first_year") > end, "new")
    future = (usable(reviews).where(F.col("year").between(end + 1, options["last_year"]))
              .join(trained, "parent_asin", "left")
              .select("review_id", "label", "year",
                      F.explode(F.array_compact(F.array(F.lit("year"), status))).alias("cell")))
    chosen = balanced(base.unionByName(future), options["test_per_label"], ["cell", "year"], options["seed"])
    return chosen.select(F.lit(period).alias("period"), "cell", "year", "review_id")


def model_data(reviews, cfg):
    """Tiga tabel untuk semua periode: data latih, daftar sel uji, dan isi ulasan ujinya."""
    samples, cells = [], []
    for period in cfg["periods"]:
        roles = assign_roles(reviews, period, cfg).select(*ROLE_COLUMNS).cache()
        samples.append(training_sample(roles, cfg).withColumn("period", F.lit(period)))
        cells.append(test_cells(reviews, roles, period, cfg))
    samples, cells = (reduce(lambda a, b: a.unionByName(b), tables).cache() for tables in (samples, cells))
    texts = reviews.select("review_id", "title", "text").join(F.broadcast(samples), "review_id")
    tests = reviews.select(*TEST_COLUMNS).join(F.broadcast(cells.select("review_id").distinct()), "review_id")
    return {"samples": texts, "cells": cells, "tests": tests}


def write_model_data(reviews, cfg):
    for name, table in model_data(reviews, cfg).items():
        table.repartition(8, "review_id").write.mode("overwrite").parquet(str(processed_path(cfg, name)))


def training_pool(reviews, period, cfg):
    """Semua ulasan yang boleh dilatih di periode itu, tanpa dibatasi dan tanpa diseimbangkan."""
    return assign_roles(reviews, period, cfg).where("role = 'train'").select("review_id", "label", "title", "text")
