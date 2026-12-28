"""TF-IDF dan Logistic Regression di Spark MLlib."""
import pandas as pd
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.feature import IDF, CountVectorizer, NGram, Normalizer, RegexTokenizer, SQLTransformer
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from .config import output_path, processed_path
from .data import load_reviews
from .evaluation import THRESHOLD, macro_f1, save_predictions
from .sampling import training_pool

# logistic       : data latih yang sama dengan DistilBERT, hanya isi ulasan
# logistic_pool  : semua ulasan di periode latih, dengan bobot supaya kedua label seimbang
# logistic_title : sama seperti logistic, tetapi judul ikut dipakai
VARIANTS = ("logistic", "logistic_pool", "logistic_title")
# Kata dengan apostrof tetap satu ("don't"), dan emoji dihitung sebagai kata.
TOKEN = r"[\p{L}\p{N}]+(?:'\p{L}+)?|\p{So}"


def text_features(cfg):
    """Teks menjadi TF-IDF dari kata tunggal dan pasangan kata, dengan panjang vektor disamakan."""
    options = cfg["baseline"]
    return Pipeline(stages=[
        RegexTokenizer(inputCol="text", outputCol="words_", pattern=TOKEN, gaps=False, toLowercase=False),
        NGram(inputCol="words_", outputCol="pairs_", n=2),
        SQLTransformer(statement="SELECT *, concat(words_, pairs_) AS terms_ FROM __THIS__"),
        CountVectorizer(inputCol="terms_", outputCol="counts_", vocabSize=options["vocabulary"], minDF=options["min_documents"]),
        IDF(inputCol="counts_", outputCol="tfidf_"),
        Normalizer(inputCol="tfidf_", outputCol="features", p=2.0)])


def add_weights(rows):
    """Bobot per ulasan supaya jumlah bobot kedua label sama."""
    counts = {r["label"]: r["count"] for r in rows.groupBy("label").count().collect()}
    total = sum(counts.values())
    return rows.withColumn("weight", F.when(F.col("label") == 0, total / (2 * counts[0])).otherwise(total / (2 * counts[1])))


def validation_f1(model, features):
    correct = (vector_to_array("probability")[1] >= THRESHOLD) == (F.col("label") == 1)
    recall = {r["label"]: r["recall"] for r in model.transform(features).groupBy("label")
              .agg(F.avg(correct.cast("double")).alias("recall")).collect()}
    return macro_f1(recall[0], recall[1])


def fit_logistic(train, val, cfg, weighted=False):
    """Latih dengan beberapa nilai regularisasi, lalu pilih yang F1 macro validasinya paling tinggi."""
    features = text_features(cfg).fit(train)
    keep = ["label", "features"] + (["weight"] if weighted else [])
    fitted = features.transform(add_weights(train) if weighted else train).select(*keep).cache()
    checked = features.transform(val).select("label", "features").cache()
    options, records, models = cfg["baseline"], [], []
    for value in options["regularization"]:
        # standardization dimatikan karena panjang vektor TF-IDF sudah disamakan.
        logistic = LogisticRegression(regParam=value, maxIter=options["max_iterations"], tol=options["tolerance"],
                                      standardization=False)
        model = (logistic.setWeightCol("weight") if weighted else logistic).fit(fitted)
        models.append(model)
        records.append({"regularization": value, "macro_f1": validation_f1(model, checked),
                        "iterations": model.summary.totalIterations})
    fitted.unpersist(), checked.unpersist()
    table = pd.DataFrame(records)
    best = int(table["macro_f1"].idxmax())
    table["chosen"] = table.index == best
    return PipelineModel(stages=[*features.stages, models[best]]), table


def predict(model, rows):
    """Peluang positif untuk tiap ulasan."""
    return model.transform(rows).select("review_id", vector_to_array("probability")[1].alias("score"))


def word_weights(model):
    """Bobot tiap kata. Negatif berarti menandai ulasan negatif."""
    counter = next(stage for stage in model.stages if hasattr(stage, "vocabulary"))
    return pd.Series(model.stages[-1].coefficients.toArray(), index=counter.vocabulary)


def strongest_words(model, count):
    """Kata yang paling menandai tiap label, urut dari yang paling kuat."""
    weights = word_weights(model).sort_values()
    sides = {"negatif": weights.head(count), "positif": weights.tail(count)[::-1]}
    return pd.concat([pd.DataFrame({"side": side, "rank": range(1, len(part) + 1), "term": part.index, "weight": part.to_numpy()})
                      for side, part in sides.items()], ignore_index=True)


def run(spark, period, variant, cfg):
    """Latih satu variasi untuk satu periode, simpan model dan prediksinya. Hasilnya model dan tabel validasi."""
    samples, cells, tests = (spark.read.parquet(str(processed_path(cfg, name))) for name in ("samples", "cells", "tests"))
    samples = samples.where(F.col("period") == period)
    train, val = (samples.where(F.col("part") == part) for part in ("train", "val"))
    tests = tests.join(F.broadcast(cells.where(F.col("period") == period).select("review_id").distinct()), "review_id")
    if variant == "logistic_pool":
        train = training_pool(load_reviews(spark, cfg), period, cfg)
    if variant == "logistic_title":
        train, val, tests = (rows.withColumn("text", F.concat_ws(" ", "title", "text")) for rows in (train, val, tests))
    model, validation = fit_logistic(train, val, cfg, weighted=variant == "logistic_pool")
    model.write().overwrite().save(str(output_path(cfg, "models", f"{variant}-{period}")))
    save_predictions(predict(model, tests).toPandas(), output_path(cfg, "predictions"), variant, period)
    return model, validation.assign(model=variant, period=period)
