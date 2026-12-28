"""Baca ulasan dan data produk mentah, bersihkan, lalu simpan sebagai Parquet."""
from pyspark.sql import Window
from pyspark.sql import functions as F

from .config import processed_path, raw_path

REVIEW_FILE, PRODUCT_FILE = "Video_Games.jsonl", "meta_Video_Games.jsonl"
REVIEW_SCHEMA = ("rating double, title string, text string, parent_asin string, user_id string, "
                 "timestamp long, helpful_vote long, verified_purchase boolean")
PRODUCT_SCHEMA = "parent_asin string, categories array<string>, price string, details map<string,string>"

# Label dibuat dari bintang, jadi sebutan bintang di dalam teks sama dengan kunci jawaban.
NUMBER = r"(?:[0-5](?:[.,]5)?|zero|one|two|three|four|five)"
STAR_MENTIONS = (rf"\b{NUMBER}[\s-]*(?:out\s*of\s*(?:5|five)[\s-]*)?stars?\b(?!\s*(?:wars|trek|fox|ocean))"
                 rf"|\b{NUMBER}\s*out\s*of\s*(?:5|five)\b"
                 r"|(?<![\d/.])[0-5](?:[.,]5)?\s*/\s*5(?![\d/])"
                 r"|[\u2605\u2606\u2B50\x{1F31F}]\uFE0F?")
# Dijalankan pada huruf kecil. Kode HTML diubah dulu supaya tag yang ikut tersandi juga terhapus.
BEFORE = (("&amp;", "&"), ("&(?:#34|quot);", '"'), ("&(?:#39|#x27|apos|[lr]squo|#821[67]);", "'"),
          ("&(?:#60|lt);", "<"), ("&(?:#62|gt);", ">"), (r"&#?\w{2,8};", " "), ("</?[a-z][^<>]*>", " "),
          (r"\[\[asin:\S+\s*([^\]]*)\]\]", "$1"), (r"\[\[[^\]]*\]\]", " "), (r"(?:https?://|www\.)\S+", " "))
FANCY, PLAIN = "\u2018\u2019\u201b\u2032\u00b4`\u201c\u201d\u201e\u2033\u2013\u2014", "''''''\"\"\"\"--"
# Yang terakhir mengosongkan teks tanpa huruf, angka, atau emoji, misalnya "!!!".
AFTER = ((STAR_MENTIONS, " "), (r"[\s\p{Z}]+", " "), (r"^[^\p{L}\p{N}\p{So}]+$", ""))

# Kata yang hampir pasti bahasa Spanyol, lalu kata tugas yang kadang muncul juga di teks Inggris ("LA Noire").
SPANISH = ("muy para juego juegos excelente exelente bueno buena buen buenas producto gusta gustó gusto encanta encantó "
           "encanto recomendado recomiendo pero una que calidad gracias funciona perfecto todo todos llegó llego hijo mi "
           "los las por como está esta es del le lo se su").split()
SPANISH_COMMON = "el la con de y en un sin más mas bien fácil facil cómodo comodo control sonido controles tiempo uso".split()


def read_reviews(spark, cfg):
    return spark.read.schema(REVIEW_SCHEMA).json(str(raw_path(cfg, REVIEW_FILE)))


def read_products(spark, cfg):
    raw = spark.read.schema(PRODUCT_SCHEMA).json(str(raw_path(cfg, PRODUCT_FILE)))
    released = F.regexp_extract(F.col("details")["Date First Available"], r"(\d{4})\s*$", 1)
    return raw.dropDuplicates(["parent_asin"]).select(
        "parent_asin", F.get("categories", F.lit(1)).alias("platform"),
        F.col("price").try_cast("double").alias("price"), released.try_cast("int").alias("available_year"))


def clean_text(column):
    """Huruf kecil, tanpa tag, tautan, dan sebutan bintang. Tanda kutip dari HP disamakan dengan yang biasa."""
    text = F.lower(F.coalesce(column, F.lit("")))
    for pattern, replacement in BEFORE:
        text = F.regexp_replace(text, pattern, replacement)
    text = F.translate(text, FANCY, PLAIN)
    for pattern, replacement in AFTER:
        text = F.regexp_replace(text, pattern, replacement)
    return F.trim(text)


def is_spanish(text):
    """Aturan sederhana berdasarkan kata umum. Teks pendek hanya dinilai dari kata yang hampir pasti Spanyol."""
    words = F.filter(F.split(text, r"[^\p{L}]+"), lambda word: word != "")
    strong = F.size(F.filter(words, lambda word: word.isin(SPANISH)))
    common = F.size(F.filter(words, lambda word: word.isin(SPANISH + SPANISH_COMMON)))
    return ((strong > 0) & (strong >= 0.5 * F.size(words))) | ((common >= 2) & (common >= 0.25 * F.size(words)))


def clean_reviews(reviews):
    """Satu baris per ulasan unik, dengan teks bersih, label, dan penanda untuk pemilihan data model."""
    title, text = (F.trim(F.coalesce(name, F.lit(""))) for name in ("title", "text"))
    moment = F.timestamp_millis("timestamp")
    cleaned = reviews.select(
        F.xxhash64("user_id", "parent_asin", "timestamp", "rating", title, text).alias("review_id"),
        F.xxhash64("parent_asin", "rating", title, text).alias("same_review"),
        "user_id", "parent_asin", "timestamp", F.year(moment).alias("year"), F.month(moment).alias("month"),
        F.col("rating").cast("int").alias("rating"),
        F.when(F.col("rating") <= 2, 0).when(F.col("rating") >= 4, 1).alias("label"),
        clean_text(F.col("title")).alias("title"), clean_text(F.col("text")).alias("text"),
        F.col("verified_purchase").alias("verified"), F.col("helpful_vote").alias("helpful"))
    # Pengelompokan per pengguna juga membuat teks bersih cukup dihitung sekali, dan kedua window di bawah
    # tidak perlu memindahkan data lagi.
    rows = cleaned.repartition("user_id").select(
        "*", F.regexp_count("text", F.lit(r"\S+")).alias("words"),
        F.xxhash64(F.trim(F.regexp_replace("text", r"[^\p{L}\p{N}]+", " "))).alias("same_text"))
    duplicates = Window.partitionBy("user_id", "same_review").orderBy("timestamp", F.desc("helpful"), "verified")
    repeats = Window.partitionBy("user_id", "same_text").orderBy("timestamp", "review_id")
    return (rows.withColumn("copy", F.row_number().over(duplicates)).where("copy = 1")
            .withColumn("repeated", F.row_number().over(repeats) > 1)
            .withColumn("spanish", is_spanish(F.col("text")))
            .drop("copy", "same_review", "same_text", "timestamp"))


def product_table(reviews, products):
    """Satu baris per produk, dengan tahun ulasan pertamanya."""
    history = reviews.groupBy("parent_asin").agg(F.min("year").alias("first_year"), F.count("*").alias("reviews"))
    return history.join(products, "parent_asin", "left")


def write_reviews(reviews, cfg):
    (reviews.repartition("year", F.pmod("review_id", F.lit(4)))
     .write.mode("overwrite").partitionBy("year").parquet(str(processed_path(cfg, "reviews"))))


def write_products(products, cfg):
    products.coalesce(1).write.mode("overwrite").parquet(str(processed_path(cfg, "products")))


def load_reviews(spark, cfg):
    """Ulasan bersih yang sudah digabung dengan data produknya."""
    products = spark.read.parquet(str(processed_path(cfg, "products")))
    return spark.read.parquet(str(processed_path(cfg, "reviews"))).join(F.broadcast(products), "parent_asin")
