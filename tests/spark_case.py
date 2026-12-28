"""Satu sesi Spark kecil yang dipakai bersama oleh semua tes."""
import unittest

from temporal_sentiment.config import load_config
from temporal_sentiment.session import get_spark

# Untuk data beberapa baris, menyusun kode Java justru lebih lama daripada menjalankannya.
FAST = {"spark.sql.codegen.wholeStage": "false", "spark.sql.codegen.factoryMode": "NO_CODEGEN",
        "spark.sql.adaptive.enabled": "false", "spark.sql.shuffle.partitions": "1"}


class SparkCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config()
        cls.spark = get_spark(cls.cfg, "tes", cores="2", driver_memory="1g", shuffle_partitions=1)
        for key, value in FAST.items():
            cls.spark.conf.set(key, value)
