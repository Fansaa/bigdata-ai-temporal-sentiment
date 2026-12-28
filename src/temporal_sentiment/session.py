"""Sesi Spark lokal. Di Windows, Java dan winutils dicari lebih dulu karena Spark memerlukannya."""
import glob
import os
import re
import sys
import warnings
from pathlib import Path

# PySpark 4.2 belum resmi mendukung pandas 3. Yang dipakai di sini hanya toPandas, jadi peringatannya disembunyikan.
warnings.filterwarnings("ignore", module=r"pyspark\.")

JAVA_VERSIONS = ("17", "21")
JAVA_FOLDERS = ("C:/Program Files/Java/jdk-21*", "C:/Program Files/Eclipse Adoptium/jdk-21*",
                "C:/Program Files/Java/jdk-17*", "C:/Program Files/Eclipse Adoptium/jdk-17*")


def java_version(folder):
    """Versi utama JDK dari berkas release, misalnya "21". None bila tidak diketahui."""
    release = Path(folder) / "release"
    found = re.search(r'JAVA_VERSION="(\d+)', release.read_text(encoding="utf-8")) if release.exists() else None
    return found.group(1) if found else None


def find_java(candidates):
    """Folder JDK pertama yang benar-benar ada isinya dan versinya didukung Spark."""
    for folder in candidates:
        if not folder or not any((Path(folder) / "bin" / name).exists() for name in ("java.exe", "java")):
            continue
        if java_version(folder) in (None, *JAVA_VERSIONS):
            return Path(folder)
    return None


def prepare_windows(options):
    installed = [folder for pattern in JAVA_FOLDERS for folder in sorted(glob.glob(pattern), reverse=True)]
    java = find_java([options.get("java_home"), os.environ.get("JAVA_HOME"), *installed])
    if java is None:
        raise RuntimeError("Java 17 atau 21 tidak ditemukan. Pasang JDK 21, lalu isi java_home di configs/local.toml.")
    folders = (options.get("hadoop_home"), os.environ.get("HADOOP_HOME"), Path.home() / ".venvs/hadoop")
    hadoop = next((Path(f) for f in folders if f and (Path(f) / "bin/winutils.exe").exists()), None)
    if hadoop is None:
        raise RuntimeError("winutils.exe tidak ditemukan. Cara memasangnya ada di README bagian Installation.")
    os.environ["JAVA_HOME"], os.environ["HADOOP_HOME"] = str(java), str(hadoop)
    os.environ["PATH"] = os.pathsep.join([str(java / "bin"), str(hadoop / "bin"), os.environ["PATH"]])


def get_spark(cfg, app="temporal-sentiment", **options):
    """Nyalakan Spark. options menimpa bagian [spark], misalnya cores="2"."""
    settings = cfg["spark"] | options
    if os.name == "nt":
        prepare_windows(settings)
    os.environ["PYSPARK_PYTHON"] = os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    from pyspark.sql import SparkSession
    spark = (SparkSession.builder.master(f"local[{settings['cores']}]").appName(app)
             .config("spark.driver.memory", settings["driver_memory"])
             .config("spark.sql.shuffle.partitions", settings["shuffle_partitions"])
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.sql.parquet.compression.codec", "zstd")
             .config("spark.sql.execution.arrow.pyspark.enabled", "true")
             .config("spark.ui.showConsoleProgress", "false")
             .config("spark.log.level", "ERROR")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def memory_note(cfg):
    """Kalimat singkat tentang RAM, supaya kekurangan RAM terlihat sebelum Spark dijalankan."""
    import psutil
    memory, wanted = psutil.virtual_memory(), float(cfg["spark"]["driver_memory"].lower().rstrip("g"))
    free = memory.available / 2**30
    note = f"RAM bebas {free:.1f} GB dari {memory.total / 2**30:.1f} GB, Spark memakai sampai {wanted:g} GB."
    if free < wanted + 1:
        note += " RAM kurang. Tutup dulu program berat seperti emulator, atau kecilkan driver_memory di configs/local.toml."
    return note
