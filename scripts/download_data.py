"""Unduh data mentah dari Hugging Face, lalu cocokkan SHA-256-nya.

python scripts/download_data.py

Kalau terputus, jalankan lagi. Unduhan dilanjutkan dari bagian terakhir.
"""
import hashlib
import shutil
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from temporal_sentiment.config import load_config, raw_path

SOURCE = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw"
FILES = {
    "Video_Games.jsonl": ("review_categories", 2_682_948_518,
                          "7bde9e0a039bdb321e993bfe78a6c7d438fb1504b1ad152c0cb6a33a8b7cb26a"),
    "meta_Video_Games.jsonl": ("meta_categories", 437_375_785,
                               "3ad94dfaa8dfed23c5f420aa9ddec415d00f2b8ec9f2d796f487b4b2c4d256de"),
}
BLOCK = 1 << 20


def sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(url, target, size):
    """Sambung dari ukuran file yang sudah ada sampai lengkap."""
    have = target.stat().st_size if target.exists() else 0
    if have >= size:
        return
    request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
    with urllib.request.urlopen(request, timeout=60) as response:
        # Status 206 berarti server melanjutkan. Selain itu, isinya dikirim lagi dari awal.
        with open(target, "ab" if response.status == 206 else "wb") as file:
            shutil.copyfileobj(response, file, BLOCK)


def main():
    cfg = load_config()
    for name, (folder, size, digest) in FILES.items():
        target = raw_path(cfg, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"{name}: {size / 2**20:,.0f} MB")
        download(f"{SOURCE}/{folder}/{name}", target, size)
        if sha256(target) != digest:
            raise SystemExit(f"Isi {target} berbeda dari sumber resmi. Hapus file itu, lalu jalankan lagi.")
        print("  lengkap, SHA-256 cocok")


if __name__ == "__main__":
    main()
