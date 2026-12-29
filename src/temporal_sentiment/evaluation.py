"""F1 macro, recall, dan rentang kepercayaan 95% dengan bootstrap per produk.

Ulasan untuk produk yang sama cenderung mirip, jadi yang diambil ulang adalah produknya, bukan ulasannya.
"""
from pathlib import Path

import numpy as np
import pandas as pd

THRESHOLD, CHUNK = 0.5, 200
KEYS = ["model", "period", "cell", "year"]


def prediction_file(folder, model, period, seed):
    return Path(folder) / f"{model}-{period}-{seed}.parquet"


def save_predictions(table, folder, model, period, seed=0):
    """Simpan review_id dan score. Berkas baru muncul setelah lengkap, jadi berkas yang ada pasti utuh."""
    target = prediction_file(folder, model, period, seed)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial")
    table.assign(model=model, period=period, seed=seed).to_parquet(partial, index=False)
    partial.replace(target)


def load_predictions(folder):
    return pd.concat([pd.read_parquet(path) for path in sorted(Path(folder).glob("*.parquet"))], ignore_index=True)


def macro_f1(recall_negative, recall_positive):
    """F1 macro untuk data yang jumlah kedua labelnya sama, dihitung dari recall tiap label."""
    negative = 2 * recall_negative / (2 + recall_negative - recall_positive)
    positive = 2 * recall_positive / (2 + recall_positive - recall_negative)
    return (negative + positive) / 2


def count_by_product(rows, products):
    """Jumlah ulasan (label, produk) dan jumlah tebakan benar (label, seed, produk)."""
    label = rows["label"].to_numpy()
    scores = rows.drop(columns=["label", "parent_asin"]).to_numpy()
    correct = (scores >= THRESHOLD) == label[:, None].astype(bool)
    product, size = products.get_indexer(rows["parent_asin"]), len(products)
    total = np.stack([np.bincount(product, label == k, size) for k in (0, 1)])
    hit = np.stack([[np.bincount(product, (label == k) & column, size) for column in correct.T] for k in (0, 1)])
    return total, hit


def recalls(total, hit, drawn):
    """Recall (label, seed, ulangan). drawn berisi nomor produk yang terambil di tiap ulangan."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return hit[..., drawn].sum(axis=-1) / total[:, None, drawn].sum(axis=-1)


def mean_f1(counted, drawn):
    """F1 macro tiap seed, lalu dirata-rata."""
    return macro_f1(*recalls(*counted, drawn)).mean(axis=0)


def every_product_once(products):
    return np.arange(products)[None]


def bootstrap(statistic, products, repeats, seed):
    """Nilai statistic(drawn) dengan rentang 95% dari banyak pengambilan ulang produk."""
    rng, values = np.random.default_rng(seed), []
    for start in range(0, repeats, CHUNK):
        size = min(CHUNK, repeats - start)
        values.append(statistic(rng.integers(products, size=(size, products))))
    low, high = np.nanpercentile(np.concatenate(values), [2.5, 97.5])
    return float(statistic(every_product_once(products))[0]), float(low), float(high)


def cell_score(rows, repeats, seed):
    """Nilai satu kelompok ulasan. Kolom selain label dan parent_asin dianggap skor, satu kolom per seed."""
    products = pd.Index(rows["parent_asin"].unique())
    counted = count_by_product(rows, products)
    negative, positive = recalls(*counted, every_product_once(len(products))).mean(axis=(1, 2))
    value, low, high = bootstrap(lambda drawn: mean_f1(counted, drawn), len(products), repeats, seed)
    return {"macro_f1": value, "ci_low": low, "ci_high": high, "recall_negative": float(negative),
            "recall_positive": float(positive), "reviews": len(rows), "products": len(products), "seeds": counted[1].shape[1]}


def compare(groups, statistic, repeats, seed):
    """Nilai statistic dari F1 macro tiap kelompok, dengan produk yang diambil ulang bersamaan untuk semua kelompok."""
    products = pd.Index(pd.concat([rows["parent_asin"] for rows in groups]).unique())
    counted = [count_by_product(rows, products) for rows in groups]
    value, low, high = bootstrap(lambda drawn: statistic(*(mean_f1(part, drawn) for part in counted)), len(products), repeats, seed)
    return {"difference": value, "ci_low": low, "ci_high": high}


def difference(first, second, repeats, seed=0):
    """Selisih F1 macro, first dikurangi second.

    Produk diambil ulang untuk keduanya sekaligus. Jadi fungsi ini berlaku untuk dua model di ulasan yang sama,
    dan juga untuk dua kelompok ulasan yang sebagian produknya sama.
    """
    return compare((first, second), lambda one, two: one - two, repeats, seed)


def decline_gap(first, second, repeats, seed=0):
    """Selisih perubahan F1 macro dua model, first dikurangi second. Nilai positif berarti first turun lebih sedikit.

    Tiap model berisi dua kelompok, yaitu ulasan tahun terakhir lalu ulasan dari masa training.
    """
    return compare((*first, *second), lambda last, base, other_last, other_base: (last - base) - (other_last - other_base), repeats, seed)


def cell_rows(predictions, cells, rows, model, period, cell, year):
    """Label, produk, dan skor semua seed untuk satu sel. Diurutkan menurut review_id."""
    chosen = cells[(cells["period"] == period) & (cells["cell"] == cell) & (cells["year"] == year)]["review_id"]
    ids = pd.Index(np.sort(chosen.to_numpy()), name="review_id")
    made = predictions[(predictions["model"] == model) & (predictions["period"] == period)]
    wide = made[made["review_id"].isin(ids)].pivot(index="review_id", columns="seed", values="score").reindex(ids)
    if wide.isna().any(axis=None) or wide.shape[1] == 0:
        raise ValueError(f"Ada ulasan di sel {cell} {year} yang belum punya prediksi {model} {period}.")
    return rows.set_axis(pd.Index(rows["review_id"])).loc[ids, ["label", "parent_asin"]].join(wide)


def score_table(predictions, cells, rows, repeats, seed=0):
    """Satu baris per model, periode, sel, dan tahun."""
    records = []
    for model, period in predictions[["model", "period"]].drop_duplicates().itertuples(index=False):
        wanted = cells[cells["period"] == period][["cell", "year"]].drop_duplicates().sort_values(["cell", "year"])
        for cell, year in wanted.itertuples(index=False):
            part = cell_rows(predictions, cells, rows, model, period, cell, year)
            records.append(dict(zip(KEYS, (model, period, cell, year))) | cell_score(part, repeats, seed))
    return pd.DataFrame(records)
