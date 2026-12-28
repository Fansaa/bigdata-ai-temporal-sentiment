"""Fine-tuning DistilBERT dan prediksinya di GPU.

Setiap run adalah satu periode dan satu seed. Hasilnya langsung disimpan, jadi kalau prosesnya berhenti di tengah jalan,
run yang sudah selesai dilewati ketika notebook dijalankan lagi.
"""
import json
import math
import platform
import time
import warnings

import numpy as np
import pandas as pd
import torch

# Di notebook tanpa ipywidgets, tqdm hanya berganti tampilan, jadi peringatannya disembunyikan.
warnings.filterwarnings("ignore", message="IProgress not found")
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from .evaluation import THRESHOLD, macro_f1, prediction_file, save_predictions

# Lapisan klasifikasi memang belum ada di bobot awalnya, jadi laporan pemuatannya tidak perlu ditampilkan tiap run.
transformers.logging.set_verbosity_error()
transformers.logging.disable_progress_bar()

MODEL = "distilbert"
GROUP = 50


def batches(lengths, size, rng=None):
    """Bagi indeks ulasan menjadi batch yang panjang teksnya mirip, supaya padding sedikit.

    Dengan rng urutannya tetap acak: ulasan diacak dulu, baru diurutkan di dalam kelompok kecil.
    """
    lengths = np.asarray(lengths)
    if rng is None:
        order = np.argsort(lengths, kind="stable")
    else:
        groups = np.split(rng.permutation(len(lengths)), range(size * GROUP, len(lengths), size * GROUP))
        order = np.concatenate([group[np.argsort(lengths[group], kind="stable")] for group in groups])
    chunks = [order[start:start + size] for start in range(0, len(order), size)]
    return chunks if rng is None else [chunks[i] for i in rng.permutation(len(chunks))]


def collate(token_ids, pad, device):
    """Samakan panjang satu batch dan tandai bagian yang hanya padding."""
    longest = max(map(len, token_ids))
    ids = torch.full((len(token_ids), longest), pad, dtype=torch.long)
    mask = torch.zeros_like(ids)
    for row, tokens in enumerate(token_ids):
        ids[row, :len(tokens)] = torch.tensor(tokens)
        mask[row, :len(tokens)] = 1
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device)}


def load(loader, options, **settings):
    """Muat dari cache kalau sudah pernah diunduh, jadi training tetap jalan walaupun internet mati."""
    settings["revision"] = options["revision"]
    try:
        return loader.from_pretrained(options["model"], local_files_only=True, **settings)
    except OSError:
        return loader.from_pretrained(options["model"], **settings)


class Classifier:
    """DistilBERT dengan dua kelas, beserta tokenizer dan perangkat yang dipakai."""

    def __init__(self, options, seed, device=None):
        self.options, self.device = options, device or ("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.tokenizer = load(AutoTokenizer, options)
        self.model = load(AutoModelForSequenceClassification, options, num_labels=2, dtype=torch.float32).to(self.device)

    def encode(self, texts):
        return self.tokenizer(list(texts), truncation=True, max_length=self.options["max_tokens"])["input_ids"]

    def forward(self, tokens, rows):
        inputs = collate([tokens[i] for i in rows], self.tokenizer.pad_token_id, self.device)
        # Di GPU perhitungannya memakai bfloat16, jadi lebih cepat dan memorinya lebih sedikit. Bobotnya tetap float32.
        with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
            return self.model(**inputs).logits.float()

    def optimizer(self, steps):
        """AdamW. Bias dan LayerNorm tidak ikut weight decay, sesuai kebiasaan fine-tuning BERT."""
        parameters = list(self.model.parameters())
        groups = [{"params": [p for p in parameters if p.ndim > 1], "weight_decay": self.options["weight_decay"]},
                  {"params": [p for p in parameters if p.ndim <= 1], "weight_decay": 0.0}]
        optimizer = torch.optim.AdamW(groups, lr=self.options["learning_rate"], fused=True)
        warmup = int(steps * self.options["warmup_fraction"])
        return optimizer, get_linear_schedule_with_warmup(optimizer, warmup, steps)

    def train(self, tokens, labels, val_tokens, val_labels):
        """Latih sebanyak epochs. Catatan tiap epoch berisi loss dan F1 macro validasi."""
        size, epochs = self.options["batch_size"], self.options["epochs"]
        lengths, labels = [len(t) for t in tokens], torch.tensor(np.array(labels), dtype=torch.long)
        optimizer, schedule = self.optimizer(epochs * math.ceil(len(tokens) / size))
        history = []
        for epoch in range(1, epochs + 1):
            self.model.train()
            started, total = time.perf_counter(), 0.0
            for rows in batches(lengths, size, self.rng):
                loss = torch.nn.functional.cross_entropy(self.forward(tokens, rows), labels[rows].to(self.device))
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                schedule.step()
                total += loss.detach() * len(rows)
            record = {"epoch": epoch, "loss": float(total) / len(tokens), "val_macro_f1": self.score(val_tokens, val_labels),
                      "seconds": round(time.perf_counter() - started)}
            history.append(record)
            print(f"  epoch {epoch}: loss {record['loss']:.4f}, F1 macro validasi {record['val_macro_f1']:.4f}, "
                  f"{record['seconds']} detik")
        return history

    @torch.inference_mode()
    def predict(self, tokens):
        """Peluang positif untuk tiap ulasan, dengan urutan yang sama seperti masukannya."""
        self.model.eval()
        scores = np.empty(len(tokens), dtype=np.float32)
        for rows in batches([len(t) for t in tokens], self.options["eval_batch_size"]):
            scores[rows] = self.forward(tokens, rows).softmax(dim=-1)[:, 1].cpu().numpy()
        return scores

    def score(self, tokens, labels):
        correct, labels = (self.predict(tokens) >= THRESHOLD) == np.asarray(labels, dtype=bool), np.asarray(labels)
        return float(macro_f1(correct[labels == 0].mean(), correct[labels == 1].mean()))


def train_run(period, seed, cfg, samples, cells, tests, folder, device=None):
    """Latih satu periode dengan satu seed, lalu simpan prediksi untuk semua ulasan ujinya."""
    target = prediction_file(folder, MODEL, period, seed)
    if target.exists():
        print(f"{period} seed {seed}: sudah ada, dilewati.")
        return target
    # Dibuat di awal, jadi folder yang salah ketahuan sebelum pelatihan, bukan sesudahnya.
    target.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    rows = samples[samples["period"] == period].sort_values("review_id")
    train, val = rows[rows["part"] == "train"], rows[rows["part"] == "val"]
    test = tests[tests["review_id"].isin(cells.loc[cells["period"] == period, "review_id"])]
    classifier = Classifier(cfg["distilbert"], seed, device)
    print(f"{period} seed {seed}: {len(train):,} ulasan latih, {len(test):,} ulasan uji, perangkat {classifier.device}")
    history = classifier.train(classifier.encode(train["text"]), train["label"], classifier.encode(val["text"]), val["label"])
    scores = classifier.predict(classifier.encode(test["text"]))
    # Satu model per periode disimpan supaya bisa dicoba tanpa training ulang. Seed berikutnya menimpa yang lama.
    for part in (classifier.model, classifier.tokenizer):
        part.save_pretrained(target.parents[1] / "models" / f"{MODEL}-{period}")
    record = {"period": period, "seed": seed, "settings": cfg["distilbert"], "history": history,
              "minutes": round((time.perf_counter() - started) / 60, 1), "torch": torch.__version__,
              "transformers": transformers.__version__, "python": platform.python_version(),
              "device": torch.cuda.get_device_name() if classifier.device == "cuda" else classifier.device}
    target.with_suffix(".json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    save_predictions(pd.DataFrame({"review_id": test["review_id"].to_numpy(), "score": scores}), folder, MODEL, period, seed)
    print(f"  selesai dalam {record['minutes']} menit, tersimpan di {target.name}")
    return target
