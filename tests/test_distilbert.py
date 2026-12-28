import copy
import gc
import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

READY = all(importlib.util.find_spec(name) for name in ("torch", "transformers"))
WORDS = "[PAD] [UNK] [CLS] [SEP] good bad game fun broken the a is it very really".split()
OPTIONS = {"max_tokens": 16, "epochs": 6, "batch_size": 8, "learning_rate": 5e-3, "weight_decay": 0.01,
           "warmup_fraction": 0.1, "eval_batch_size": 16}


def tiny_model(folder):
    """DistilBERT acak yang sangat kecil dengan kosakata 15 kata, jadi tes tidak mengunduh apa pun."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
    from transformers import DistilBertConfig, DistilBertForSequenceClassification, PreTrainedTokenizerFast
    tokenizer = Tokenizer(models.WordLevel({word: i for i, word in enumerate(WORDS)}, unk_token="[UNK]"))
    tokenizer.normalizer, tokenizer.pre_tokenizer = normalizers.Lowercase(), pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="[PAD]", unk_token="[UNK]", cls_token="[CLS]",
                            sep_token="[SEP]").save_pretrained(folder)
    config = DistilBertConfig(vocab_size=len(WORDS), dim=32, hidden_dim=64, n_layers=1, n_heads=2, max_position_embeddings=32)
    DistilBertForSequenceClassification(config).save_pretrained(folder)


def reviews(count, first_id=0):
    """Ulasan positif selalu memuat good atau fun, ulasan negatif memuat bad atau broken."""
    rng, filler, rows = np.random.default_rng(first_id), WORDS[9:], []
    for number in range(count):
        label = number % 2
        words = [str(w) for w in rng.choice(filler, rng.integers(1, 12))]
        words.insert(int(rng.integers(0, len(words) + 1)), str(rng.choice(["good", "fun"] if label else ["bad", "broken"])))
        rows.append((first_id + number, label, " ".join(words)))
    return pd.DataFrame(rows, columns=["review_id", "label", "text"])


@unittest.skipUnless(READY, "PyTorch dan Transformers belum terpasang")
class DistilbertTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from temporal_sentiment import distilbert
        cls.module, cls.folder = distilbert, tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        tiny_model(cls.folder.name)
        cls.cfg = {"distilbert": OPTIONS | {"model": cls.folder.name, "revision": "main"}}
        samples = [reviews(160).assign(part="train"), reviews(40, 1000).assign(part="val")]
        cls.samples = pd.concat(samples).assign(period="p2013")
        cls.tests = reviews(50, 2000)
        cls.cells = pd.DataFrame({"review_id": cls.tests["review_id"][:30], "period": "p2013"})

    def run_once(self, name, seed=0):
        folder = Path(self.folder.name) / name
        path = self.module.train_run("p2013", seed, copy.deepcopy(self.cfg), self.samples, self.cells, self.tests, folder, "cpu")
        return path, pd.read_parquet(path)

    def test_batches_use_every_review_once(self):
        lengths = np.random.default_rng(0).integers(1, 99, 1003)
        for rng in (None, np.random.default_rng(1)):
            with self.subTest(training=rng is not None):
                chunks = self.module.batches(lengths, 8, rng)
                self.assertEqual(sorted(np.concatenate(chunks)), list(range(1003)))
                self.assertLessEqual(max(map(len, chunks)), 8)

    def test_model_is_downloaded_only_when_not_cached(self):
        for cached, wanted in ((True, ["cache"]), (False, ["cache", "internet"])):
            calls = []

            class Loader:
                @staticmethod
                def from_pretrained(name, revision, local_files_only=False):
                    calls.append("cache" if local_files_only else "internet")
                    if local_files_only and not cached:
                        raise OSError("belum ada di cache")
                    return f"{name}@{revision}"

            with self.subTest(cached=cached):
                self.assertEqual(self.module.load(Loader, {"model": "bert", "revision": "abc"}), "bert@abc")
                self.assertEqual(calls, wanted)

    def test_padding_does_not_change_the_score(self):
        classifier = self.module.Classifier(self.cfg["distilbert"], 0, "cpu")
        texts = ["good", "a very very really bad broken game is it"]
        together = classifier.predict(classifier.encode(texts))
        alone = [classifier.predict(classifier.encode([text]))[0] for text in texts]
        np.testing.assert_allclose(together, alone, atol=1e-5)

    def test_run_learns_saves_and_is_repeatable(self):
        path, first = self.run_once("a")
        self.assertEqual(first.columns.tolist(), ["review_id", "score", "model", "period", "seed"])
        self.assertEqual(set(first["review_id"]), set(self.cells["review_id"]))
        label = self.tests.set_index("review_id")["label"].loc[first["review_id"]].to_numpy()
        self.assertGreater(((first["score"] > 0.5) == (label == 1)).mean(), 0.9)
        self.assertTrue(path.with_suffix(".json").exists())
        np.testing.assert_allclose(self.run_once("b")[1]["score"], first["score"], atol=1e-6)
        self.assertGreater(np.abs(self.run_once("c", seed=1)[1]["score"] - first["score"]).max(), 1e-6)

    def test_saved_model_gives_the_same_scores(self):
        path, scores = self.run_once("f")
        saved = self.module.Classifier(self.cfg["distilbert"] | {"model": str(path.parents[1] / "models/distilbert-p2013")}, 0, "cpu")
        texts = self.tests.set_index("review_id")["text"].loc[scores["review_id"]]
        np.testing.assert_allclose(saved.predict(saved.encode(texts)), scores["score"], atol=1e-6)

    def test_finished_run_releases_its_model(self):
        import torch
        from transformers import PreTrainedModel
        gc.collect()
        gc.disable()
        self.addCleanup(gc.enable)
        self.run_once("e")
        left = [item for item in gc.get_objects() if isinstance(item, (PreTrainedModel, torch.optim.Optimizer))]
        self.assertEqual([type(item).__name__ for item in left], [])

    def test_finished_run_is_skipped(self):
        path, _ = self.run_once("d")
        saved = path.stat().st_mtime_ns
        self.assertEqual(self.run_once("d")[0].stat().st_mtime_ns, saved)


if __name__ == "__main__":
    unittest.main()
