import tempfile
import tomllib
import unittest
from pathlib import Path
from unittest import mock

from temporal_sentiment import config
from temporal_sentiment.config import load_config
from temporal_sentiment.session import find_java

BASE = '[paths]\ndata_root = "data"\noutput_root = "outputs"\n[spark]\ncores = "*"\ndriver_memory = "6g"\nshuffle_partitions = 32\n'


class ConfigTest(unittest.TestCase):
    def load(self, local, changes=None):
        """Baca pengaturan dari folder sementara, supaya tes tidak tergantung isi local.toml di komputer ini."""
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "configs").mkdir()
        (self.root / "configs/base.toml").write_text(BASE, encoding="utf-8")
        if local is not None:
            (self.root / "configs/local.toml").write_text(local, encoding="utf-8")
        with mock.patch.object(config, "ROOT", self.root):
            return load_config(changes)

    def test_later_settings_win_and_the_rest_stays(self):
        cfg = self.load('[spark]\ncores = "4"\ndriver_memory = "4g"', {"spark": {"cores": "2"}})
        self.assertEqual(cfg["spark"], {"cores": "2", "driver_memory": "4g", "shuffle_partitions": 32})

    def test_local_file_is_optional(self):
        self.assertEqual(self.load(None)["spark"]["driver_memory"], "6g")

    def test_only_relative_folders_follow_the_repo(self):
        elsewhere = Path(tempfile.gettempdir()).resolve().as_posix()
        cfg = self.load(f'[paths]\ndata_root = "{elsewhere}"')
        self.assertEqual(Path(cfg["paths"]["data_root"]), Path(elsewhere))
        self.assertEqual(Path(cfg["paths"]["output_root"]), self.root / "outputs")

    def test_misspelled_names_are_refused(self):
        for local in ('[sprak]\ncores = "4"', '[spark]\ncore = "4"'):
            with self.assertRaisesRegex(ValueError, "base.toml"):
                self.load(local)

    def test_example_file_only_uses_known_names(self):
        example = (config.ROOT / "configs/local.example.toml").read_text(encoding="utf-8")
        self.assertEqual(load_config(tomllib.loads(example))["spark"]["java_home"], "C:/Program Files/Java/jdk-21")

    def test_training_periods_do_not_overlap(self):
        years = [year for start, end in load_config()["periods"].values() for year in range(start, end + 1)]
        self.assertEqual(len(years), len(set(years)))


class JavaTest(unittest.TestCase):
    def test_folder_without_java_is_skipped(self):
        with tempfile.TemporaryDirectory() as folder:
            broken, valid = Path(folder, "broken"), Path(folder, "valid")
            (valid / "bin").mkdir(parents=True)
            (valid / "bin" / "java.exe").touch()
            (valid / "bin" / "java").touch()
            self.assertEqual(find_java([None, "", str(broken), str(valid)]), valid)

    def test_nothing_found(self):
        self.assertIsNone(find_java([None, "Z:/tidak/ada"]))


if __name__ == "__main__":
    unittest.main()
