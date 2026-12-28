import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import nbformat
from nbclient.exceptions import CellExecutionError

import run_notebooks


class RunNotebooksTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def notebook(self, name, *sources):
        cells = [nbformat.v4.new_markdown_cell("## 1. Setup"), *map(nbformat.v4.new_code_cell, sources)]
        nbformat.write(nbformat.v4.new_notebook(cells=cells), self.folder / name)
        return self.folder / name

    def run_quietly(self, path):
        with contextlib.redirect_stdout(io.StringIO()) as shown:
            run_notebooks.run(path)
        return shown.getvalue()

    def test_output_is_shown_and_saved(self):
        path = self.notebook("01_a.ipynb", "print('halo')", "1 + 1")
        shown = self.run_quietly(path)
        self.assertIn("1. Setup", shown)
        self.assertIn("halo", shown)
        first, second = nbformat.read(path, 4).cells[1:]
        self.assertEqual(first.outputs[0]["text"], "halo\n")
        self.assertEqual(second.outputs[0]["data"]["text/plain"], "2")

    def test_error_stops_and_finished_cells_stay_saved(self):
        path = self.notebook("01_a.ipynb", "print('halo')", "1 / 0", "print('tidak sampai sini')")
        old = nbformat.read(path, 4)
        old.cells[3].outputs = [nbformat.v4.new_output("stream", text="hasil lama")]
        nbformat.write(old, path)
        with self.assertRaises(CellExecutionError):
            self.run_quietly(path)
        first, second, third = nbformat.read(path, 4).cells[1:]
        self.assertEqual(first.outputs[0]["text"], "halo\n")
        self.assertEqual(second.outputs[0]["ename"], "ZeroDivisionError")
        self.assertEqual(third.outputs, [])

    def test_notebooks_are_chosen_by_number(self):
        for name in ("03_c.ipynb", "01_a.ipynb", "02_b.ipynb"):
            self.notebook(name)
        names = lambda *numbers: [path.name for path in run_notebooks.choose(numbers, self.folder)]
        self.assertEqual(names(), ["01_a.ipynb", "02_b.ipynb", "03_c.ipynb"])
        self.assertEqual(names("03", "02"), ["02_b.ipynb", "03_c.ipynb"])
        with self.assertRaises(SystemExit):
            names("02", "09")


if __name__ == "__main__":
    unittest.main()
