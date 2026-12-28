"""Jalankan notebook berurutan. Hasil tiap sel langsung disimpan di file notebook-nya.

python scripts/run_notebooks.py          semua notebook
python scripts/run_notebooks.py 02 03    notebook 02 dan 03 saja
"""
import sys
import time
import warnings
from pathlib import Path

import nbformat
from nbclient import NotebookClient

warnings.filterwarnings("ignore", message="Proactor event loop")
NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"


class LiveClient(NotebookClient):
    """Tampilkan tulisan dari print ketika selnya masih berjalan, tidak menunggu sampai selesai."""

    def process_message(self, msg, cell, cell_index):
        if msg["msg_type"] == "stream":
            print(msg["content"]["text"], end="", flush=True)
        return super().process_message(msg, cell, cell_index)


def choose(numbers, folder=NOTEBOOKS):
    """Notebook yang nomor depannya diminta, atau semuanya kalau tidak ada yang diminta."""
    found = {path.name[:2]: path for path in sorted(folder.glob("*.ipynb"))}
    unknown = set(numbers) - set(found)
    if unknown:
        raise SystemExit(f"Notebook {', '.join(sorted(unknown))} tidak ada. Pilihannya {', '.join(found)}.")
    return [path for number, path in found.items() if not numbers or number in numbers]


def run(path):
    notebook, started = nbformat.read(path, as_version=4), time.perf_counter()
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs, cell.execution_count = [], None

    def show_heading(cell, **_):
        if cell.cell_type == "markdown" and cell.source.startswith("#"):
            print(f"\n[{time.strftime('%H:%M')}] {cell.source.splitlines()[0].lstrip('# ')}", flush=True)

    def save(**_):
        nbformat.write(notebook, path)

    print(f"\n{path.name}")
    LiveClient(notebook, kernel_name="python3", extra_arguments=["--log-level=ERROR"], timeout=None, record_timing=False,
               resources={"metadata": {"path": path.parent}}, on_cell_start=show_heading, on_cell_executed=save).execute()
    print(f"\n{path.name} selesai dalam {(time.perf_counter() - started) / 60:.0f} menit")


def main():
    sys.stdout.reconfigure(errors="replace")   # emoji di ulasan tidak boleh menghentikan proses
    for path in choose(sys.argv[1:]):
        run(path)


if __name__ == "__main__":
    main()
