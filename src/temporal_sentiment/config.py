"""Membaca pengaturan di folder configs dan menentukan letak data serta hasil."""
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def load_config(changes=None):
    """Isi base.toml, ditimpa local.toml kalau file itu ada, lalu ditimpa changes."""
    files = [ROOT / "configs" / name for name in ("base.toml", "local.toml")]
    cfg, *layers = [tomllib.loads(file.read_text(encoding="utf-8")) for file in files if file.exists()]
    for layer in (*layers, changes or {}):
        for section, values in layer.items():
            if unknown := values.keys() - cfg.get(section, {}).keys():
                raise ValueError(f"Pengaturan {', '.join(sorted(unknown))} di [{section}] tidak dikenal. "
                                 "Nama yang benar ada di configs/base.toml.")
            cfg[section].update(values)
    # Folder relatif dihitung dari folder utama repo. Alamat lengkap seperti D:/datasets tidak berubah.
    cfg["paths"] = {name: str(ROOT / folder) for name, folder in cfg["paths"].items()}
    return cfg


def raw_path(cfg, name):
    return Path(cfg["paths"]["data_root"], "raw", name)


def processed_path(cfg, name):
    return Path(cfg["paths"]["data_root"], "processed", name)


def output_path(cfg, *parts):
    """Letak file di folder outputs. Foldernya dibuat kalau belum ada."""
    target = Path(cfg["paths"]["output_root"], *parts)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target
