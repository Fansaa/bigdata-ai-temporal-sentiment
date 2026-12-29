"""Gaya grafik yang sama untuk semua notebook, memakai warna bawaan matplotlib."""
import matplotlib.pyplot as plt
import numpy as np

from .config import output_path

COLORS = ("C0", "C1", "C2")
MARKERS = ("o", "s", "^")   # bentuknya berbeda supaya garis tidak hanya dibedakan dari warna


def use_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
        "figure.constrained_layout.use": True, "figure.titlesize": 13, "axes.titlesize": 11,
        "legend.fontsize": 9, "axes.grid": True, "axes.axisbelow": True, "grid.linewidth": 0.5, "grid.alpha": 0.6})


def period_style(cfg):
    """Warna, bentuk titik, dan nama tiap periode. Selalu sama di semua grafik."""
    return {name: {"color": color, "marker": marker, "label": f"Training {start} sampai {end}"}
            for (name, (start, end)), color, marker in zip(cfg["periods"].items(), COLORS, MARKERS)}


def plot_interval(axis, x, rows, value="macro_f1", **style):
    """Garis dengan rentang kepercayaan 95% sebagai bayangan tipis."""
    axis.fill_between(x, rows["ci_low"], rows["ci_high"], color=style["color"], alpha=0.15, linewidth=0)
    axis.plot(x, rows[value], **style)


def main_title(figure, axes, text):
    """Judul utama di tengah area panel. Bawaan matplotlib memakai tengah gambar, jadi bergeser oleh nama sumbu dan colorbar."""
    title = figure.suptitle(text)
    figure.draw_without_rendering()   # letak panel baru pasti setelah digambar
    boxes = [axis.get_position() for axis in np.ravel(axes)]
    title.set_x((min(box.x0 for box in boxes) + max(box.x1 for box in boxes)) / 2)


def save(figure, cfg, name):
    figure.savefig(output_path(cfg, "figures", f"{name}.png"))
