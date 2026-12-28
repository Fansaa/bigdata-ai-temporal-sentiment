"""Gaya grafik yang sama untuk semua notebook, memakai warna bawaan matplotlib."""
import matplotlib.pyplot as plt

from .config import output_path

# Hijau (C2) dilewati karena hampir sama dengan oranye bagi pembaca buta warna merah-hijau.
COLORS = ("C0", "C1", "C4")
MARKERS = ("o", "s", "^")
MUTED = "0.45"


def use_style():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
        "axes.titlesize": 11, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "0.6", "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
        "grid.color": "0.9", "grid.linewidth": 0.8, "lines.linewidth": 2, "lines.markersize": 6,
        "legend.frameon": False, "figure.constrained_layout.use": True})


def period_style(cfg):
    """Warna, bentuk titik, dan nama tiap periode. Selalu sama di semua grafik."""
    return {name: {"color": color, "marker": marker, "label": f"Training {start} sampai {end}"}
            for (name, (start, end)), color, marker in zip(cfg["periods"].items(), COLORS, MARKERS)}


def plot_interval(axis, x, rows, value="macro_f1", **style):
    """Garis dengan rentang kepercayaan 95% sebagai bayangan tipis."""
    axis.fill_between(x, rows["ci_low"], rows["ci_high"], color=style["color"], alpha=0.12, linewidth=0)
    axis.plot(x, rows[value], markeredgecolor="white", markeredgewidth=1, **style)


def save(figure, cfg, name):
    figure.savefig(output_path(cfg, "figures", f"{name}.png"))
