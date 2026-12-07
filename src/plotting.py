"""Shared plot style. Site and diagnosis colours are the same in every figure."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import FIGURES

INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE = "#257de0"
SITE_COLOR = {"Sweden": "#257de0", "Magdeburg": "#f47230", "Berlin": "#00b894"}
SITE_MARKER = {"Sweden": "o", "Magdeburg": "s", "Berlin": "^"}
DX_COLOR = {"Control": "#6a4ce2", "AD": "#ec4647"}
DX_MARKER = {"Control": "o", "AD": "D"}

plt.rcParams.update(
    {
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "font.size": 10,
        "figure.dpi": 150,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "legend.frameon": False,
        "legend.labelcolor": INK_2,
        "axes.unicode_minus": False,
    }
)

DOT = {"s": 42, "edgecolors": "white", "linewidths": 0.9}


def save(fig, name: str) -> None:
    fig.savefig(FIGURES / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
