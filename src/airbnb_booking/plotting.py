"""Shared matplotlib style so every figure in the repo looks the same."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"
ACCENT = "#257de0"  # blue: the series being discussed
NEUTRAL = "#b3b3b3"  # gray: context

FIG_DIR = Path(__file__).resolve().parents[2] / "reports" / "figures"


def apply_style() -> None:
    """Set repo-wide rcParams: white background, recessive grid, readable type."""
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": GRID,
            "axes.labelcolor": TEXT_MUTED,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 12,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_MUTED,
            "ytick.color": TEXT_MUTED,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "font.size": 11,
            "legend.frameon": False,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def save(fig: plt.Figure, name: str, fig_dir: Path = FIG_DIR) -> Path:
    """Save ``fig`` as ``<fig_dir>/<name>.png`` and close it."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path
