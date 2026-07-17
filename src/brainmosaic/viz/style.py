"""Publication figure styling and palettes for brainmosaic.

Provides a context manager applying a clean, journal-ready matplotlib style and
a set of colourblind-safe categorical/diverging palettes. Seaborn is used when
available for nicer defaults but is not required.
"""

from __future__ import annotations

import contextlib
from typing import Dict, Iterator, List

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# Colourblind-safe categorical palette (Wong 2011, Nature Methods "Points of view").
WONG_PALETTE: List[str] = [
    "#000000", "#E69F00", "#56B4E9", "#009E73",
    "#F0E442", "#0072B2", "#D55E00", "#CC79A7",
]

# Perceptually-uniform sequential / diverging defaults.
SEQUENTIAL_CMAP = "viridis"
DIVERGING_CMAP = "RdBu_r"

_PUB_RCPARAMS: Dict[str, object] = {
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.frameon": False,
    "lines.linewidth": 1.5,
    "image.cmap": SEQUENTIAL_CMAP,
}


@contextlib.contextmanager
def publication_style(palette: str = "wong") -> Iterator[None]:
    """Context manager applying brainmosaic's publication matplotlib style.

    Parameters
    ----------
    palette : {"wong"}
        Categorical palette to set as the colour cycle.
    """
    cycle_colors = WONG_PALETTE if palette == "wong" else WONG_PALETTE
    rc = dict(_PUB_RCPARAMS)
    rc["axes.prop_cycle"] = mpl.cycler(color=cycle_colors)
    with mpl.rc_context(rc):
        try:
            import seaborn as sns
            sns.set_context("paper")
            sns.set_style("ticks")
        except Exception:
            pass
        yield


def categorical_colors(n: int) -> List[str]:
    """Return ``n`` distinct categorical colours (cycles Wong, then tab20)."""
    if n <= len(WONG_PALETTE):
        return WONG_PALETTE[:n]
    extra = plt.get_cmap("tab20")(np.linspace(0, 1, n - len(WONG_PALETTE)))
    extra_hex = [mpl.colors.to_hex(c) for c in extra]
    return WONG_PALETTE + extra_hex


def discrete_cmap(n: int):
    """A discrete ListedColormap with ``n`` colourblind-friendly entries."""
    return mpl.colors.ListedColormap(categorical_colors(n))
