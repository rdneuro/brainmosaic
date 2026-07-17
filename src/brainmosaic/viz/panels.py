"""Composite multi-panel figures stitching brainmosaic's individual plots together."""
from __future__ import annotations
import logging
from typing import Optional
import numpy as np
import matplotlib.pyplot as plt

from .style import publication_style
from .surfaces import plot_surface_matplotlib
from .partition import (
    plot_co_association, plot_cluster_sizes, plot_null_distribution,
)

logger = logging.getLogger("brainmosaic.viz.panels")


def partition_overview(vertices, faces, labels, co_association=None,
                       null=None, observed=None, savepath: Optional[str] = None):
    """A 2x2 overview: surface partition, sizes, co-association, null.

    Parameters
    ----------
    vertices, faces : mesh
    labels : (V,) partition
    co_association : (V, V), optional
    null, observed : optional null distribution + observed statistic
    savepath : str, optional
        If given, save the figure (300 dpi).

    Returns
    -------
    matplotlib Figure
    """
    with publication_style():
        fig = plt.figure(figsize=(10, 8))
        ax1 = fig.add_subplot(2, 2, 1, projection="3d")
        plot_surface_matplotlib(vertices, faces, scalars=labels, discrete=True,
                                ax=ax1, title="Partition")
        ax2 = fig.add_subplot(2, 2, 2)
        plot_cluster_sizes(labels, ax=ax2)
        ax3 = fig.add_subplot(2, 2, 3)
        if co_association is not None:
            plot_co_association(co_association, labels=labels, ax=ax3)
        else:
            ax3.set_axis_off()
        ax4 = fig.add_subplot(2, 2, 4)
        if null is not None and observed is not None:
            plot_null_distribution(observed, null, ax=ax4)
        else:
            ax4.set_axis_off()
        fig.tight_layout()
        if savepath:
            fig.savefig(savepath, dpi=300, bbox_inches="tight")
    return fig
