"""Partition-specific figures: cluster maps, co-association, nulls, forest plots."""
from __future__ import annotations
import logging
from typing import Optional, Sequence
import numpy as np
import matplotlib.pyplot as plt

from .style import publication_style, discrete_cmap

logger = logging.getLogger("brainmosaic.viz.partition")


def plot_co_association(co_association: np.ndarray, labels: Optional[np.ndarray] = None,
                        ax=None, title: str = "Co-association"):
    """Heatmap of the co-association matrix, optionally ordered by labels."""
    co = np.asarray(co_association, float)
    if labels is not None:
        order = np.argsort(labels)
        co = co[np.ix_(order, order)]
    if ax is None:
        _, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(co, cmap="magma", vmin=0, vmax=1, aspect="auto")
    ax.set_title(title); ax.set_xlabel("vertex"); ax.set_ylabel("vertex")
    plt.colorbar(im, ax=ax, fraction=0.046, label="P(same cluster)")
    return ax


def plot_null_distribution(observed: float, null: np.ndarray, ax=None,
                           title: str = "Spatial null", stat_name: str = "statistic"):
    """Histogram of a null distribution with the observed value and p-value."""
    null = np.asarray(null, float)
    if ax is None:
        _, ax = plt.subplots(figsize=(4.5, 3))
    ax.hist(null, bins=40, color="#56B4E9", alpha=0.8, edgecolor="white")
    ax.axvline(observed, color="#D55E00", lw=2, label=f"observed = {observed:.3g}")
    p = float((np.abs(null) >= abs(observed)).mean())
    ax.set_title(f"{title}  (p = {p:.4f})")
    ax.set_xlabel(stat_name); ax.set_ylabel("count"); ax.legend()
    return ax


def plot_cluster_sizes(labels: np.ndarray, ax=None, title: str = "Cluster sizes"):
    """Bar plot of cluster sizes (descending)."""
    labels = np.asarray(labels)
    valid = labels[labels >= 0]
    uniq, counts = np.unique(valid, return_counts=True)
    order = np.argsort(counts)[::-1]
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 3))
    cm = discrete_cmap(max(uniq.size, 1))
    ax.bar(range(uniq.size), counts[order], color=[cm(i % cm.N) for i in range(uniq.size)])
    ax.set_title(title); ax.set_xlabel("cluster (sorted)"); ax.set_ylabel("n vertices")
    return ax


def plot_forest(estimates: Sequence[float], lower: Sequence[float],
                upper: Sequence[float], names: Sequence[str], ax=None,
                title: str = "Effect sizes", xlabel: str = "estimate"):
    """Forest plot of point estimates with confidence/credible intervals."""
    estimates = np.asarray(estimates, float)
    lower = np.asarray(lower, float); upper = np.asarray(upper, float)
    y = np.arange(len(estimates))[::-1]
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 0.5 * len(estimates) + 1))
    ax.errorbar(estimates, y, xerr=[estimates - lower, upper - estimates],
                fmt="o", color="#0072B2", capsize=3)
    ax.axvline(0.0, color="0.5", ls="--", lw=1)
    ax.set_yticks(y); ax.set_yticklabels(names)
    ax.set_xlabel(xlabel); ax.set_title(title)
    return ax
