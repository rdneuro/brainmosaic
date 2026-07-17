"""Hybrid distance construction combining descriptor and mesh geometry.

Provides descriptor distances, a convex blend of descriptor distance with mesh
geodesic distance (so clusters respect both feature similarity and spatial
proximity), and an affinity-graph builder for graph-based clustering.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np

logger = logging.getLogger("brainmosaic.fusion.distance")


def descriptor_distance(features: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    """Pairwise distance matrix between vertex feature vectors.

    Parameters
    ----------
    features : np.ndarray, shape (V, d)
    metric : str
        Any metric accepted by ``scipy.spatial.distance.pdist``
        (e.g. ``"euclidean"``, ``"cosine"``, ``"correlation"``).

    Returns
    -------
    np.ndarray, shape (V, V)
    """
    from scipy.spatial.distance import pdist, squareform
    features = np.asarray(features, float)
    if features.ndim != 2:
        raise ValueError(f"features must be (V, d); got {features.shape}.")
    return squareform(pdist(features, metric=metric))


def build_hybrid_distance(features: np.ndarray, geodesic: np.ndarray,
                          alpha: float = 0.5, metric: str = "euclidean",
                          ) -> np.ndarray:
    """Convex blend of (normalised) descriptor and geodesic distances.

    ``D = alpha * D_desc_norm + (1 - alpha) * D_geo_norm``

    Parameters
    ----------
    features : np.ndarray, shape (V, d)
    geodesic : np.ndarray, shape (V, V)
        Precomputed geodesic distance matrix.
    alpha : float in [0, 1]
        Weight on the descriptor distance; ``alpha=1`` ignores geometry,
        ``alpha=0`` is pure geodesic.
    metric : str
        Descriptor distance metric.

    Returns
    -------
    np.ndarray, shape (V, V)
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1].")
    geodesic = np.asarray(geodesic, float)
    d_desc = descriptor_distance(features, metric=metric)
    if d_desc.shape != geodesic.shape:
        raise ValueError(
            f"descriptor distance {d_desc.shape} and geodesic {geodesic.shape} mismatch."
        )

    def _norm(D):
        m = D[np.isfinite(D)].max()
        return D / m if m > 0 else D

    return alpha * _norm(d_desc) + (1.0 - alpha) * _norm(geodesic)


def affinity_from_distance(distance: np.ndarray, sigma: Optional[float] = None,
                           ) -> np.ndarray:
    """Gaussian affinity ``exp(-D^2 / (2 sigma^2))`` from a distance matrix.

    Parameters
    ----------
    distance : np.ndarray, shape (V, V)
    sigma : float, optional
        Kernel bandwidth; median of off-diagonal distances if None.

    Returns
    -------
    np.ndarray, shape (V, V)
        Symmetric affinity in [0, 1] with zero self-affinity removed.
    """
    distance = np.asarray(distance, float)
    off = distance[~np.eye(distance.shape[0], dtype=bool)]
    if sigma is None:
        sigma = np.median(off[np.isfinite(off)]) if off.size else 1.0
    sigma = max(float(sigma), 1e-12)
    A = np.exp(-(distance ** 2) / (2.0 * sigma ** 2))
    np.fill_diagonal(A, 0.0)
    return A
