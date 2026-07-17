"""Stage-3 cross-check: Wasserstein / D2 clustering of joint (t,e) distributions.

Treats each vertex (or structure) as an empirical distribution over the joint
(HKS-time, WKS-energy) plane and clusters them in Wasserstein space. Per Zhuang
et al. (2022), the distance-based formulation is preferred over the centroid
(barycenter) formulation, which can be non-robust due to the non-negative
Alexandrov curvature of Wasserstein space.

Requires the optional ``POT`` (Python Optimal Transport) package.
"""
from __future__ import annotations
import importlib
import importlib.util
import logging
from typing import Optional
import numpy as np

logger = logging.getLogger("brainmosaic.fusion.optimal_transport")


def pot_available() -> bool:
    """Return True if the optional ``ot`` (POT) backend is importable."""
    try:
        return importlib.util.find_spec("ot") is not None
    except (ImportError, ValueError):
        return False


def wasserstein_distance_matrix(distributions, supports, reg: float = 0.0):
    """Pairwise 2-Wasserstein distances between discrete distributions.

    Parameters
    ----------
    distributions : list of np.ndarray
        Each entry is a weight vector (sums to 1) of length ``m_i``.
    supports : list of np.ndarray
        Each entry is an ``(m_i, k)`` array of support points in the (t,e) space.
    reg : float
        Entropic regularisation; 0 uses exact EMD, >0 uses Sinkhorn (GPU-friendly).

    Returns
    -------
    np.ndarray, shape (N, N)
        Symmetric Wasserstein distance matrix.

    Raises
    ------
    ImportError
        If POT is not installed.
    """
    if not pot_available():
        raise ImportError(
            "fusion.optimal_transport requires the optional 'POT' package "
            "(pip install POT). Stage-3 cross-check only."
        )
    import ot  # lazy
    n = len(distributions)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            M = ot.dist(supports[i], supports[j], metric="sqeuclidean")
            if reg > 0:
                w2 = ot.sinkhorn2(distributions[i], distributions[j], M, reg)
            else:
                w2 = ot.emd2(distributions[i], distributions[j], M)
            D[i, j] = D[j, i] = np.sqrt(max(w2, 0.0))
    return D


def d2_clustering(distributions, supports, n_clusters: int, reg: float = 0.0,
                  random_state: int = 0):
    """Distance-based Wasserstein k-medoids (D2-style) of distributions.

    Uses the pairwise Wasserstein distance matrix with k-medoids (PAM-like),
    the distance-based formulation recommended by Zhuang et al. (2022) over the
    less-robust centroid/barycenter formulation.

    Returns
    -------
    np.ndarray, shape (N,)
        Cluster labels.
    """
    D = wasserstein_distance_matrix(distributions, supports, reg=reg)
    try:
        from sklearn_extra.cluster import KMedoids
        km = KMedoids(n_clusters=n_clusters, metric="precomputed",
                      random_state=random_state)
        return km.fit_predict(D)
    except Exception:
        # Fallback: agglomerative clustering on the precomputed distance.
        from sklearn.cluster import AgglomerativeClustering
        ac = AgglomerativeClustering(n_clusters=n_clusters, metric="precomputed",
                                     linkage="average")
        return ac.fit_predict(D)
