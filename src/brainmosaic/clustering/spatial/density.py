"""Density-based clustering (HDBSCAN) on descriptor / fPCA scores.

Identifies cores and labels noise/boundary vertices (-1); a sanity check in the
unsupervised ensemble. Falls back to spatially-constrained agglomeration if
hdbscan is not installed.
"""
from __future__ import annotations
import logging
from typing import Optional
import numpy as np

logger = logging.getLogger("brainmosaic.clustering.density")


def cluster_hdbscan(features: np.ndarray, min_cluster_size: int = 30,
                    min_samples: Optional[int] = None,
                    connectivity=None, n_clusters_fallback: int = 8) -> np.ndarray:
    """HDBSCAN on feature vectors with a connectivity-constrained fallback.

    Parameters
    ----------
    features : np.ndarray, shape (V, d)
    min_cluster_size, min_samples : int
        HDBSCAN parameters.
    connectivity : scipy.sparse matrix, optional
        Mesh adjacency for the fallback agglomerative clusterer (keeps it
        contiguous if hdbscan is missing).
    n_clusters_fallback : int
        Number of clusters used only in the fallback path.

    Returns
    -------
    np.ndarray, shape (V,)
        Labels; ``-1`` marks noise (HDBSCAN path only).
    """
    features = np.asarray(features, float)
    try:
        import hdbscan  # lazy
        clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size,
                                    min_samples=min_samples)
        return clusterer.fit_predict(features)
    except Exception:
        try:
            from sklearn.cluster import HDBSCAN as SkHDBSCAN  # sklearn>=1.3
            return SkHDBSCAN(min_cluster_size=min_cluster_size,
                             min_samples=min_samples).fit_predict(features)
        except Exception:
            logger.info("HDBSCAN unavailable; using connectivity Ward fallback.")
            from sklearn.cluster import AgglomerativeClustering
            ac = AgglomerativeClustering(n_clusters=n_clusters_fallback,
                                         connectivity=connectivity, linkage="ward")
            return ac.fit_predict(features)
