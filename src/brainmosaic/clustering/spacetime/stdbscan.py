"""ST-DBSCAN-style density clustering over joint feature+space distance.

Combines a feature-space epsilon and a spatial (geodesic/graph) epsilon: two
vertices are neighbours only if close in BOTH. A lightweight, parameter-driven
comparator for compact, contiguous, density-defined parcels.

References
----------
Birant & Kut (2007), ST-DBSCAN, Data & Knowledge Engineering 60(1):208-221.
"""
from __future__ import annotations
import logging
from typing import Optional
import numpy as np

logger = logging.getLogger("brainmosaic.clustering.stdbscan")


def cluster_st_dbscan(features: np.ndarray, spatial_distance: np.ndarray,
                      eps_feature: float, eps_spatial: float,
                      min_samples: int = 10) -> np.ndarray:
    """ST-DBSCAN on a precomputed spatial distance and feature matrix.

    Parameters
    ----------
    features : np.ndarray, shape (V, d)
    spatial_distance : np.ndarray, shape (V, V)
        Geodesic or graph distance between vertices.
    eps_feature : float
        Feature-space neighbourhood radius.
    eps_spatial : float
        Spatial neighbourhood radius (same units as ``spatial_distance``).
    min_samples : int
        Core-point threshold.

    Returns
    -------
    np.ndarray, shape (V,)
        Labels; ``-1`` marks noise.
    """
    from sklearn.metrics import pairwise_distances
    from sklearn.cluster import DBSCAN
    features = np.asarray(features, float)
    Dfeat = pairwise_distances(features)
    spatial_distance = np.asarray(spatial_distance, float)
    # Combined distance: infinite if outside the spatial window, else feature dist.
    combined = np.where(spatial_distance <= eps_spatial, Dfeat, np.inf)
    finite_max = combined[np.isfinite(combined)].max() if np.any(np.isfinite(combined)) else 1.0
    combined = np.where(np.isfinite(combined), combined, finite_max * 10 + 1.0)
    db = DBSCAN(eps=eps_feature, min_samples=min_samples, metric="precomputed")
    return db.fit_predict(combined)
