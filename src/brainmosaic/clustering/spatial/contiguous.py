"""Deterministic contiguous baselines: spatial Ward and GMM + Potts-ICM refine.

These are frequentist cross-checks to the Bayesian ddCRP.
"""
from __future__ import annotations
import logging
from typing import Optional
import numpy as np

logger = logging.getLogger("brainmosaic.clustering.contiguous")


def cluster_ward_spatial(features: np.ndarray, connectivity, n_clusters: int) -> np.ndarray:
    """Ward agglomerative clustering constrained to mesh adjacency (contiguous).

    Parameters
    ----------
    features : np.ndarray, shape (V, d)
    connectivity : scipy.sparse matrix, shape (V, V)
        Mesh adjacency; enforces spatially-connected clusters.
    n_clusters : int

    Returns
    -------
    np.ndarray, shape (V,)
    """
    from sklearn.cluster import AgglomerativeClustering
    ac = AgglomerativeClustering(n_clusters=n_clusters, connectivity=connectivity,
                                 linkage="ward")
    return ac.fit_predict(np.asarray(features, float))


def cluster_gmm_mrf(features: np.ndarray, adjacency, n_clusters: int,
                    beta: float = 1.0, n_iter: int = 10,
                    random_state: int = 0) -> np.ndarray:
    """Gaussian mixture with a Potts (MRF) spatial smoothness prior via ICM.

    Fits a GMM, then refines labels with Iterated Conditional Modes using a
    Potts penalty ``beta`` on disagreeing neighbours.

    Parameters
    ----------
    features : np.ndarray, shape (V, d)
    adjacency : scipy.sparse matrix, shape (V, V)
    n_clusters : int
    beta : float
        Potts coupling strength (spatial smoothness).
    n_iter : int
        ICM sweeps.
    random_state : int

    Returns
    -------
    np.ndarray, shape (V,)
    """
    import scipy.sparse as sp
    from sklearn.mixture import GaussianMixture
    X = np.asarray(features, float)
    gmm = GaussianMixture(n_components=n_clusters, random_state=random_state)
    labels = gmm.fit_predict(X)
    log_lik = gmm._estimate_weighted_log_prob(X)        # (V, K) data term
    A = sp.csr_matrix(adjacency)
    for _ in range(n_iter):
        changed = 0
        for v in range(X.shape[0]):
            neigh = A.indices[A.indptr[v]:A.indptr[v + 1]]
            if neigh.size == 0:
                continue
            # Potts term: count neighbours in each label.
            counts = np.bincount(labels[neigh], minlength=n_clusters)
            energy = log_lik[v] + beta * counts          # maximise data + agreement
            new = int(np.argmax(energy))
            if new != labels[v]:
                labels[v] = new
                changed += 1
        if changed == 0:
            break
    _, inv = np.unique(labels, return_inverse=True)
    return inv
