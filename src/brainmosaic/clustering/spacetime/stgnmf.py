"""Spatiotemporal graph-regularised NMF for time-vertex descriptor fields.

Factorises a non-negative vertex x time matrix ``X ~ W H`` with a spatial-graph
Laplacian regulariser on the vertex factors ``W`` (Cai et al. 2011, GNMF), so
that adjacent vertices receive similar embeddings. Clusters are read off ``W``.
A frequentist spatiotemporal comparator to the functional ddCRP.

References
----------
Cai, He, Han & Huang (2011), Graph regularized NMF for data representation,
IEEE TPAMI 33(8):1548-1560.
"""
from __future__ import annotations
import logging
from typing import Optional
import numpy as np

logger = logging.getLogger("brainmosaic.clustering.stgnmf")


def cluster_st_gnmf(X: np.ndarray, adjacency, n_components: int,
                    lam: float = 1.0, max_iter: int = 200, tol: float = 1e-5,
                    random_state: int = 0) -> np.ndarray:
    """Graph-regularised NMF clustering of a (V, T) non-negative field.

    Parameters
    ----------
    X : np.ndarray, shape (V, T)
        Non-negative descriptor field (HKS/WKS are non-negative by construction).
    adjacency : scipy.sparse matrix, shape (V, V)
        Vertex adjacency for the spatial graph regulariser.
    n_components : int
        Number of latent factors (clusters read by argmax over W rows).
    lam : float
        Spatial smoothness strength.
    max_iter, tol : int, float
        Multiplicative-update iteration controls.
    random_state : int

    Returns
    -------
    np.ndarray, shape (V,)
        Hard cluster labels from ``argmax_k W[v, k]``.
    """
    import scipy.sparse as sp
    X = np.asarray(X, float)
    if np.any(X < 0):
        X = X - X.min()                     # shift to non-negative
    V, T = X.shape
    A = sp.csr_matrix(adjacency)
    deg = np.asarray(A.sum(axis=1)).ravel()
    D = sp.diags(deg)
    L = (D - A).tocsr()                      # graph Laplacian

    rng = np.random.default_rng(random_state)
    W = np.abs(rng.standard_normal((V, n_components))) + 1e-3
    H = np.abs(rng.standard_normal((n_components, T))) + 1e-3

    prev = np.inf
    for it in range(max_iter):
        # H update (standard NMF multiplicative).
        WtX = W.T @ X
        WtWH = W.T @ W @ H + 1e-12
        H *= WtX / WtWH
        # W update with graph regulariser: split L = D - A.
        XHt = X @ H.T
        WHHt = W @ (H @ H.T)
        num = XHt + lam * (A @ W)
        den = WHHt + lam * (D @ W) + 1e-12
        W *= num / den
        if it % 10 == 0:
            recon = np.linalg.norm(X - W @ H) ** 2
            smooth = lam * np.trace(W.T @ (L @ W))
            obj = recon + smooth
            if abs(prev - obj) / (abs(prev) + 1e-12) < tol:
                logger.info("ST-GNMF converged at iter %d.", it)
                break
            prev = obj
    return np.asarray(W).argmax(axis=1)
