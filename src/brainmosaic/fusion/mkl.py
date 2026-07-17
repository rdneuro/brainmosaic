"""Multiple Kernel k-means (MKKM) with learned, regularised block weights.

Learns one weight per descriptor block/scale by alternating between (i) a
kernel-k-means assignment given the combined kernel and (ii) a weight update
that maximises within-cluster kernel alignment under an L2 simplex constraint.
The L2 regularisation prevents the degenerate collapse to a single active
kernel that afflicts naive convex MKKM.

References
----------
- Gonen & Alpaydin (2011), Multiple kernel learning algorithms, JMLR 12.
- Gonen & Margolin (2014), Localized data fusion for kernel k-means, NeurIPS.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger("brainmosaic.fusion.mkl")


@dataclass
class MKKMResult:
    """Result of multiple-kernel k-means.

    Attributes
    ----------
    labels : np.ndarray, shape (V,)
        Cluster assignment.
    kernel_weights : np.ndarray, shape (n_kernels,)
        Learned per-kernel weights (sum to 1), interpretable as per-scale/band
        importance.
    kernel_names : list of str
    combined_kernel : np.ndarray, shape (V, V)
        Final weighted kernel.
    inertia : float
    """

    labels: np.ndarray
    kernel_weights: np.ndarray
    kernel_names: List[str]
    combined_kernel: np.ndarray
    inertia: float


def _rbf_kernel(X: np.ndarray, gamma: Optional[float] = None) -> np.ndarray:
    from sklearn.metrics.pairwise import rbf_kernel
    if gamma is None:
        # median-heuristic bandwidth
        from sklearn.metrics import pairwise_distances
        d = pairwise_distances(X)
        med = np.median(d[d > 0]) if np.any(d > 0) else 1.0
        gamma = 1.0 / (2.0 * med ** 2 + 1e-12)
    return rbf_kernel(X, gamma=gamma)


def build_block_kernels(blocks: Dict[str, np.ndarray],
                        gamma: Optional[float] = None) -> Dict[str, np.ndarray]:
    """Build one RBF kernel per descriptor block.

    Parameters
    ----------
    blocks : dict of str -> (V, d) arrays
    gamma : float, optional
        Shared RBF bandwidth; None uses the median heuristic per block.

    Returns
    -------
    dict of str -> (V, V) kernels
    """
    return {name: _rbf_kernel(np.asarray(b, float), gamma) for name, b in blocks.items()}


def _kernel_kmeans(K: np.ndarray, n_clusters: int, n_init: int = 10,
                   random_state: int = 0) -> np.ndarray:
    """Kernel k-means via spectral embedding + k-means (robust, simple)."""
    from sklearn.cluster import KMeans
    # Embed with the top eigenvectors of the (centred) kernel.
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    Kc = H @ K @ H
    Kc = 0.5 * (Kc + Kc.T)
    vals, vecs = np.linalg.eigh(Kc)
    dim = min(max(n_clusters, 2), n - 1)
    emb = vecs[:, -dim:] * np.sqrt(np.clip(vals[-dim:], 0, None))
    km = KMeans(n_clusters=n_clusters, n_init=n_init, random_state=random_state)
    return km.fit_predict(emb)


def fuse_mkkm(blocks: Dict[str, np.ndarray], n_clusters: int,
              max_iter: int = 30, l2_reg: float = 1.0,
              gamma: Optional[float] = None, random_state: int = 0,
              ) -> MKKMResult:
    """Cluster with multiple-kernel k-means learning interpretable block weights.

    Parameters
    ----------
    blocks : dict of str -> (V, d) arrays
        Descriptor blocks (e.g. ``{"hks": ..., "wks": ...}``) or finer per-scale
        blocks for per-scale importance.
    n_clusters : int
    max_iter : int
        Outer alternations between assignment and weight update.
    l2_reg : float
        Strength of the L2 (Tikhonov) regulariser on the weight simplex; larger
        keeps weights more uniform and avoids single-kernel collapse.
    gamma : float, optional
        RBF bandwidth (median heuristic if None).
    random_state : int

    Returns
    -------
    MKKMResult
    """
    if n_clusters < 2:
        raise ValueError("n_clusters must be >= 2.")
    kernels = build_block_kernels(blocks, gamma=gamma)
    names = list(kernels.keys())
    K_list = [kernels[n] for n in names]
    p = len(K_list)
    weights = np.full(p, 1.0 / p)

    labels = None
    for it in range(max_iter):
        K_comb = sum(w * K for w, K in zip(weights, K_list))
        labels = _kernel_kmeans(K_comb, n_clusters, random_state=random_state)

        # Per-kernel within-cluster alignment (higher = better explained by kernel m).
        align = np.zeros(p)
        for m, K in enumerate(K_list):
            score = 0.0
            for c in np.unique(labels):
                idx = np.where(labels == c)[0]
                if idx.size:
                    sub = K[np.ix_(idx, idx)]
                    score += sub.sum() / idx.size
            align[m] = score
        # Weight update: softmax of alignment tempered by L2 regularisation,
        # which pulls weights toward uniform as l2_reg grows.
        a = align / (np.abs(align).max() + 1e-12)
        new_weights = np.exp(a / max(l2_reg, 1e-6))
        new_weights /= new_weights.sum()
        shift = np.linalg.norm(new_weights - weights)
        weights = new_weights
        if shift < 1e-6:
            logger.info("MKKM converged at iter %d (weight shift %.2e).", it, shift)
            break

    K_comb = sum(w * K for w, K in zip(weights, K_list))
    # Final inertia proxy: negative mean within-cluster kernel similarity.
    inertia = 0.0
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        if idx.size:
            inertia -= K_comb[np.ix_(idx, idx)].mean()
    return MKKMResult(labels=np.asarray(labels), kernel_weights=weights,
                      kernel_names=names, combined_kernel=K_comb,
                      inertia=float(inertia))
