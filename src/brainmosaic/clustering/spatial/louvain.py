"""Mesh-graph community detection (Louvain / Leiden) on a vertex affinity graph.

Contiguous, K-emergent, deterministic-ish and fast; used as a quick comparator
to the ddCRP in the unsupervised ensemble.
"""
from __future__ import annotations
import logging
from typing import Optional
import numpy as np

logger = logging.getLogger("brainmosaic.clustering.louvain")


def cluster_louvain(affinity, resolution: float = 1.0, random_state: int = 0,
                    method: str = "auto") -> np.ndarray:
    """Community detection on a sparse/dense vertex affinity matrix.

    Parameters
    ----------
    affinity : (V, V) array or scipy.sparse matrix
        Non-negative, symmetric vertex affinity (restrict to mesh edges for
        contiguity).
    resolution : float
        Louvain resolution; higher -> more, smaller communities.
    random_state : int
    method : {"auto", "leiden", "louvain"}
        ``"leiden"`` uses leidenalg if installed; otherwise networkx Louvain.

    Returns
    -------
    np.ndarray, shape (V,)
        Community labels (relabelled 0..K-1).
    """
    import networkx as nx
    import scipy.sparse as sp
    A = sp.csr_matrix(affinity)
    G = nx.from_scipy_sparse_array(A)

    if method in ("auto", "leiden"):
        try:
            import leidenalg, igraph as ig  # lazy
            src, dst = A.nonzero()
            mask = src < dst
            edges = list(zip(src[mask].tolist(), dst[mask].tolist()))
            weights = A[src[mask], dst[mask]].A1.tolist()
            g = ig.Graph(n=A.shape[0], edges=edges)
            g.es["weight"] = weights
            part = leidenalg.find_partition(
                g, leidenalg.RBConfigurationVertexPartition,
                weights="weight", resolution_parameter=resolution, seed=random_state)
            labels = np.asarray(part.membership)
            _, inv = np.unique(labels, return_inverse=True)
            return inv
        except Exception:
            if method == "leiden":
                raise
            logger.info("leidenalg unavailable; using networkx Louvain.")

    communities = nx.community.louvain_communities(
        G, weight="weight", resolution=resolution, seed=random_state)
    labels = np.empty(A.shape[0], dtype=np.int64)
    for c, nodes in enumerate(communities):
        for v in nodes:
            labels[v] = c
    return labels
