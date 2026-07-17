"""Exploratory data analysis and quality control, pre- and post-processing.

Mesh QC (degenerate faces, area distribution, connectivity), descriptor QC
(non-negativity, finiteness, dynamic range), and partition QC (size balance,
singletons). Returns plain dicts so results are easy to log or tabulate.
"""
from __future__ import annotations
import logging
from typing import Dict, Optional
import numpy as np

logger = logging.getLogger("brainmosaic.eda.qc")


def mesh_quality(vertices: np.ndarray, faces: np.ndarray) -> Dict[str, float]:
    """Summarise triangle-mesh quality.

    Returns
    -------
    dict
        n_vertices, n_faces, n_degenerate, min/median/max triangle area,
        n_connected_components, euler_characteristic.
    """
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from ..core.geometry import triangle_areas, adjacency_matrix
    areas = triangle_areas(vertices, faces)
    adj = adjacency_matrix(faces, vertices.shape[0])
    n_cc, _ = connected_components(adj, directed=False)
    V, F = vertices.shape[0], faces.shape[0]
    n_edges = int(adj.nnz / 2)
    euler = V - n_edges + F
    return {
        "n_vertices": int(V), "n_faces": int(F),
        "n_degenerate": int(np.sum(areas < 1e-10)),
        "area_min": float(areas.min()), "area_median": float(np.median(areas)),
        "area_max": float(areas.max()),
        "n_connected_components": int(n_cc),
        "euler_characteristic": int(euler),
    }


def descriptor_quality(features: np.ndarray, name: str = "descriptor",
                       expect_nonnegative: bool = True) -> Dict[str, float]:
    """Sanity-check a (V, d) descriptor field.

    Returns
    -------
    dict
        fraction_nonfinite, fraction_negative, dynamic_range, condition_number,
        n_constant_columns.
    """
    X = np.asarray(features, float)
    nonfinite = float(np.mean(~np.isfinite(X)))
    neg = float(np.mean(X < 0)) if expect_nonnegative else 0.0
    finite = X[np.isfinite(X)]
    dyn = float(finite.max() - finite.min()) if finite.size else float("nan")
    col_std = X.std(axis=0) if X.ndim == 2 else np.array([X.std()])
    n_const = int(np.sum(col_std < 1e-12))
    try:
        cond = float(np.linalg.cond(X)) if X.ndim == 2 else float("nan")
    except Exception:
        cond = float("nan")
    return {"name": name, "fraction_nonfinite": nonfinite,
            "fraction_negative": neg, "dynamic_range": dyn,
            "condition_number": cond, "n_constant_columns": n_const}


def partition_quality(labels: np.ndarray) -> Dict[str, float]:
    """Summarise a partition: K, size balance, singletons."""
    labels = np.asarray(labels)
    valid = labels[labels >= 0]
    _, counts = np.unique(valid, return_counts=True)
    return {
        "n_clusters": int(counts.size),
        "n_noise": int(np.sum(labels < 0)),
        "size_min": int(counts.min()) if counts.size else 0,
        "size_median": float(np.median(counts)) if counts.size else 0.0,
        "size_max": int(counts.max()) if counts.size else 0,
        "n_singletons": int(np.sum(counts == 1)),
        "balance": float(counts.min() / counts.max()) if counts.size else float("nan"),
    }
