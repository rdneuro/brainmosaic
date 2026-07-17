"""Data cleaning for vertex feature fields and meshes.

Handles NaN/Inf imputation, medial-wall / mask removal with index bookkeeping,
and detection of degenerate mesh elements.
"""
from __future__ import annotations
import logging
from typing import Optional, Tuple
import numpy as np

logger = logging.getLogger("brainmosaic.preprocessing.clean")


def impute_nonfinite(features: np.ndarray, strategy: str = "median") -> np.ndarray:
    """Replace NaN/Inf in a (V, d) feature matrix column-wise.

    Parameters
    ----------
    features : np.ndarray, shape (V, d)
    strategy : {"median", "mean", "zero"}

    Returns
    -------
    np.ndarray
        Copy with non-finite entries imputed.
    """
    X = np.array(features, dtype=float, copy=True)
    mask = ~np.isfinite(X)
    if not mask.any():
        return X
    for j in range(X.shape[1] if X.ndim == 2 else 1):
        col = X[:, j] if X.ndim == 2 else X
        good = col[np.isfinite(col)]
        fill = (np.median(good) if strategy == "median"
                else np.mean(good) if strategy == "mean" else 0.0) if good.size else 0.0
        col[~np.isfinite(col)] = fill
    return X


def apply_vertex_mask(features: np.ndarray, mask: np.ndarray,
                      ) -> Tuple[np.ndarray, np.ndarray]:
    """Drop masked-out vertices (e.g. medial wall), returning kept indices.

    Parameters
    ----------
    features : np.ndarray, shape (V, ...)
    mask : np.ndarray of bool, shape (V,)
        True = keep.

    Returns
    -------
    filtered : np.ndarray
    kept_indices : np.ndarray
    """
    mask = np.asarray(mask, bool)
    kept = np.where(mask)[0]
    return np.asarray(features)[kept], kept


def detect_degenerate_faces(vertices: np.ndarray, faces: np.ndarray,
                            area_eps: float = 1e-10) -> np.ndarray:
    """Return a boolean mask of near-zero-area (degenerate) triangles."""
    from ..core.geometry import triangle_areas
    areas = triangle_areas(vertices, faces)
    return areas < area_eps
