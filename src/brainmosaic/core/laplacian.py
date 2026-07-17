"""Cotangent Laplace-Beltrami operator on triangle meshes.

Builds the standard cotangent **stiffness** matrix ``C`` and lumped (diagonal)
**mass** matrix ``M`` such that the Laplace-Beltrami eigenproblem is the
generalised problem ``C phi = lambda M phi`` with ``lambda >= 0``.

References
----------
Reuter, Wolter & Peinecke (2006), Laplace-Beltrami spectra as 'Shape-DNA',
Computer-Aided Design 38(4):342-366.
"""

from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
import scipy.sparse as sp

from .geometry import _validate_mesh, vertex_areas

logger = logging.getLogger("brainmosaic.core.laplacian")


def cotangent_laplacian(vertices: np.ndarray, faces: np.ndarray,
                        ) -> Tuple[sp.csr_matrix, sp.dia_matrix]:
    """Build the cotangent stiffness and lumped mass matrices.

    Parameters
    ----------
    vertices : np.ndarray, shape (V, 3)
    faces : np.ndarray, shape (F, 3)

    Returns
    -------
    C : scipy.sparse.csr_matrix, shape (V, V)
        Symmetric positive semi-definite stiffness matrix with off-diagonal
        entries ``-(cot a + cot b) / 2`` and row-sum-zero diagonal.
    M : scipy.sparse.dia_matrix, shape (V, V)
        Diagonal lumped mass matrix (barycentric vertex areas).

    Notes
    -----
    Degenerate triangles are guarded with a small epsilon on the cotangents to
    avoid NaNs; the resulting operator remains symmetric.
    """
    vertices, faces = _validate_mesh(vertices, faces)
    n = vertices.shape[0]

    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    # Edge vectors opposite each vertex of the triangle.
    e0 = vertices[i2] - vertices[i1]   # opposite i0
    e1 = vertices[i0] - vertices[i2]   # opposite i1
    e2 = vertices[i1] - vertices[i0]   # opposite i2

    def _cot(a, b):
        # cot(angle between a, b) = (a.b) / |a x b|
        cross = np.linalg.norm(np.cross(a, b), axis=1)
        cross = np.clip(cross, 1e-12, None)
        dot = np.sum(a * b, axis=1)
        return dot / cross

    # Angle at i0 is between edges (i1-i0) and (i2-i0) = (-e2) and (e1)
    cot0 = _cot(-e2, e1)
    cot1 = _cot(-e0, e2)
    cot2 = _cot(-e1, e0)

    # Off-diagonal cotangent weights: edge (i1,i2) gets cot0, etc.
    I = np.concatenate([i1, i2, i0])
    J = np.concatenate([i2, i1, i0 * 0])  # placeholder, rebuilt below
    # Build symmetric weight contributions explicitly per opposite edge.
    rows = np.concatenate([i1, i2, i2, i0, i0, i1])
    cols = np.concatenate([i2, i1, i0, i2, i1, i0])
    half = 0.5
    wij = np.concatenate([cot0, cot0, cot1, cot1, cot2, cot2]) * half
    W = sp.coo_matrix((-wij, (rows, cols)), shape=(n, n)).tocsr()
    # Diagonal = negative row sum so that rows sum to zero.
    diag = -np.asarray(W.sum(axis=1)).ravel()
    C = (W + sp.diags(diag)).tocsr()
    # Symmetrise against floating point asymmetry.
    C = 0.5 * (C + C.T)

    areas = vertex_areas(vertices, faces)        # (V,)
    M = sp.diags(areas, format="dia")
    return C.tocsr(), M


def laplacian_operator(vertices: np.ndarray, faces: np.ndarray,
                       normalized: bool = False) -> sp.csr_matrix:
    """Return a single LBO matrix ``L``.

    Parameters
    ----------
    normalized : bool
        If False, return ``M^{-1} C`` (the geometric Laplacian, non-symmetric).
        If True, return the symmetric ``M^{-1/2} C M^{-1/2}`` (same spectrum,
        symmetric — preferred for dense eigensolvers).

    Returns
    -------
    scipy.sparse.csr_matrix, shape (V, V)
    """
    C, M = cotangent_laplacian(vertices, faces)
    m = M.diagonal()
    if normalized:
        d_inv_sqrt = sp.diags(1.0 / np.sqrt(m))
        return (d_inv_sqrt @ C @ d_inv_sqrt).tocsr()
    d_inv = sp.diags(1.0 / m)
    return (d_inv @ C).tocsr()
