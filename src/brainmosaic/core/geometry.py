"""Mesh geometry primitives: areas, adjacency, edges, geodesic distance.

All functions operate on a triangle surface mesh given as ``vertices`` of shape
``(V, 3)`` and ``faces`` of shape ``(F, 3)`` with 0-based integer vertex indices.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import numpy as np
import scipy.sparse as sp

logger = logging.getLogger("brainmosaic.core.geometry")


def _validate_mesh(vertices: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"vertices must be (V, 3); got {vertices.shape}.")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError(f"faces must be (F, 3) triangles; got {faces.shape}.")
    if faces.min() < 0 or faces.max() >= vertices.shape[0]:
        raise ValueError("faces reference vertex indices out of range.")
    return vertices, faces


def triangle_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area of each triangle.

    Returns
    -------
    np.ndarray, shape (F,)
        Non-negative triangle areas.
    """
    vertices, faces = _validate_mesh(vertices, faces)
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)            # (F, 3)
    return 0.5 * np.linalg.norm(cross, axis=1)    # (F,)


def vertex_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Lumped (barycentric) vertex areas: 1/3 of each incident triangle area.

    Returns
    -------
    np.ndarray, shape (V,)
        Strictly positive vertex areas (used as the lumped mass matrix diagonal).
    """
    vertices, faces = _validate_mesh(vertices, faces)
    tri = triangle_areas(vertices, faces)
    areas = np.zeros(vertices.shape[0], dtype=np.float64)
    for k in range(3):
        np.add.at(areas, faces[:, k], tri / 3.0)
    # Guard against isolated/degenerate vertices producing a zero mass entry.
    eps = max(areas[areas > 0].mean() * 1e-8, 1e-12) if np.any(areas > 0) else 1e-12
    areas = np.clip(areas, eps, None)
    return areas


def adjacency_matrix(faces: np.ndarray, n_vertices: int,
                     weighted: bool = False,
                     vertices: Optional[np.ndarray] = None) -> sp.csr_matrix:
    """Binary (or edge-length-weighted) vertex adjacency as a sparse CSR matrix.

    Parameters
    ----------
    faces : np.ndarray, shape (F, 3)
    n_vertices : int
    weighted : bool
        If True, off-diagonal entries are Euclidean edge lengths (``vertices``
        required); otherwise entries are 1.
    vertices : np.ndarray, optional
        Required when ``weighted=True``.

    Returns
    -------
    scipy.sparse.csr_matrix, shape (V, V)
        Symmetric adjacency with zero diagonal.
    """
    faces = np.asarray(faces, dtype=np.int64)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    i = np.concatenate([edges[:, 0], edges[:, 1]])
    j = np.concatenate([edges[:, 1], edges[:, 0]])
    if weighted:
        if vertices is None:
            raise ValueError("weighted=True requires `vertices`.")
        vertices = np.asarray(vertices, dtype=np.float64)
        data = np.linalg.norm(vertices[i] - vertices[j], axis=1)
    else:
        data = np.ones(i.shape[0], dtype=np.float64)
    adj = sp.coo_matrix((data, (i, j)), shape=(n_vertices, n_vertices))
    adj = adj.tocsr()
    adj.data[:] = np.where(adj.data > 0, adj.data, 0.0)
    adj.setdiag(0)
    adj.eliminate_zeros()
    if not weighted:
        adj.data[:] = 1.0  # collapse duplicate edge counts to binary
    return adj


def adjacency_list(faces: np.ndarray, n_vertices: int) -> list:
    """Return adjacency as a list of neighbour-index arrays (one per vertex)."""
    adj = adjacency_matrix(faces, n_vertices)
    return [adj.indices[adj.indptr[v]:adj.indptr[v + 1]].copy() for v in range(n_vertices)]


def edge_distances(vertices: np.ndarray, adjacency_list: list) -> list:
    """Per-neighbour Euclidean edge lengths aligned to an adjacency list.

    For adjacent mesh vertices the Euclidean edge length is an excellent proxy
    for the true geodesic distance, so these values are the natural ``distances``
    argument for the ddCRP decay function: with them, ``decay_kind`` of
    ``"exponential"``/``"logistic"`` actually modulate contiguity by physical
    distance instead of treating every neighbour as equidistant.

    Parameters
    ----------
    vertices : np.ndarray, shape (V, 3)
    adjacency_list : sequence of int arrays
        ``adjacency_list[i]`` lists vertex ``i``'s neighbours (e.g. from
        :func:`adjacency_list`).

    Returns
    -------
    list of np.ndarray
        ``distances[i]`` are the Euclidean edge lengths from vertex ``i`` to each
        of ``adjacency_list[i]`` (same order, same length).
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"vertices must be (V, 3); got {vertices.shape}.")
    if len(adjacency_list) != vertices.shape[0]:
        raise ValueError("adjacency_list length must equal the number of vertices.")
    out = []
    for v, neigh in enumerate(adjacency_list):
        neigh = np.asarray(neigh, dtype=np.int64)
        if neigh.size == 0:
            out.append(np.zeros(0, dtype=np.float64))
        else:
            out.append(np.linalg.norm(vertices[neigh] - vertices[v], axis=1))
    return out


def adjacency_with_distances(vertices: np.ndarray, faces: np.ndarray,
                             ) -> Tuple[list, list]:
    """Convenience: return both the adjacency list and aligned edge distances.

    Returns
    -------
    adjacency_list : list of int arrays
    distances : list of float arrays
        Edge lengths aligned to ``adjacency_list`` (see :func:`edge_distances`).
    """
    vertices, faces = _validate_mesh(vertices, faces)
    adj = adjacency_list(faces, vertices.shape[0])
    return adj, edge_distances(vertices, adj)


def geodesic_distance_matrix(vertices: np.ndarray, faces: np.ndarray,
                             method: str = "auto") -> np.ndarray:
    """Pairwise geodesic distances between all vertices.

    Parameters
    ----------
    method : {"auto", "heat", "graph"}
        ``"heat"`` uses potpourri3d's heat method (accurate, needs the package);
        ``"graph"`` uses Dijkstra on the edge-length graph (always available,
        an upper bound on true geodesics); ``"auto"`` prefers heat then graph.

    Returns
    -------
    np.ndarray, shape (V, V)
        Symmetric non-negative geodesic distance matrix.

    Notes
    -----
    For large meshes (V > ~20k) the dense V×V matrix is memory-heavy; prefer a
    landmark subset or on-the-fly distances in that regime.
    """
    vertices, faces = _validate_mesh(vertices, faces)
    if method in ("auto", "heat"):
        try:
            import potpourri3d as pp3d  # lazy, optional
            solver = pp3d.MeshHeatMethodDistanceSolver(vertices, faces)
            n = vertices.shape[0]
            out = np.empty((n, n), dtype=np.float64)
            for v in range(n):
                out[v] = solver.compute_distance(v)
            return 0.5 * (out + out.T)
        except Exception as exc:
            if method == "heat":
                raise RuntimeError(
                    "potpourri3d heat method unavailable; install potpourri3d "
                    "or use method='graph'."
                ) from exc
            logger.info("potpourri3d unavailable; falling back to graph geodesics.")
    # graph fallback
    from scipy.sparse.csgraph import dijkstra
    adj = adjacency_matrix(faces, vertices.shape[0], weighted=True, vertices=vertices)
    dist = dijkstra(adj, directed=False)
    return dist
