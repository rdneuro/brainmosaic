"""Eigendecomposition of the Laplace-Beltrami operator.

Solves the generalised eigenproblem ``C phi = lambda M phi`` for the smallest
``k`` eigenvalues/eigenvectors, with eigenvectors M-orthonormalised
(``phi_i^T M phi_j = delta_ij``).

Backends
--------
- ``"cpu"``   : ``scipy.sparse.linalg.eigsh`` shift-invert (reference).
- ``"torch"`` : dense ``torch.linalg.eigh`` on the symmetrised operator (GPU).

Per project convention ``lobpcg`` is never the default; request it explicitly
via ``solver="lobpcg"`` if desired.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh, lobpcg

from .laplacian import cotangent_laplacian

logger = logging.getLogger("brainmosaic.core.decompose")


@dataclass
class Eigensystem:
    """Container for an LBO eigendecomposition.

    Attributes
    ----------
    eigenvalues : np.ndarray, shape (K,)
        Non-negative eigenvalues in ascending order.
    eigenvectors : np.ndarray, shape (V, K)
        M-orthonormal eigenvectors (columns).
    mass : np.ndarray, shape (V,)
        Diagonal of the lumped mass matrix (vertex areas).
    """

    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    mass: np.ndarray

    @property
    def n_vertices(self) -> int:
        return self.eigenvectors.shape[0]

    @property
    def n_modes(self) -> int:
        return self.eigenvalues.shape[0]


def _eigsh_cpu(C: sp.csr_matrix, M: sp.dia_matrix, k: int) -> Tuple[np.ndarray, np.ndarray]:
    # Shift-invert near zero to robustly capture the smallest eigenvalues,
    # including the (near-)zero constant mode.
    vals, vecs = eigsh(C.astype(np.float64), k=k, M=M.astype(np.float64),
                       sigma=-1e-6, which="LM")
    order = np.argsort(vals)
    return vals[order], vecs[:, order]


def _eigh_torch(C: sp.csr_matrix, M: sp.dia_matrix, k: int,
                device: Optional[str]) -> Tuple[np.ndarray, np.ndarray]:
    import torch  # lazy

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    m = M.diagonal()
    d_inv_sqrt = 1.0 / np.sqrt(m)
    # Symmetric normalised operator S = M^{-1/2} C M^{-1/2}; same spectrum as
    # the generalised problem. Dense eigh is exact and avoids lobpcg.
    S = (sp.diags(d_inv_sqrt) @ C @ sp.diags(d_inv_sqrt)).toarray()
    S_t = torch.as_tensor(S, dtype=torch.float64, device=device)
    S_t = 0.5 * (S_t + S_t.T)
    evals, evecs = torch.linalg.eigh(S_t)              # ascending
    evals = evals[:k].clamp(min=0.0)
    u = evecs[:, :k]                                   # (V, k), orthonormal
    # Map back to M-orthonormal eigenvectors: phi = M^{-1/2} u.
    phi = torch.as_tensor(d_inv_sqrt, dtype=torch.float64, device=device)[:, None] * u
    return evals.detach().cpu().numpy(), phi.detach().cpu().numpy()


def decompose_laplacian(vertices: np.ndarray, faces: np.ndarray,
                        n_modes: int = 200, backend: str = "cpu",
                        solver: str = "auto", device: Optional[str] = None,
                        ) -> Eigensystem:
    """Compute the first ``n_modes`` LBO eigenpairs of a triangle mesh.

    Parameters
    ----------
    vertices : np.ndarray, shape (V, 3)
    faces : np.ndarray, shape (F, 3)
    n_modes : int
        Number of smallest eigenpairs to compute (includes the constant mode).
    backend : {"cpu", "torch"}
        ``"cpu"`` uses scipy shift-invert; ``"torch"`` uses dense eigh on GPU.
    solver : {"auto", "eigsh", "lobpcg"}
        CPU solver. ``"lobpcg"`` only when explicitly requested.
    device : str, optional
        Device hint for the torch backend.

    Returns
    -------
    Eigensystem

    Raises
    ------
    ValueError
        If ``n_modes`` is out of range for the mesh size.
    """
    C, M = cotangent_laplacian(vertices, faces)
    n = C.shape[0]
    if not 1 <= n_modes < n:
        raise ValueError(f"n_modes must be in [1, {n - 1}]; got {n_modes}.")

    from ..backend.arrays import resolve_backend
    backend = resolve_backend(backend)

    if backend == "torch":
        if n > 30000:
            logger.warning(
                "Dense torch eigh on %d vertices is memory-heavy (~%.1f GB for "
                "the operator); consider backend='cpu'.", n, (n * n * 8) / 1024**3
            )
        vals, vecs = _eigh_torch(C, M, n_modes, device)
    else:  # cpu
        if solver == "lobpcg":
            m = M.diagonal()
            d_inv_sqrt = sp.diags(1.0 / np.sqrt(m))
            S = (d_inv_sqrt @ C @ d_inv_sqrt).tocsr()
            rng = np.random.default_rng(0)
            X = rng.standard_normal((n, n_modes))
            vals, u = lobpcg(S, X, largest=False, tol=1e-8, maxiter=2000)
            order = np.argsort(vals)
            vals = np.clip(vals[order], 0, None)
            vecs = (1.0 / np.sqrt(m))[:, None] * u[:, order]
        else:
            vals, vecs = _eigsh_cpu(C, M, n_modes)

    vals = np.clip(vals, 0.0, None)
    # Enforce M-orthonormal sign/scale convention deterministically.
    m = M.diagonal()
    for j in range(vecs.shape[1]):
        norm = np.sqrt(np.sum(m * vecs[:, j] ** 2))
        if norm > 0:
            vecs[:, j] /= norm
        # Fix sign so the largest-magnitude entry is positive (reproducibility).
        k_max = np.argmax(np.abs(vecs[:, j]))
        if vecs[k_max, j] < 0:
            vecs[:, j] *= -1.0
    return Eigensystem(eigenvalues=vals, eigenvectors=vecs, mass=m)
