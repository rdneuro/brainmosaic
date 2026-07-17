"""Multiple Factor Analysis (MFA) fusion of heterogeneous descriptor blocks.

The dominant practical failure when fusing HKS (few columns, large scale) with
WKS (many columns) is block imbalance: naive concatenation lets the wider/larger
block dominate. MFA (Escofier & Pages; Abdi, Williams & Valentin 2013) fixes
this by **dividing each block by its first singular value** before concatenation,
so no block dominates the joint analysis.

References
----------
Abdi, Williams & Valentin (2013), Multiple factor analysis, WIREs Comp Stat
5(2):149-179.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger("brainmosaic.fusion.mfa")


@dataclass
class FusionResult:
    """Result of a block fusion.

    Attributes
    ----------
    fused : np.ndarray, shape (V, sum_of_block_dims_or_n_components)
        The fused feature matrix.
    block_weights : dict
        Per-block normalisation factor applied (e.g. first singular value).
    block_slices : dict
        Column slice occupied by each block in ``fused`` (pre-PCA only).
    method : str
    extra : dict
        Method-specific diagnostics (e.g. explained variance for the global PCA).
    """

    fused: np.ndarray
    block_weights: Dict[str, float]
    block_slices: Dict[str, slice] = field(default_factory=dict)
    method: str = "mfa"
    extra: Dict[str, object] = field(default_factory=dict)


def _first_singular_value(block: np.ndarray) -> float:
    """First singular value of a centred block (>= tiny epsilon)."""
    centred = block - block.mean(axis=0, keepdims=True)
    # Economy SVD; only the top singular value is needed.
    sv = np.linalg.svd(centred, compute_uv=False)
    return float(max(sv[0], 1e-12)) if sv.size else 1e-12


def fuse_mfa(blocks: Dict[str, np.ndarray], standardize: bool = True,
             n_components: Optional[int] = None, return_global_pca: bool = False,
             ) -> FusionResult:
    """Balance and fuse descriptor blocks by Multiple Factor Analysis.

    Parameters
    ----------
    blocks : dict of str -> np.ndarray
        Named blocks, each ``(V, d_block)`` sharing the same rows (vertices).
    standardize : bool
        If True, z-score each column within a block before normalising the
        block by its first singular value. Recommended for HKS/WKS whose columns
        live on very different magnitudes across scales.
    n_components : int, optional
        If given, run a global PCA on the concatenated normalised blocks and
        return the first ``n_components`` factor scores instead of the raw
        normalised concatenation.
    return_global_pca : bool
        If True, store the global PCA loadings/explained-variance in ``extra``.

    Returns
    -------
    FusionResult
    """
    if not blocks:
        raise ValueError("`blocks` must contain at least one block.")
    n_rows = {name: b.shape[0] for name, b in blocks.items()}
    if len(set(n_rows.values())) != 1:
        raise ValueError(f"All blocks must share the same #rows; got {n_rows}.")

    normalised: List[np.ndarray] = []
    weights: Dict[str, float] = {}
    slices: Dict[str, slice] = {}
    col = 0
    for name, block in blocks.items():
        block = np.asarray(block, dtype=np.float64)
        if block.ndim == 1:
            block = block[:, None]
        if standardize:
            mu = block.mean(axis=0, keepdims=True)
            sd = block.std(axis=0, keepdims=True)
            sd = np.clip(sd, 1e-12, None)
            block = (block - mu) / sd
        sv1 = _first_singular_value(block)
        weights[name] = sv1
        normalised.append(block / sv1)
        slices[name] = slice(col, col + block.shape[1])
        col += block.shape[1]

    fused = np.hstack(normalised)
    extra: Dict[str, object] = {}

    if n_components is not None:
        from sklearn.decomposition import PCA
        centred = fused - fused.mean(axis=0, keepdims=True)
        k = min(n_components, min(centred.shape))
        pca = PCA(n_components=k, svd_solver="auto", random_state=0)
        scores = pca.fit_transform(centred)
        if return_global_pca:
            extra["explained_variance_ratio"] = pca.explained_variance_ratio_
            extra["components"] = pca.components_
        fused = scores
        slices = {}  # column meaning changes after PCA

    return FusionResult(fused=fused, block_weights=weights, block_slices=slices,
                        method="mfa", extra=extra)


def fuse_concatenate(blocks: Dict[str, np.ndarray],
                     weights: Optional[Dict[str, float]] = None) -> FusionResult:
    """Plain weighted concatenation (kept for comparison/baseline).

    Unlike :func:`fuse_mfa` this does NOT balance block scales unless explicit
    per-block ``weights`` are provided. Prefer ``fuse_mfa`` for HKS/WKS.
    """
    if not blocks:
        raise ValueError("`blocks` must contain at least one block.")
    weights = weights or {name: 1.0 for name in blocks}
    parts, applied, slices, col = [], {}, {}, 0
    for name, block in blocks.items():
        block = np.atleast_2d(np.asarray(block, float))
        if block.shape[0] == 1 and block.shape[1] != 1:
            block = block.T
        w = float(weights.get(name, 1.0))
        parts.append(w * block)
        applied[name] = w
        slices[name] = slice(col, col + block.shape[1])
        col += block.shape[1]
    return FusionResult(fused=np.hstack(parts), block_weights=applied,
                        block_slices=slices, method="concatenate")
