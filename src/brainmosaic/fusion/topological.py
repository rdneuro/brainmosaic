"""Stage-3 cross-check: HKS x WKS as a two-parameter (bi-)filtration.

Treats HKS (time axis) and WKS (energy axis) jointly as a bifiltration over the
mesh graph and extracts a multiparameter-persistence vectorisation, to be used
as an INDEPENDENT confirmer of the fusion-based partition (agreement increases
confidence; disagreement flags artefacts).

Requires the optional ``multipers`` library (Loiseaux & Schreiber 2024, JOSS).
"""
from __future__ import annotations
import logging
from typing import Optional
import numpy as np

logger = logging.getLogger("brainmosaic.fusion.topological")


def multipers_available() -> bool:
    """Return True if the optional ``multipers`` backend is importable."""
    import importlib.util
    try:
        return importlib.util.find_spec("multipers") is not None
    except (ImportError, ValueError):
        return False


def bifiltration_vectorization(adjacency, hks_scale: np.ndarray, wks_scale: np.ndarray,
                               resolution: int = 50):
    """Vectorise the HKS x WKS bifiltration on a mesh graph via ``multipers``.

    Parameters
    ----------
    adjacency : scipy.sparse matrix, shape (V, V)
        Mesh vertex adjacency (defines the simplicial structure / graph).
    hks_scale : np.ndarray, shape (V,)
        First filtration value per vertex (e.g. an HKS scalar at one time).
    wks_scale : np.ndarray, shape (V,)
        Second filtration value per vertex (e.g. a WKS scalar at one energy).
    resolution : int
        Grid resolution for the vectorisation.

    Returns
    -------
    np.ndarray
        A flat feature vector summarising the 2-parameter persistence module.

    Raises
    ------
    ImportError
        If ``multipers`` is not installed.

    Notes
    -----
    This is a Stage-3 confirmer and is intentionally optional. For small clinical
    samples it is high-variance; use it to corroborate, not to drive, decisions.
    """
    if not multipers_available():
        raise ImportError(
            "fusion.topological requires the optional 'multipers' package "
            "(pip install multipers). It is a Stage-3 cross-check only."
        )
    import multipers as mp  # lazy
    import scipy.sparse as sp

    A = sp.coo_matrix(adjacency)
    st = mp.SimplexTreeMulti(num_parameters=2)
    n = A.shape[0]
    for v in range(n):
        st.insert([v], [float(hks_scale[v]), float(wks_scale[v])])
    for i, j in zip(A.row, A.col):
        if i < j:
            fi = [max(hks_scale[i], hks_scale[j]), max(wks_scale[i], wks_scale[j])]
            st.insert([int(i), int(j)], fi)
    # Image/landscape vectorisation of the module.
    img = mp.module_approximation(st)
    vec = np.asarray(img.representation(resolution=resolution)).ravel()
    return vec
