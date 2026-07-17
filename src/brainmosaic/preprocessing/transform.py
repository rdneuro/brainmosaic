"""Feature transforms: scaling, fPCA compression, optional harmonization.

The harmonization toggle wraps neuroCombat/neuroHarmonize if installed; otherwise
it returns the data unchanged with a warning (so pipelines stay runnable).
"""
from __future__ import annotations
import logging
from typing import Optional, Tuple
import numpy as np

logger = logging.getLogger("brainmosaic.preprocessing.transform")


def zscore(features: np.ndarray, axis: int = 0) -> np.ndarray:
    """Z-score features along ``axis`` (default: per column / per scale)."""
    X = np.asarray(features, float)
    mu = X.mean(axis=axis, keepdims=True)
    sd = np.clip(X.std(axis=axis, keepdims=True), 1e-12, None)
    return (X - mu) / sd


def fpca_scores(curves: np.ndarray, n_components: int = 5):
    """Convenience re-export of functional-PCA curve compression."""
    from ..clustering.spacetime.ddcrp_functional import fpca_compress
    return fpca_compress(curves, n_components=n_components)


def harmonize(features: np.ndarray, batch: np.ndarray,
              covariates=None, enabled: bool = True) -> np.ndarray:
    """Optionally harmonise features across a batch/site variable (ComBat).

    Parameters
    ----------
    features : np.ndarray, shape (V, d) or (n_samples, d)
    batch : np.ndarray
        Batch/site labels.
    covariates : pandas.DataFrame, optional
        Biological covariates to preserve.
    enabled : bool
        If False (or if no harmonizer is installed), returns ``features`` as-is.

    Returns
    -------
    np.ndarray
        Harmonised (or unchanged) features.

    Notes
    -----
    For the COVID/normative confound where batch and group are perfectly
    confounded, run BOTH harmonised and raw and report sensitivity (do not rely
    on harmonisation to remove a confound it cannot identify).
    """
    if not enabled:
        return np.asarray(features, float)
    try:
        from neuroHarmonize import harmonizationLearn  # lazy
        import pandas as pd
        covars = pd.DataFrame({"SITE": np.asarray(batch)})
        if covariates is not None:
            covars = pd.concat([covars, covariates.reset_index(drop=True)], axis=1)
        _, adj = harmonizationLearn(np.asarray(features, float), covars)
        return adj
    except Exception:
        logger.warning("No harmonizer available; returning features unchanged.")
        return np.asarray(features, float)
