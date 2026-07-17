"""Paired-design tests with multiple-comparison control.

For ipsilateral-vs-contralateral hippocampus contrasts (same subject), use a
paired Wilcoxon signed-rank on per-subject summaries, optionally with a
spatially-aware paired permutation (see :mod:`brainmosaic.statistics.nulls`).
Multiplicity is controlled with Benjamini-Hochberg FDR.
"""
from __future__ import annotations
import logging
from typing import Dict, Optional, Sequence
import numpy as np

logger = logging.getLogger("brainmosaic.statistics.paired")


def wilcoxon_paired(values_ipsi: np.ndarray, values_contra: np.ndarray,
                    alternative: str = "two-sided") -> Dict[str, float]:
    """Wilcoxon signed-rank test on paired per-subject summaries.

    Returns
    -------
    dict
        ``statistic``, ``p_value``, ``effect_r`` (rank-biserial correlation),
        ``median_diff``.
    """
    from scipy.stats import wilcoxon
    ipsi = np.asarray(values_ipsi, float)
    contra = np.asarray(values_contra, float)
    if ipsi.shape != contra.shape:
        raise ValueError("ipsi and contra must have the same shape.")
    diff = ipsi - contra
    nonzero = diff[diff != 0]
    if nonzero.size == 0:
        return {"statistic": 0.0, "p_value": 1.0, "effect_r": 0.0, "median_diff": 0.0}
    res = wilcoxon(ipsi, contra, alternative=alternative, zero_method="wilcox")
    n = nonzero.size
    total = n * (n + 1) / 2.0
    effect_r = 1.0 - 2.0 * res.statistic / total  # rank-biserial
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue),
            "effect_r": float(effect_r), "median_diff": float(np.median(diff))}


def benjamini_hochberg(pvalues: np.ndarray, alpha: float = 0.05):
    """Benjamini-Hochberg FDR correction.

    Returns
    -------
    reject : np.ndarray of bool
    qvalues : np.ndarray
        BH-adjusted p-values (q-values).
    """
    p = np.asarray(pvalues, float)
    n = p.shape[0]
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(1, n + 1))
    # Enforce monotonicity.
    q = np.minimum.accumulate(q[::-1])[::-1]
    q_full = np.empty_like(q)
    q_full[order] = np.clip(q, 0, 1)
    reject = q_full <= alpha
    return reject, q_full


def paired_permutation_map(diff_per_vertex_per_subject: np.ndarray,
                           n_perm: int = 5000, random_state: int = 0):
    """Vertex-wise paired sign-flip permutation across subjects.

    Parameters
    ----------
    diff_per_vertex_per_subject : np.ndarray, shape (n_subjects, V)
        Per-subject ipsi-minus-contra difference at each vertex.
    n_perm : int
    random_state : int

    Returns
    -------
    t_obs : np.ndarray, shape (V,)
        Observed mean difference per vertex.
    p_vertex : np.ndarray, shape (V,)
        Two-sided permutation p-value per vertex (max-statistic FWE also returned).
    p_fwe : np.ndarray, shape (V,)
        Family-wise-error p-values via the max-|mean| null.
    """
    X = np.asarray(diff_per_vertex_per_subject, float)
    n_subj, V = X.shape
    t_obs = X.mean(axis=0)
    rng = np.random.default_rng(random_state)
    exceed = np.zeros(V)
    max_null = np.empty(n_perm)
    for p in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=(n_subj, 1))
        stat = (signs * X).mean(axis=0)
        exceed += (np.abs(stat) >= np.abs(t_obs)).astype(float)
        max_null[p] = np.abs(stat).max()
    p_vertex = (exceed + 1) / (n_perm + 1)
    p_fwe = np.array([(np.sum(max_null >= abs(t)) + 1) / (n_perm + 1) for t in t_obs])
    return t_obs, p_vertex, p_fwe
