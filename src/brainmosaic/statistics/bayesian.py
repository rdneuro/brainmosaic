"""Bayesian cluster statistics (the ``statistics.bayesian`` submodule).

Hierarchical models for (i) paired ipsi/contra partition/feature differences and
(ii) Bayesian confirmation that a candidate partition explains the data better
than a null. All sampling uses the project-wide fixed budget
(``DRAWS=6000``, ``TUNES=2000``) and dispatches to nutpie/numpyro/blackjax/pymc
via :func:`brainmosaic.backend.bayes.sample_pymc_model`.

PyMC and a sampler backend are imported lazily; this module raises a clear
``ImportError`` if they are missing.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import numpy as np

from ..backend.bayes import DRAWS, TUNES, sample_pymc_model

logger = logging.getLogger("brainmosaic.statistics.bayesian")


def hierarchical_paired_difference(values_ipsi: np.ndarray, values_contra: np.ndarray,
                                   backend: Optional[str] = None,
                                   draws: int = DRAWS, tune: int = TUNES,
                                   chains: int = 4, random_seed: int = 0):
    """Hierarchical Bayesian paired difference (ipsi - contra) across subjects.

    Model::

        mu        ~ Normal(0, 5)              # group mean difference
        sigma     ~ HalfNormal(5)             # between-subject SD
        nu        ~ Exponential(1/30) + 1     # robustness (Student-t)
        diff_i    ~ StudentT(nu, mu, sigma)

    Parameters
    ----------
    values_ipsi, values_contra : np.ndarray, shape (n_subjects,)
    backend : str or None
        Bayesian sampler backend.
    draws, tune, chains, random_seed
        Sampling controls (default to the fixed project budget).

    Returns
    -------
    arviz.InferenceData
        Posterior trace; inspect ``mu`` for the credible group difference.
    """
    import pymc as pm  # lazy

    ipsi = np.asarray(values_ipsi, float)
    contra = np.asarray(values_contra, float)
    if ipsi.shape != contra.shape:
        raise ValueError("ipsi and contra must have the same shape.")
    diff = ipsi - contra

    with pm.Model() as model:
        mu = pm.Normal("mu", mu=0.0, sigma=5.0)
        sigma = pm.HalfNormal("sigma", sigma=5.0)
        nu = pm.Exponential("nu_minus_one", 1.0 / 29.0) + 1.0
        pm.StudentT("obs", nu=nu, mu=mu, sigma=sigma, observed=diff)
        effect_size = pm.Deterministic("effect_size", mu / sigma)  # noqa: F841

    return sample_pymc_model(model, backend=backend, draws=draws, tune=tune,
                             chains=chains, random_seed=random_seed)


def confirm_clusters_bayesian(features: np.ndarray, labels: np.ndarray,
                              backend: Optional[str] = None,
                              draws: int = DRAWS, tune: int = TUNES,
                              chains: int = 4, random_seed: int = 0):
    """Bayesian check that a partition's clusters have distinct feature means.

    Fits a Gaussian model with per-cluster means and compares (via LOO) against
    a single-mean null. A higher LOO for the clustered model is evidence the
    partition captures real structure.

    Parameters
    ----------
    features : np.ndarray, shape (V, d)
    labels : np.ndarray, shape (V,)
    backend, draws, tune, chains, random_seed
        Sampling controls.

    Returns
    -------
    dict
        ``trace_clustered``, ``trace_null`` (InferenceData) and
        ``loo_comparison`` (arviz.compare DataFrame).
    """
    import pymc as pm  # lazy
    import arviz as az

    X = np.asarray(features, float)
    labels = np.asarray(labels)
    _, label_idx = np.unique(labels, return_inverse=True)
    k = label_idx.max() + 1
    # Reduce to the first feature dimension for a compact, identifiable model.
    y = X[:, 0] if X.ndim == 2 else X
    y = (y - y.mean()) / (y.std() + 1e-12)

    with pm.Model() as clustered:
        mu = pm.Normal("mu", 0.0, 2.0, shape=k)
        sigma = pm.HalfNormal("sigma", 2.0)
        pm.Normal("obs", mu=mu[label_idx], sigma=sigma, observed=y)
        trace_c = sample_pymc_model(clustered, backend=backend, draws=draws,
                                    tune=tune, chains=chains,
                                    random_seed=random_seed,
                                    idata_kwargs={"log_likelihood": True})

    with pm.Model() as null:
        mu0 = pm.Normal("mu0", 0.0, 2.0)
        sigma0 = pm.HalfNormal("sigma0", 2.0)
        pm.Normal("obs", mu=mu0, sigma=sigma0, observed=y)
        trace_n = sample_pymc_model(null, backend=backend, draws=draws,
                                    tune=tune, chains=chains,
                                    random_seed=random_seed,
                                    idata_kwargs={"log_likelihood": True})

    comparison = az.compare({"clustered": trace_c, "null": trace_n}, ic="loo")
    return {"trace_clustered": trace_c, "trace_null": trace_n,
            "loo_comparison": comparison}
