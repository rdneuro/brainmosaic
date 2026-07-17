"""Bayesian sampler-backend dispatch for brainmosaic.

All Bayesian analyses in brainmosaic run with a fixed, project-wide sampling budget:

- ``DRAWS = 6000`` posterior draws per chain
- ``TUNES = 2000`` tuning (warmup) steps per chain

Four sampler backends are supported, all lazily imported:

- ``"nutpie"``  : Rust NUTS, fastest for PyMC models (default when available)
- ``"pymc"``    : PyMC's native NUTS
- ``"numpyro"`` : NumPyro NUTS (JAX, GPU-capable)
- ``"blackjax"``: BlackJAX NUTS (JAX, composable)

The helper :func:`resolve_bayes_backend` returns the first available backend in
a sensible preference order, and :func:`sample_pymc_model` dispatches a built
PyMC model to whichever backend is selected.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
from typing import List, Optional

logger = logging.getLogger("brainmosaic.backend.bayes")

# Project-wide fixed sampling budget. Do not override casually.
DRAWS = 6000
TUNES = 2000

VALID_BAYES_BACKENDS = ("nutpie", "pymc", "numpyro", "blackjax")
_PREFERENCE = ("nutpie", "numpyro", "blackjax", "pymc")


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def available_bayes_backends() -> List[str]:
    """List installed Bayesian sampler backends (PyMC required for model building)."""
    out = []
    if _module_available("pymc"):
        if _module_available("nutpie"):
            out.append("nutpie")
        out.append("pymc")
        if _module_available("numpyro"):
            out.append("numpyro")
        if _module_available("blackjax"):
            out.append("blackjax")
    return out


def resolve_bayes_backend(backend: Optional[str] = None) -> str:
    """Resolve a Bayesian backend, preferring fast samplers when available.

    Parameters
    ----------
    backend : str or None
        Requested backend; None selects the first available in preference order
        ``nutpie > numpyro > blackjax > pymc``.

    Returns
    -------
    str
        An available backend name.

    Raises
    ------
    ImportError
        If PyMC is not installed (required to build models).
    """
    installed = available_bayes_backends()
    if not installed:
        raise ImportError(
            "No Bayesian backend available. Install PyMC (and optionally "
            "nutpie/numpyro/blackjax) to use brainmosaic.statistics.bayesian."
        )
    if backend is None:
        for cand in _PREFERENCE:
            if cand in installed:
                return cand
        return installed[0]
    backend = backend.lower()
    if backend not in VALID_BAYES_BACKENDS:
        raise ValueError(
            f"Unknown Bayesian backend {backend!r}; choose from {VALID_BAYES_BACKENDS}."
        )
    if backend not in installed:
        fallback = installed[0]
        logger.warning("Bayesian backend %r unavailable; using %r.", backend, fallback)
        return fallback
    return backend


def sample_pymc_model(
    model,
    backend: Optional[str] = None,
    draws: int = DRAWS,
    tune: int = TUNES,
    chains: int = 4,
    random_seed: int = 0,
    **kwargs,
):
    """Sample a built PyMC model with the selected backend and fixed budget.

    Parameters
    ----------
    model : pymc.Model
        A constructed PyMC model (used as a context manager internally).
    backend : str or None
        Sampler backend; see :func:`resolve_bayes_backend`.
    draws, tune : int
        Posterior draws and tuning steps per chain. Default to the project-wide
        ``DRAWS=6000`` / ``TUNES=2000``.
    chains : int
        Number of MCMC chains.
    random_seed : int
        Seed for reproducibility.

    Returns
    -------
    arviz.InferenceData
        The posterior trace.
    """
    import pymc as pm  # lazy

    backend = resolve_bayes_backend(backend)
    logger.info(
        "Sampling PyMC model: backend=%s draws=%d tune=%d chains=%d",
        backend, draws, tune, chains,
    )
    common = dict(draws=draws, tune=tune, chains=chains, random_seed=random_seed)
    with model:
        if backend == "nutpie":
            return pm.sample(nuts_sampler="nutpie", **common, **kwargs)
        if backend == "numpyro":
            return pm.sample(nuts_sampler="numpyro", **common, **kwargs)
        if backend == "blackjax":
            return pm.sample(nuts_sampler="blackjax", **common, **kwargs)
        return pm.sample(**common, **kwargs)  # native pymc
