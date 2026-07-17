"""Spectral shape descriptors: HKS, WKS, SI-HKS, and scalar reductions.

These operate on a precomputed :class:`~brainmosaic.core.decompose.Eigensystem`
(or raw eigenvalues/eigenvectors). The heavy inner products are dispatched to
the requested numerical backend.

References
----------
- Sun, Ovsjanikov & Guibas (2009), A concise and provably informative
  multi-scale signature based on heat diffusion (HKS). CGF 28(5):1383-1392.
- Aubry, Schlickewei & Cremers (2011), The wave kernel signature (WKS).
  ICCV Workshops.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple, Union

import numpy as np

from .decompose import Eigensystem

logger = logging.getLogger("brainmosaic.core.descriptors")

ArrayLike = Union[np.ndarray, Eigensystem]


def _unpack(eigs: Union[Eigensystem, Tuple[np.ndarray, np.ndarray]],
            ) -> Tuple[np.ndarray, np.ndarray]:
    if isinstance(eigs, Eigensystem):
        return np.asarray(eigs.eigenvalues, float), np.asarray(eigs.eigenvectors, float)
    evals, evecs = eigs
    return np.asarray(evals, float), np.asarray(evecs, float)


def default_time_scales(eigenvalues: np.ndarray, n_scales: int = 16,
                        ) -> np.ndarray:
    """Logarithmically spaced HKS diffusion times from the eigenvalue spread.

    Uses the standard ``t in [4 ln(10)/lambda_max, 4 ln(10)/lambda_min]`` range
    over the non-zero eigenvalues (Sun et al. 2009).
    """
    nz = eigenvalues[eigenvalues > 1e-12]
    if nz.size < 2:
        raise ValueError("Need at least two non-zero eigenvalues for time scales.")
    tmin = 4.0 * np.log(10.0) / nz.max()
    tmax = 4.0 * np.log(10.0) / nz.min()
    return np.geomspace(tmin, tmax, n_scales)


def heat_kernel_signature(eigs: Union[Eigensystem, Tuple[np.ndarray, np.ndarray]],
                          t_values: Optional[np.ndarray] = None,
                          n_scales: int = 16, normalize: bool = False,
                          backend: str = "cpu", device: Optional[str] = None,
                          ) -> np.ndarray:
    """Heat Kernel Signature ``HKS(v, t) = sum_k exp(-lambda_k t) phi_k(v)^2``.

    Parameters
    ----------
    eigs : Eigensystem or (eigenvalues, eigenvectors)
    t_values : np.ndarray, optional, shape (T,)
        Diffusion times. If None, computed by :func:`default_time_scales`.
    n_scales : int
        Number of time scales when ``t_values`` is None.
    normalize : bool
        If True, divide each row by the heat trace at that time (scale-aware
        normalisation), making the descriptor a probability over vertices.
    backend : {"cpu", "torch", "cupy", "jax"}
    device : str, optional
        Device hint for torch.

    Returns
    -------
    np.ndarray, shape (V, T)
        Non-negative HKS values.
    """
    evals, evecs = _unpack(eigs)
    if t_values is None:
        t_values = default_time_scales(evals, n_scales)
    t_values = np.asarray(t_values, float)

    from ..backend.arrays import get_backend
    ns = get_backend(backend, device=device)

    if ns.name == "torch":
        torch = ns.torch
        lam = ns.asarray(evals, dtype=np.float64)          # (K,)
        phi2 = ns.asarray(evecs ** 2, dtype=np.float64)    # (V, K)
        t = ns.asarray(t_values, dtype=np.float64)         # (T,)
        decay = torch.exp(-lam[None, :] * t[:, None])      # (T, K)
        hks = phi2 @ decay.T                               # (V, T)
        hks = torch.clamp(hks, min=0.0)
        out = ns.to_numpy(hks)
        ns.free_memory()
    else:
        xp = getattr(ns, "xp", np)
        lam = xp.asarray(evals)
        phi2 = xp.asarray(evecs ** 2)
        t = xp.asarray(t_values)
        decay = xp.exp(-lam[None, :] * t[:, None])         # (T, K)
        hks = phi2 @ decay.T                               # (V, T)
        hks = xp.clip(hks, 0.0, None)
        out = ns.to_numpy(hks)

    if normalize:
        denom = out.sum(axis=0, keepdims=True)
        denom = np.clip(denom, 1e-12, None)
        out = out / denom
    return np.asarray(out, dtype=np.float64)


def wave_kernel_signature(eigs: Union[Eigensystem, Tuple[np.ndarray, np.ndarray]],
                          n_scales: int = 50, sigma: Optional[float] = None,
                          energy_values: Optional[np.ndarray] = None,
                          backend: str = "cpu", device: Optional[str] = None,
                          ) -> np.ndarray:
    """Wave Kernel Signature (Aubry et al. 2011).

    ``WKS(v, e) = (1/C_e) sum_k phi_k(v)^2 exp(-(e - log lambda_k)^2 / (2 sigma^2))``
    with ``C_e = sum_k exp(...)`` and energies ``e`` spanning ``log lambda``.

    Parameters
    ----------
    eigs : Eigensystem or (eigenvalues, eigenvectors)
    n_scales : int
        Number of energy scales (columns).
    sigma : float, optional
        Gaussian width in log-energy. If None, set to ``7 * delta`` where
        ``delta`` is the energy step (Aubry et al. heuristic).
    energy_values : np.ndarray, optional, shape (E,)
        Explicit energies; overrides ``n_scales``/auto range.
    backend, device
        Numerical backend dispatch.

    Returns
    -------
    np.ndarray, shape (V, E)
        Non-negative WKS values.
    """
    evals, evecs = _unpack(eigs)
    nz_mask = evals > 1e-12
    log_lambda = np.log(evals[nz_mask])
    phi2 = evecs[:, nz_mask] ** 2                          # (V, Knz)

    if energy_values is None:
        e_min, e_max = log_lambda.min(), log_lambda.max()
        energy_values = np.linspace(e_min, e_max, n_scales)
    energy_values = np.asarray(energy_values, float)
    if sigma is None:
        delta = (energy_values[-1] - energy_values[0]) / max(len(energy_values) - 1, 1)
        sigma = 7.0 * delta
    if sigma <= 0:
        raise ValueError("sigma must be positive.")

    from ..backend.arrays import get_backend
    ns = get_backend(backend, device=device)

    if ns.name == "torch":
        torch = ns.torch
        ll = ns.asarray(log_lambda, dtype=np.float64)     # (Knz,)
        e = ns.asarray(energy_values, dtype=np.float64)   # (E,)
        phi2_t = ns.asarray(phi2, dtype=np.float64)       # (V, Knz)
        gauss = torch.exp(-((e[:, None] - ll[None, :]) ** 2) / (2.0 * sigma ** 2))  # (E, Knz)
        C_e = gauss.sum(dim=1, keepdim=True).clamp(min=1e-12)                       # (E, 1)
        wks = phi2_t @ (gauss / C_e).T                    # (V, E)
        out = ns.to_numpy(torch.clamp(wks, min=0.0))
        ns.free_memory()
    else:
        xp = getattr(ns, "xp", np)
        ll = xp.asarray(log_lambda)
        e = xp.asarray(energy_values)
        phi2_x = xp.asarray(phi2)
        gauss = xp.exp(-((e[:, None] - ll[None, :]) ** 2) / (2.0 * sigma ** 2))
        C_e = xp.clip(gauss.sum(axis=1, keepdims=True), 1e-12, None)
        wks = phi2_x @ (gauss / C_e).T
        out = ns.to_numpy(xp.clip(wks, 0.0, None))
    return np.asarray(out, dtype=np.float64)


def si_hks(eigs: Union[Eigensystem, Tuple[np.ndarray, np.ndarray]],
           n_scales: int = 16, time_steps: int = 100, omega_keep: int = 16,
           backend: str = "cpu", device: Optional[str] = None) -> np.ndarray:
    """Scale-Invariant HKS via log-time sampling + Fourier magnitude.

    Removes the global scale factor by sampling HKS on a logarithmic time grid,
    taking the log, differencing, and keeping the magnitude of the first
    ``omega_keep`` Fourier coefficients along the time axis (Bronstein &
    Kokkinos 2010).

    Returns
    -------
    np.ndarray, shape (V, omega_keep)
    """
    evals, evecs = _unpack(eigs)
    t_values = default_time_scales(evals, time_steps)
    hks = heat_kernel_signature((evals, evecs), t_values=t_values,
                                backend=backend, device=device)     # (V, T)
    log_hks = np.log(np.clip(hks, 1e-12, None))
    d = np.diff(log_hks, axis=1)                                    # (V, T-1)
    spectrum = np.abs(np.fft.rfft(d, axis=1))                       # (V, F)
    keep = min(omega_keep, spectrum.shape[1])
    return spectrum[:, :keep]


def hks_scalar_summary(hks: np.ndarray) -> dict:
    """Per-vertex-independent scalar summaries of an HKS matrix.

    Reduces an ``(V, T)`` HKS field to a handful of subject-level scalars
    (heat-trace decay rate, Frobenius energy, spatial heterogeneity), suitable
    for morphometric tables. Distinct from vertex-level clustering use.

    Returns
    -------
    dict
        Keys: ``frobenius``, ``decay_rate``, ``heterogeneity_cv``,
        ``heterogeneity_gini``, ``svd_dominance``.
    """
    hks = np.asarray(hks, float)
    if hks.ndim != 2:
        raise ValueError(f"hks must be (V, T); got {hks.shape}.")
    trace = hks.mean(axis=0)                          # (T,) mean heat content
    # Decay rate: slope of log mean-HKS vs index (robust to scale).
    x = np.arange(trace.size)
    log_tr = np.log(np.clip(trace, 1e-12, None))
    decay_rate = float(np.polyfit(x, log_tr, 1)[0])
    frob = float(np.linalg.norm(hks))
    col_means = hks.mean(axis=0)
    cv = float(np.mean(hks.std(axis=0) / np.clip(col_means, 1e-12, None)))
    # Gini of the time-averaged per-vertex energy.
    energy = hks.mean(axis=1)
    s = np.sort(energy)
    n = s.size
    gini = float((2 * np.arange(1, n + 1) - n - 1).dot(s) / (n * np.clip(s.sum(), 1e-12, None)))
    sv = np.linalg.svd(hks - hks.mean(0, keepdims=True), compute_uv=False)
    dominance = float(sv[0] / np.clip(sv.sum(), 1e-12, None)) if sv.size else 0.0
    return {
        "frobenius": frob,
        "decay_rate": decay_rate,
        "heterogeneity_cv": cv,
        "heterogeneity_gini": gini,
        "svd_dominance": dominance,
    }
