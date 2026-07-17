"""Shared fixtures: a small synthetic closed mesh and descriptor matrices."""
import numpy as np
import pytest


@pytest.fixture(scope="session")
def sphere_mesh():
    from scipy.spatial import ConvexHull
    n = 400
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    theta = np.pi * (1 + 5 ** 0.5) * i
    pts = np.c_[np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)]
    hull = ConvexHull(pts)
    return pts.astype(float), hull.simplices.astype(np.int64)


@pytest.fixture(scope="session")
def eigsystem(sphere_mesh):
    from brainmosaic.core import decompose_laplacian
    v, f = sphere_mesh
    return decompose_laplacian(v, f, n_modes=60, backend="cpu")
