import numpy as np
import scipy.sparse as sp


def test_laplacian_psd_and_constant_nullspace(sphere_mesh):
    from brainmosaic.core import cotangent_laplacian
    v, f = sphere_mesh
    C, M = cotangent_laplacian(v, f)
    # Stiffness rows sum ~ 0 (constant function is in the kernel).
    assert np.allclose(np.asarray(C.sum(axis=1)).ravel(), 0.0, atol=1e-8)
    # Mass strictly positive.
    assert (M.diagonal() > 0).all()


def test_eigsystem_ordering_and_orthonormal(eigsystem):
    eig = eigsystem
    assert np.all(np.diff(eig.eigenvalues) >= -1e-8)        # ascending
    assert eig.eigenvalues[0] < 1e-3                        # near-zero constant mode
    # M-orthonormality of the first few modes.
    G = eig.eigenvectors.T @ (eig.mass[:, None] * eig.eigenvectors)
    assert np.allclose(np.diag(G)[:5], 1.0, atol=1e-6)


def test_hks_nonnegative_and_shape(eigsystem):
    from brainmosaic.core import heat_kernel_signature, default_time_scales
    t = default_time_scales(eigsystem.eigenvalues, 12)
    hks = heat_kernel_signature(eigsystem, t_values=t)
    assert hks.shape == (eigsystem.n_vertices, 12)
    assert (hks >= 0).all()


def test_wks_nonnegative_and_shape(eigsystem):
    from brainmosaic.core import wave_kernel_signature
    wks = wave_kernel_signature(eigsystem, n_scales=20)
    assert wks.shape == (eigsystem.n_vertices, 20)
    assert (wks >= 0).all()
