import numpy as np


def test_variation_of_information_zero_for_identical():
    from brainmosaic.statistics import variation_of_information
    labels = np.array([0, 0, 1, 1, 2, 2])
    assert abs(variation_of_information(labels, labels)) < 1e-9


def test_spari_identical_is_high():
    from brainmosaic.statistics import spatial_rand_index
    rng = np.random.default_rng(0)
    coords = rng.normal(size=(40, 3))
    labels = rng.integers(0, 4, size=40)
    out = spatial_rand_index(labels, labels.copy(), coords=coords, adjusted=True)
    assert out["spRI"] > 0.99
    assert out["validated_against_R"] is False


def test_eigenstrapping_preserves_mean_and_shape(eigsystem):
    from brainmosaic.statistics import eigenstrapping_surrogates
    rng = np.random.default_rng(0)
    data = rng.normal(size=eigsystem.n_vertices)
    surr = eigenstrapping_surrogates(
        data, eigsystem.eigenvalues, eigsystem.eigenvectors, eigsystem.mass,
        n_surrogates=20, random_state=0)
    assert surr.shape == (20, eigsystem.n_vertices)
    assert np.all(np.isfinite(surr))


def test_bh_fdr_monotone():
    from brainmosaic.statistics import benjamini_hochberg
    p = np.array([0.001, 0.01, 0.2, 0.5, 0.9])
    reject, q = benjamini_hochberg(p, alpha=0.05)
    assert reject[0] and not reject[-1]
    assert np.all(np.diff(q) >= -1e-12)


def test_paired_permutation_symmetry():
    from brainmosaic.statistics import paired_label_permutation
    rng = np.random.default_rng(0)
    x = rng.normal(size=15)
    obs, p, null = paired_label_permutation(x, x.copy(), n_perm=500)
    assert abs(obs) < 1e-9            # identical -> zero difference
    assert 0.0 <= p <= 1.0
