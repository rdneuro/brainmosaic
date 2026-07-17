import numpy as np


def _grid_adjacency(side):
    n = side * side
    adj = [[] for _ in range(n)]
    for r in range(side):
        for c in range(side):
            v = r * side + c
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                rr, cc = r + dr, c + dc
                if 0 <= rr < side and 0 <= cc < side:
                    adj[v].append(rr * side + cc)
    return [np.array(a) for a in adj]


def test_compare_partitions_identical():
    from brainmosaic.statistics import compare_partitions
    labels = np.array([0, 0, 1, 1, 2, 2])
    m = compare_partitions(labels, labels.copy())
    assert m["ari"] == 1.0 and abs(m["vi_bits"]) < 1e-9


def test_parcel_overlap_dice_perfect():
    from brainmosaic.statistics import parcel_overlap
    labels = np.array([0, 0, 1, 1])
    ov = parcel_overlap(labels, labels.copy())
    assert ov["mean_best_dice"] == 1.0


def test_random_parcellation_contiguous_and_counted():
    from brainmosaic.statistics import random_parcellation
    side = 10
    adj = _grid_adjacency(side)
    labels = random_parcellation(adj, n_parcels=5, seed=0)
    assert np.unique(labels).size == 5
    # each parcel must be a single connected component on the grid
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    n = side * side
    rows, cols = [], []
    for u, neigh in enumerate(adj):
        for w in neigh:
            rows.append(u); cols.append(w)
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        sub = A[np.ix_(idx, idx)]
        ncc, _ = connected_components(sub, directed=False)
        assert ncc == 1


def test_concordance_beats_size_matched_null():
    from brainmosaic.statistics import cluster_atlas_concordance
    side = 14
    adj = _grid_adjacency(side)
    rng = np.random.default_rng(0)
    atlas = np.zeros(side * side, int)
    clusters = np.zeros(side * side, int)
    for r in range(side):
        for c in range(side):
            v = r * side + c
            quad = (r >= side // 2) * 2 + (c >= side // 2)
            atlas[v] = quad
            clusters[v] = quad if rng.random() > 0.1 else rng.integers(0, 4)
    rep = cluster_atlas_concordance(clusters, atlas, adjacency_list=adj,
                                    n_null=30, seed=0)
    assert rep["metrics"]["ari"] > 0.5
    # clusters should match the atlas more than a size-matched random parcellation
    assert rep["ari_null"]["z"] > 2.0


def test_aggregate_across_subjects():
    from brainmosaic.statistics import aggregate_across_subjects
    vals = [0.3, 0.4, 0.5, 0.45, 0.35]
    out = aggregate_across_subjects(vals, n_boot=1000, seed=0)
    assert out["ci_low"] <= out["median"] <= out["ci_high"]
    assert out["n"] == 5


def test_spectral_homogeneity_first_eigenvalue():
    from brainmosaic.statistics import spectral_homogeneity
    rng = np.random.default_rng(0)
    # one parcel: a clear rank-1 structure -> high first-eigenvalue homogeneity
    base = rng.normal(size=(1, 5))
    X = base * rng.normal(1, 0.01, size=(20, 1))
    labels = np.zeros(20, int)
    h = spectral_homogeneity(X, labels, method="first_eigenvalue")
    assert h > 0.9
