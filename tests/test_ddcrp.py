import numpy as np


def _grid_adjacency(side):
    """4-neighbour grid adjacency list for a side x side lattice."""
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


def test_niw_marginal_penalizes_merging_dissimilar():
    from brainmosaic.clustering.spatial.ddcrp import niw_log_marginal, NIWPrior
    rng = np.random.default_rng(0)
    a = rng.normal(-5, 0.1, size=(20, 2))
    b = rng.normal(+5, 0.1, size=(20, 2))
    X = np.vstack([a, b])
    prior = NIWPrior.from_data(X)

    def stats(Z):
        return Z.shape[0], Z.sum(0), Z.T @ Z

    ml_a = niw_log_marginal(*stats(a), prior)
    ml_b = niw_log_marginal(*stats(b), prior)
    ml_ab = niw_log_marginal(*stats(np.vstack([a, b])), prior)
    # Two tight, well-separated blobs: keeping them apart must score higher than
    # merging (this is exactly the anti-collapse property).
    assert ml_a + ml_b > ml_ab


def test_ddcrp_recovers_two_blobs_not_one():
    from brainmosaic.clustering.spatial import cluster_ddcrp, NIWPrior
    side = 8
    adj = _grid_adjacency(side)
    rng = np.random.default_rng(0)
    # Left half vs right half have different feature means.
    feats = np.zeros((side * side, 2))
    for r in range(side):
        for c in range(side):
            v = r * side + c
            mu = -3.0 if c < side // 2 else 3.0
            feats[v] = rng.normal(mu, 0.3, size=2)
    prior = NIWPrior.from_data(feats, kappa0=0.1)
    res = cluster_ddcrp(feats, adj, decay_kind="window", decay_scale=1.0,
                        alpha=1.0, prior=prior, n_draws=40, burn_in=30, thin=2,
                        chains=2, random_state=0, progress=False)
    k = len(np.unique(res.labels))
    # Must NOT collapse to a single cluster; should find structure (>= 2).
    assert k >= 2
    assert res.co_association.shape == (side * side, side * side)


def test_decay_window_blocks_far_links():
    from brainmosaic.clustering.spatial.ddcrp import make_decay
    logf = make_decay("window", scale=1.0)
    out = logf(np.array([0.5, 1.0, 2.0]))
    assert np.isfinite(out[0]) and np.isfinite(out[1]) and out[2] == -np.inf


def test_edge_distances_correct():
    from brainmosaic.core import edge_distances, adjacency_list
    verts = np.array([[0, 0, 0], [3, 0, 0], [0, 4, 0]], float)
    faces = np.array([[0, 1, 2]])
    adj = adjacency_list(faces, 3)
    d = edge_distances(verts, adj)
    # 3-4-5 triangle: v0->{1,2}=3,4 ; v1->{0,2}=3,5 ; v2->{0,1}=4,5
    assert sorted(np.round(d[0], 2).tolist()) == [3.0, 4.0]
    assert sorted(np.round(d[1], 2).tolist()) == [3.0, 5.0]
    assert sorted(np.round(d[2], 2).tolist()) == [4.0, 5.0]


def test_ddcrp_with_vertices_uses_edge_distances():
    from brainmosaic.clustering.spatial import cluster_ddcrp, NIWPrior
    from brainmosaic.core import adjacency_with_distances
    side = 8
    pts = np.array([[r, c, 0.0] for r in range(side) for c in range(side)], float)
    vid = lambda r, c: r * side + c
    faces = []
    for r in range(side - 1):
        for c in range(side - 1):
            faces.append([vid(r, c), vid(r + 1, c), vid(r, c + 1)])
            faces.append([vid(r + 1, c), vid(r + 1, c + 1), vid(r, c + 1)])
    faces = np.array(faces)
    adj, _ = adjacency_with_distances(pts, faces)
    rng = np.random.default_rng(0)
    X = np.array([rng.normal(-3 if c < side // 2 else 3, 0.4, size=2)
                  for r in range(side) for c in range(side)])
    res = cluster_ddcrp(X, adj, decay_kind="exponential", decay_scale=1.5,
                        alpha=1.0, prior=NIWPrior.from_data(X), n_draws=25,
                        burn_in=20, thin=2, chains=2, vertices=pts,
                        random_state=0, progress=False)
    assert len(np.unique(res.labels)) >= 2
