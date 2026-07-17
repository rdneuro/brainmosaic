import numpy as np
import pytest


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


def test_objective_guards_degenerate():
    from brainmosaic.tuning import score_partition, DEGENERATE_SCORE
    X = np.random.default_rng(0).normal(size=(40, 3))
    one_cluster = np.zeros(40, dtype=int)
    assert score_partition(X, one_cluster, objective="silhouette") == DEGENERATE_SCORE
    all_singletons = np.arange(40)
    assert score_partition(X, all_singletons, objective="silhouette") == DEGENERATE_SCORE


def test_objective_finite_for_real_structure():
    from brainmosaic.tuning import score_partition
    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(-5, 0.3, (20, 2)), rng.normal(5, 0.3, (20, 2))])
    labels = np.r_[np.zeros(20, int), np.ones(20, int)]
    s = score_partition(X, labels, objective="silhouette")
    assert np.isfinite(s) and s > 0


def test_search_space_defaults():
    from brainmosaic.tuning import SearchSpace
    sp = SearchSpace()
    assert sp.decay_scale[0] < sp.decay_scale[1]
    assert "window" in sp.decay_kinds


def test_autotune_random_backend_runs():
    from brainmosaic.tuning import autotune_ddcrp, TuningResult
    side = 8
    adj = _grid_adjacency(side)
    rng = np.random.default_rng(0)
    X = np.zeros((side * side, 2))
    for r in range(side):
        for c in range(side):
            v = r * side + c
            X[v] = rng.normal(-3 if c < side // 2 else 3, 0.4, size=2)
    res = autotune_ddcrp(X, adj, backend="random", n_trials=5, objective="silhouette",
                         eval_draws=8, eval_burn_in=5, eval_chains=1,
                         random_state=0, progress=False, refit=False)
    assert isinstance(res, TuningResult)
    assert res.backend == "random"
    assert len(res.history) == 5
    assert res.best_params is not None
