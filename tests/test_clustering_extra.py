import numpy as np


def test_fpca_compress_shape():
    from brainmosaic.clustering.spacetime import fpca_compress
    rng = np.random.default_rng(0)
    curves = rng.normal(size=(60, 16))
    scores, info = fpca_compress(curves, n_components=4)
    assert scores.shape == (60, 4)
    assert "backend" in info


def test_consensus_partition_threshold():
    from brainmosaic.clustering import co_association_matrix, consensus_partition
    p1 = np.array([0, 0, 1, 1])
    p2 = np.array([0, 0, 1, 1])
    co = co_association_matrix([p1, p2])
    labels = consensus_partition(co, threshold=0.9)
    assert len(np.unique(labels)) == 2
