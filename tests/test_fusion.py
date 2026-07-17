import numpy as np


def test_mfa_balances_blocks():
    from brainmosaic.fusion import fuse_mfa
    rng = np.random.default_rng(0)
    # HKS small-magnitude 3D vs WKS large-magnitude 40D.
    hks = rng.normal(0, 0.01, size=(100, 3))
    wks = rng.normal(0, 100.0, size=(100, 40))
    res = fuse_mfa({"hks": hks, "wks": wks}, standardize=True)
    assert res.fused.shape == (100, 43)
    # After MFA both blocks should contribute comparable variance.
    var_hks = res.fused[:, res.block_slices["hks"]].var()
    var_wks = res.fused[:, res.block_slices["wks"]].var()
    assert 0.1 < (var_hks / var_wks) < 10.0


def test_mkkm_weights_sum_to_one():
    from brainmosaic.fusion import fuse_mkkm
    rng = np.random.default_rng(1)
    blocks = {"a": rng.normal(size=(80, 4)), "b": rng.normal(size=(80, 4))}
    res = fuse_mkkm(blocks, n_clusters=3, l2_reg=1.0)
    assert np.isclose(res.kernel_weights.sum(), 1.0)
    assert res.labels.shape == (80,)
