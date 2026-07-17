import numpy as np
import pytest

nib = pytest.importorskip("nibabel")
pytest.importorskip("skimage")


def _ball_volume(N=32, r=10, label=17):
    zz, yy, xx = np.mgrid[0:N, 0:N, 0:N]
    c = N / 2
    seg = np.zeros((N, N, N), dtype=np.int32)
    seg[((xx - c) ** 2 + (yy - c) ** 2 + (zz - c) ** 2) <= r ** 2] = label
    return seg


def test_segmentation_to_surface_is_closed_sphere():
    from brainmosaic.io import segmentation_to_surface
    from brainmosaic.eda import mesh_quality
    seg = _ball_volume()
    img = nib.Nifti1Image(seg, np.eye(4))
    verts, faces = segmentation_to_surface(img, label_ids=17, smooth_sigma=1.0,
                                           taubin_iterations=5, return_frame="world")
    q = mesh_quality(verts, faces)
    assert q["n_connected_components"] == 1
    # a closed sphere has Euler characteristic 2
    assert q["euler_characteristic"] == 2


def test_assign_volume_labels_to_mesh_left_right():
    from brainmosaic.io import segmentation_to_surface, assign_volume_labels_to_mesh
    N = 32
    seg = _ball_volume(N=N)
    img = nib.Nifti1Image(seg, np.eye(4))
    verts, faces = segmentation_to_surface(img, label_ids=17, return_frame="world")
    # Split the atlas along array axis 0 (matches marching-cubes vertex column 0).
    atlas = np.ones((N, N, N), dtype=np.int32)
    atlas[N // 2:, :, :] = 2
    atlas_img = nib.Nifti1Image(atlas, np.eye(4))
    labels, assigned = assign_volume_labels_to_mesh(verts, atlas_img, neighborhood=1)
    assert set(np.unique(labels)).issubset({0, 1, 2})
    assert assigned.mean() > 0.9
    # vertices clearly on the low-axis-0 side (away from the boundary) -> label 1
    clearly_left = labels[verts[:, 0] < N / 2 - 3]
    assert np.mean(clearly_left == 1) > 0.9


def test_transfer_surface_labels_nearest():
    from brainmosaic.io import transfer_surface_labels
    src = np.array([[0, 0, 0], [10, 0, 0]], float)
    src_labels = np.array([5, 9])
    tgt = np.array([[1, 0, 0], [9, 0, 0]], float)
    out = transfer_surface_labels(src, src_labels, tgt)
    assert out.tolist() == [5, 9]
